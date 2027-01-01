//! ACT5 quantization-aware pretraining. Overlap feature extraction for the
//! next Parquet window with the current window's CUDA updates.
mod cuda;
mod factors;
use super::*;
use crate::{EvalState, EvaluatorId, Sample, TrainingConfig, TrainingData, TrainingStep};
use cuda::{Gpu, Trainer};
use factors::Factors;
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    offset: u32,
    us: u16,
    them: u16,
    material: i16,
    capture: i16,
    target: f32,
    slope: f32,
    scale: f32,
}
const _: () = assert!(size_of::<Item>() == 24);

#[derive(Default)]
struct Data {
    ids: Vec<u16>,
    items: Vec<Item>,
}

impl Data {
    fn push(
        &mut self,
        f: &mut Features,
        s: &Sample,
        profile: Profile,
        factors: &Factors,
        limit: i32,
    ) {
        f.fill(&s.board, s.white_to_move, profile);
        let [a, b] = f.sides.each_ref().map(|side| side.as_slice());
        self.items.push(Item {
            offset: u32::try_from(self.ids.len()).unwrap(),
            us: factors.append(&mut self.ids, a),
            them: factors.append(&mut self.ids, b),
            material: f.material.try_into().unwrap(),
            capture: f.capture.try_into().unwrap(),
            target: s.search_cp.clamp(-limit, limit) as f32,
            slope: s.wdl_scale() as f32,
            scale: UNITS / s.units_per_pawn as f32,
        });
    }
}

fn prepare(
    samples: Vec<Sample>,
    lookup: &[Option<usize>],
    profiles: &[Profile],
    rngs: &mut [Random],
    hashes: &mut [blake3::Hasher],
    limit: i32,
) -> (Vec<Vec<Data>>, Vec<u64>) {
    let mut counts = vec![0; lookup.len()];
    let mut buckets = vec![Vec::new(); profiles.len()];
    for s in &samples {
        let id = s.board.evaluator_id().index();
        if let Some(group) = lookup[id] {
            counts[id] += 1;
            buckets[group].push(s);
        }
    }
    for (rows, rng) in buckets.iter_mut().zip(rngs) {
        rng.shuffle(rows);
    }
    // Large groups can use multiple workers. Preserve their shuffle order.
    let data = buckets
        .into_par_iter()
        .zip(profiles)
        .zip(hashes)
        .map(|((rows, &profile), hash)| {
            let factors = Factors::get(profile);
            // Hash the samples in the same order in which they reach the GPU.
            for row in &rows {
                TrainingData::hash_sample(hash, row);
            }
            rows.par_chunks(CHUNK)
                .map(|rows| {
                    let mut f = Features::default();
                    let mut data = Data {
                        items: Vec::with_capacity(rows.len()),
                        ids: Vec::with_capacity(rows.len() * 100),
                    };
                    for &s in rows {
                        data.push(&mut f, s, profile, factors, limit);
                    }
                    debug_assert!(data.ids.iter().all(|&id| usize::from(id) < factors.rows));
                    data
                })
                .collect()
        })
        .collect();
    (data, counts)
}

// Different inference widths can participate in the same training pass.
trait Seed {
    fn profile(&self) -> Profile;
    fn dimensions(&self) -> (usize, usize);
    fn encode(&self) -> Vec<u8>;
    fn network(&self, seed: u64) -> Network;
    fn update(&mut self, net: &Network) -> Result<()>;
}

impl<const W: usize> Seed for Model<W> {
    fn profile(&self) -> Profile {
        self.profile
    }

    fn dimensions(&self) -> (usize, usize) {
        (
            W,
            match self.head {
                Readout::Full(_) => HIDDEN,
                Readout::Compact(_) => COMPACT,
            },
        )
    }

    fn encode(&self) -> Vec<u8> {
        self.encode()
    }

    fn network(&self, seed: u64) -> Network {
        if !self.table.is_empty() {
            return Network::from_model(self);
        }
        // Start with no residuals on top of the material and tempo prior.
        Network::new::<W>(self.profile, &mut Random(seed))
    }

    fn update(&mut self, net: &Network) -> Result<()> {
        *self = net.quantize(self.profile, matches!(self.head, Readout::Compact(_)))?;
        Ok(())
    }
}

#[derive(Default)]
pub struct Pretraining {
    pub positions: u64,
    pub step: Option<TrainingStep>,
}

const CHUNK: usize = 16_384;
const MIN_BATCH: usize = 16;
const EMA_DECAY: f32 = 0.6;
const RATE_FLOOR: f32 = 0.025;
const DECAY: f32 = 1.75;

struct Group {
    profile: Profile,
    members: Vec<EvaluatorId>,
}

impl Group {
    fn finish(&self, state: &mut EvalState, trainer: Trainer) -> Result<()> {
        let factors = Factors::get(self.profile);
        let mut net = Network::zero(factors.rows);
        trainer.finish(&mut net)?;
        factors.fold(&mut net);
        for &id in &self.members {
            let model = state.activity_mut(id).unwrap();
            model.update(&net)?;
        }
        Ok(())
    }
}

fn batch_len(groups: &[Group], mut available: usize) -> Result<usize> {
    for (i, g) in groups.iter().enumerate() {
        let bytes = Trainer::bytes(g.profile);
        if bytes > available {
            anyhow::ensure!(
                i > 0,
                "insufficient GPU memory for {} (need {bytes} bytes, budget {available})",
                g.members[0].name()
            );
            return Ok(i);
        }
        available -= bytes;
    }
    Ok(groups.len())
}

fn full(profile: Profile) -> Profile {
    match profile {
        Profile::Pawns
        | Profile::RookPawns
        | Profile::Opening
        | Profile::Minors
        | Profile::Rooks => profile,
        Profile::Queenless | Profile::TwoEach | Profile::ThreeEach => Profile::Queenless,
        _ => Profile::Attack,
    }
}

impl EvalState {
    /// Keep the complete ACT5 tables until fine-tuning. Loading a seed through
    /// a specialized layout would discard rows used by its sibling routes.
    pub fn for_pretraining() -> Self {
        let mut state = Self::empty();
        for model in state.general.iter_mut().chain(&mut state.queenless) {
            model.profile = full(model.profile);
        }
        state
    }

    fn activity_mut(&mut self, id: EvaluatorId) -> Option<&mut dyn Seed> {
        match id {
            EvaluatorId::Narrow(i) => Some(&mut self.narrow[i as usize]),
            EvaluatorId::General(i) => Some(&mut self.general[i as usize]),
            EvaluatorId::Queenless(i) => Some(&mut self.queenless[i as usize]),
            _ => None,
        }
    }

    fn groups(&mut self, ids: &[EvaluatorId], config: &TrainingConfig) -> Vec<Group> {
        let mut groups: Vec<Group> = Vec::new();
        let mut keys = Vec::new();
        let cfg = &config.pretraining;
        for &id in ids {
            let model = self.activity_mut(id).unwrap();
            let profile = model.profile();
            let key = cfg
                .groups
                .iter()
                .position(|g| g.iter().any(|name| name == id.name()))
                .unwrap_or(cfg.groups.len() + id.index());
            // Never merge independently fine-tuned checkpoints.
            let matching = keys.iter().enumerate().find(|&(i, k)| {
                if *k != key || groups[i].profile != profile {
                    return false;
                }
                let first = groups[i].members[0];
                let a = self.activity_mut(first).unwrap().encode();
                a == self.activity_mut(id).unwrap().encode()
            });
            if let Some((i, _)) = matching {
                groups[i].members.push(id);
                continue;
            }
            keys.push(key);
            groups.push(Group {
                profile,
                members: vec![id],
            });
        }
        groups
    }

    /// Train in file order with one shuffle per group per stream window.
    /// A full run (no selection) reopens the same stream for each GPU-sized
    /// batch. Explicitly selected groups always train together.
    /// Return per-route counts and the shared training history of each group.
    pub fn pretrain<I>(
        &mut self,
        selected: Option<impl Fn(EvaluatorId) -> bool>,
        open_stream: impl Fn(&[EvaluatorId]) -> Result<I>,
        limit: i32,
        config: &TrainingConfig,
        cold: bool,
        source: &str,
    ) -> Result<Vec<Pretraining>>
    where
        I: ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
    {
        let ids: Vec<_> = EvaluatorId::trainable()
            .filter(|&id| {
                selected.as_ref().is_none_or(|matches| matches(id))
                    && self.activity_mut(id).is_some()
            })
            .collect();
        let mut results: Vec<_> = EvaluatorId::all().map(|_| Pretraining::default()).collect();
        anyhow::ensure!(!ids.is_empty(), "select at least one activity evaluator");
        let groups = self.groups(&ids, config);
        let schedule = if cold {
            config.pretraining.cold
        } else {
            config.pretraining.warm
        };
        let mut gpu = Gpu::new(schedule, limit)?;
        let mut remaining = groups.as_slice();
        while !remaining.is_empty() {
            let n = if selected.is_none() {
                batch_len(remaining, gpu.trainer_budget()?)?
            } else {
                remaining.len()
            };
            let (batch, rest) = remaining.split_at(n);
            eprintln!(
                "Training groups {}–{} of {}",
                groups.len() - remaining.len() + 1,
                groups.len() - rest.len(),
                groups.len()
            );
            let ids: Vec<_> = batch
                .iter()
                .flat_map(|g| g.members.iter().copied())
                .collect();
            let hashes = self.train_groups(
                batch,
                &mut gpu,
                open_stream(&ids)?,
                limit,
                config.activity.seed,
                &mut results,
            )?;
            for (group, hash) in batch.iter().zip(hashes) {
                let positions: u64 = group
                    .members
                    .iter()
                    .map(|id| results[id.index()].positions)
                    .sum();
                if positions == 0 {
                    continue;
                }
                let members: Vec<_> = group.members.iter().map(|id| id.name()).collect();
                let seed = config.activity.seed;
                let (width, hidden) = self.activity_mut(group.members[0]).unwrap().dimensions();
                let mut parameters = toml::toml! {
                    format = "ACT5"
                    profile = (format!("{:?}",group.profile))
                    width = (width)
                    hidden = (hidden)
                    method = "pretrain"
                    schedule = (if cold { "cold" } else { "warm" })
                    chunk_positions = (CHUNK)
                    batch_size = (schedule.batch_size)
                    min_batch = (MIN_BATCH)
                    target_batches = (schedule.target_batches)
                    rate = (decimal(schedule.rate))
                    dense_multiplier = (decimal(schedule.dense_multiplier))
                    table_epsilon = (decimal(schedule.epsilon))
                    dense_epsilon = 1e-8
                    ema_decay = (decimal(EMA_DECAY))
                    ema_warmup = true
                    seed = (seed)
                    shuffle_seed = (seed.wrapping_add(group.members[0].index() as u64))
                    limit_cp = (limit)
                    beta1 = (decimal(schedule.beta1))
                    beta2 = (decimal(schedule.beta2))
                    table_decay = (decimal(schedule.table_decay))
                    rate_floor = (decimal(RATE_FLOOR))
                    decay = (decimal(DECAY))
                };
                if cold {
                    parameters.extend(initialization());
                }
                let data = TrainingData {
                    source: source.into(),
                    samples_blake3: hash.finalize().to_hex().to_string(),
                    group_positions: Some(positions),
                    selection: toml::toml! { group = (members) },
                };
                for id in &group.members {
                    results[id.index()].step = Some(TrainingStep {
                        data: data.clone(),
                        parameters: parameters.clone(),
                    });
                }
            }
            remaining = rest;
        }
        Ok(results)
    }

    fn train_groups(
        &mut self,
        groups: &[Group],
        gpu: &mut Gpu,
        stream: impl ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
        limit: i32,
        seed: u64,
        results: &mut [Pretraining],
    ) -> Result<Vec<blake3::Hasher>> {
        let mut hashes = vec![blake3::Hasher::new(); groups.len()];
        let windows = stream.len();
        anyhow::ensure!(windows > 0, "empty pretraining stream");
        let cfg = gpu.schedule;
        let mut trainers = groups
            .iter()
            .map(|g| {
                let model = self.activity_mut(g.members[0]).unwrap();
                let mut network = model.network(seed);
                network
                    .table
                    .resize(Factors::get(g.profile).rows, [0.; WIDTH]);
                Trainer::new(gpu, &network)
            })
            .collect::<Result<Vec<_>>>()?;
        // Each group's shuffle must be independent of how many groups fit.
        let mut rngs: Vec<_> = groups
            .iter()
            .map(|g| Random(seed.wrapping_add(g.members[0].index() as u64)))
            .collect();
        let mut lookup = vec![None; results.len()];
        for (index, group) in groups.iter().enumerate() {
            for id in &group.members {
                lookup[id.index()] = Some(index);
            }
        }

        let profiles: Vec<_> = groups.iter().map(|g| g.profile).collect();
        let start = Instant::now();
        let mut fitted = 0u64;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let hashes = &mut hashes;
            scope.spawn(move || {
                for window in stream {
                    let data = window
                        .map(|rows| prepare(rows, &lookup, &profiles, &mut rngs, hashes, limit));
                    if tx.send(data).is_err() {
                        break;
                    }
                }
            });
            for (step, window) in rx.into_iter().enumerate() {
                let (data, positions) = window?;
                for (total, n) in results.iter_mut().zip(positions) {
                    total.positions += n;
                    fitted += n;
                }
                // Evaluate the learning rate at the center of the window.
                // Start the average at the first fitted weights, without a
                // contribution from the initial model.
                let average = EMA_DECAY.min(step as f32 / (step + 1) as f32);
                let progress = (step as f32 + 0.5) / windows as f32;
                let lr = cfg.rate * (RATE_FLOOR + DECAY * (1. - progress)).min(1.);
                for (trainer, rows) in trainers.iter_mut().zip(&data) {
                    gpu.train(trainer, rows, lr, average)?;
                }
                gpu.stream.synchronize()?;
                eprintln!(
                    "Window {}/{windows}, {} positions, {:.1}s",
                    step + 1,
                    fitted,
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })?;
        for (group, trainer) in groups.iter().zip(trainers) {
            group.finish(self, trainer)?;
        }
        Ok(hashes)
    }
}

#[test]
fn pooling_requires_an_explicit_group_and_identical_seeds() {
    use crate::NarrowId::{KPPvK, KPPvKP, KRPvKR};
    let mut state = EvalState::for_pretraining();
    let mut cfg = TrainingConfig::test();
    let ids = [KPPvK, KPPvKP, KRPvKR].map(EvaluatorId::Narrow);
    assert_eq!(state.groups(&ids, &cfg).len(), 3);

    cfg.pretraining.groups = vec![ids.map(|id| id.name().to_owned()).to_vec()];
    let groups = state.groups(&ids, &cfg);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].members, ids[..2]);
    assert_eq!(groups[1].members, ids[2..]);

    state.narrow[KPPvK as usize].offset = 0.1;
    assert_eq!(state.groups(&ids, &cfg).len(), 3);
}

#[test]
fn batches_use_actual_group_sizes_and_keep_shared_models_together() {
    let ids: Vec<_> = EvaluatorId::trainable().take(3).collect();
    let groups = [
        Group {
            profile: Profile::Opening,
            members: ids[..2].to_vec(),
        },
        Group {
            profile: Profile::Attack,
            members: ids[2..].to_vec(),
        },
    ];
    let first = Trainer::bytes(Profile::Opening);
    let both = first + Trainer::bytes(Profile::Attack);
    assert!(batch_len(&groups, first - 1).is_err());
    assert_eq!(batch_len(&groups, first).unwrap(), 1);
    assert_eq!(batch_len(&groups, both - 1).unwrap(), 1);
    assert_eq!(batch_len(&groups, both).unwrap(), 2);
}

#[test]
fn cold_pretraining_seeds_only_the_dense_layer() {
    let mut model = Model::<NARROW_WIDTH>::new(Profile::Pawns);
    let mut cold = model.network(4);
    assert!(cold.table.iter().flatten().all(|&v| v == 0.));
    assert!(cold.dense.output.iter().any(|&v| v != 0.));
    cold.table[0][0] = 0.25;
    model.update(&cold).unwrap();
    let warm = model.network(17);
    assert_eq!(warm.table[0][0], 0.25);
    assert_eq!(cold.dense.output, warm.dense.output);
}

#[test]
fn parallel_feature_extraction_preserves_shuffled_batches() {
    let mut lookup = vec![None; EvaluatorId::all().count()];
    let mut sample = Sample::test("8/2p4p/3k4/1pPP4/1P3P2/P3K3/8/8 w", 0);
    let id = sample.board.evaluator_id().index();
    lookup[id] = Some(0);
    let rows: Vec<_> = (0..CHUNK + 1)
        .map(|i| {
            sample.search_cp = (i % 601) as i32 - 300;
            sample
        })
        .collect();
    let mut expected: Vec<_> = rows.iter().map(|s| s.search_cp as f32).collect();
    Random(77).shuffle(&mut expected);
    let mut hashes = [blake3::Hasher::new()];
    let mut expected_hash = blake3::Hasher::new();
    for &target in &expected {
        let mut row = sample;
        row.search_cp = target as i32;
        TrainingData::hash_sample(&mut expected_hash, &row);
    }
    let (groups, counts) = prepare(
        rows,
        &lookup,
        &[Profile::Pawns],
        &mut [Random(77)],
        &mut hashes,
        300,
    );
    assert_eq!(hashes[0].finalize(), expected_hash.finalize());
    assert_eq!(counts[id] as usize, expected.len());
    assert_eq!(groups[0].len(), 2);
    assert_eq!(groups[0][0].items.len(), CHUNK);
    assert_eq!(groups[0][1].items.len(), 1);
    let targets = groups[0]
        .iter()
        .flat_map(|chunk| chunk.items.iter().map(|s| s.target));
    assert!(targets.eq(expected));
}
