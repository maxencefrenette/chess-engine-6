//! ACT4 quantization-aware pretraining. Overlap feature extraction for the
//! next Parquet window with the current window's CUDA updates.
mod cuda;
use super::*;
use crate::{EvalState, EvaluatorId, Sample, TrainingConfig, TrainingData, TrainingStep};
use cuda::{Gpu, Trainer};
use rayon::prelude::*;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    offset: u32,
    us: u8,
    them: u8,
    material: i8,
    capture: i8,
    target: f32,
    slope: f32,
    scale: f32,
}
const _: () = assert!(size_of::<Item>() == 20);

#[derive(Default)]
struct Data {
    ids: Vec<u16>,
    items: Vec<Item>,
}

impl Data {
    fn push(&mut self, f: &mut Features, s: &Sample, profile: Profile, limit: i32) {
        f.fill(&s.board, s.white_to_move, profile);
        let [a, b] = f.sides.each_ref().map(|side| side.as_slice());
        self.items.push(Item {
            offset: u32::try_from(self.ids.len()).unwrap(),
            us: a.len().try_into().unwrap(),
            them: b.len().try_into().unwrap(),
            material: f.material.try_into().unwrap(),
            capture: f.capture.try_into().unwrap(),
            target: s.search_cp.clamp(-limit, limit) as f32,
            slope: s.wdl_scale() as f32,
            scale: UNITS / s.units_per_pawn as f32,
        });
        self.ids.extend_from_slice(a);
        self.ids.extend_from_slice(b);
    }
}

fn prepare(
    samples: Vec<Sample>,
    lookup: &[Option<usize>],
    profiles: &[Profile],
    rngs: &mut [Random],
    hashes: &mut [blake3::Hasher],
    batch: usize,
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
        let tail = rows.len() % batch;
        if tail < batch / 4 {
            for s in rows.drain(rows.len() - tail..) {
                counts[s.board.evaluator_id().index()] -= 1;
            }
        }
    }
    // A single pooled group can dominate a window. Keep batch boundaries
    // intact and collect in shuffle order regardless of the worker count.
    let chunk = 16_384usize.div_ceil(batch) * batch;
    let data = buckets
        .into_par_iter()
        .zip(profiles)
        .zip(hashes)
        .map(|((rows, &profile), hash)| {
            // Hash the actual group stream after shuffling and dropping short tails.
            for row in &rows {
                TrainingData::hash_sample(hash, row);
            }
            rows.par_chunks(chunk)
                .map(|rows| {
                    let mut f = Features::default();
                    let mut data = Data {
                        items: Vec::with_capacity(rows.len()),
                        ids: Vec::with_capacity(rows.len() * 100),
                    };
                    for &s in rows {
                        data.push(&mut f, s, profile, limit);
                    }
                    assert!(data.ids.iter().all(|&id| usize::from(id) < profile.rows()));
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
    fn encode(&self) -> Vec<u8>;
    fn network(&self, seed: u64) -> Network;
    fn update(&mut self, net: &Network) -> Result<()>;
}

impl<const W: usize> Seed for Model<W> {
    fn profile(&self) -> Profile {
        self.profile
    }

    fn encode(&self) -> Vec<u8> {
        self.encode()
    }

    fn network(&self, seed: u64) -> Network {
        if !self.table.is_empty() {
            return Network::from_model(self);
        }
        // Start unseen feature rows at zero so they stay out of the checkpoint.
        let mut network = Network::zero(self.profile.rows());
        network.initialize_dense::<W>(&mut Random(seed));
        network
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

const RATE_FLOOR: f32 = 0.025;
const DECAY: f32 = 1.75;

struct Group {
    profile: Profile,
    members: Vec<EvaluatorId>,
}

impl Group {
    fn finish(&self, state: &mut EvalState, trainer: Trainer) -> Result<()> {
        let mut net = Network::zero(self.profile.rows());
        trainer.finish(&mut net)?;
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
    /// Keep the complete ACT4 tables until fine-tuning. Loading a seed through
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
                let parameters = toml::toml! {
                    method = "pretrain"
                    schedule = (if cold { "cold" } else { "warm" })
                    batch_size = (schedule.batch_size)
                    rate = (decimal(schedule.rate))
                    table_epsilon = (decimal(schedule.epsilon))
                    dense_epsilon = 1e-8
                    ema_decay = 0.9
                    seed = (seed)
                    shuffle_seed = (seed.wrapping_add(group.members[0].index() as u64))
                    limit_cp = (limit)
                    beta1 = 0.9
                    beta2 = 0.995
                    rate_floor = (decimal(RATE_FLOOR))
                    decay = (decimal(DECAY))
                };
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
                Trainer::new(gpu, &model.network(seed))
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
                    let data = window.map(|rows| {
                        prepare(
                            rows,
                            &lookup,
                            &profiles,
                            &mut rngs,
                            hashes,
                            cfg.batch_size,
                            limit,
                        )
                    });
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
                let progress = (step + 1) as f32 / windows as f32;
                let lr = cfg.rate * (RATE_FLOOR + DECAY * (1. - progress)).min(1.);
                for (trainer, rows) in trainers.iter_mut().zip(&data) {
                    gpu.train(trainer, rows, lr)?;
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
fn pooled_routes_have_compatible_feature_layouts() {
    let mut state = EvalState::for_pretraining();
    let cfg = TrainingConfig::test();
    for group in &cfg.pretraining.groups {
        let mut layouts = group.iter().map(|name| {
            let id = EvaluatorId::trainable()
                .find(|id| id.name() == name)
                .unwrap_or_else(|| panic!("unknown pretraining route {name}"));
            state.activity_mut(id).unwrap().profile()
        });
        let first = layouts.next().unwrap();
        assert!(layouts.all(|size| size == first), "{group:?}");
    }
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
    let batch = 300;
    let rows: Vec<_> = (0..60 * batch + 1)
        .map(|i| {
            sample.search_cp = (i % 601) as i32 - 300;
            sample
        })
        .collect();
    let mut expected: Vec<_> = rows.iter().map(|s| s.search_cp as f32).collect();
    Random(77).shuffle(&mut expected);
    expected.pop();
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
        batch,
        300,
    );
    assert_eq!(hashes[0].finalize(), expected_hash.finalize());
    assert_eq!(counts[id] as usize, expected.len());
    assert!(groups[0].len() > 1);
    assert!(
        groups[0]
            .iter()
            .all(|chunk| chunk.items.len().is_multiple_of(batch))
    );
    let targets = groups[0]
        .iter()
        .flat_map(|chunk| chunk.items.iter().map(|s| s.target));
    assert!(targets.eq(expected));
}
