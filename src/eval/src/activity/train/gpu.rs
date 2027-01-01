//! ACT5 quantization-aware training. Overlap feature extraction for the
//! next Parquet window with the current window's CUDA updates.
mod cuda;
mod factors;
use super::*;
use crate::{EvalState, EvaluatorId, Fit, Sample, TrainingConfig, TrainingData, TrainingStep};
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
        if let Some(route) = lookup[id] {
            counts[id] += 1;
            buckets[route].push(s);
        }
    }
    for (rows, rng) in buckets.iter_mut().zip(rngs) {
        rng.shuffle(rows);
    }
    // Large routes can use multiple workers. Preserve their shuffle order.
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

impl<const W: usize> Model<W> {
    fn network(&self, seed: u64) -> Network {
        if !self.table.is_empty() {
            return Network::from_model(self);
        }
        // Start with no residuals on top of the material and tempo prior.
        Network::new::<W>(self.profile, &mut Random(seed))
    }

    fn update(&mut self, net: &Network) -> Result<()> {
        *self = net.quantize(self.profile)?;
        Ok(())
    }
}

const CHUNK: usize = 16_384;
const MIN_BATCH: usize = 16;
const EMA_DECAY: f32 = 0.6;
const RATE_FLOOR: f32 = 0.025;
const DECAY: f32 = 1.75;

#[derive(Default)]
pub struct TrainingBatch<'a> {
    pub cpu: Vec<(EvaluatorId, &'a mut dyn crate::CpuTrainer)>,
    routes: Vec<Route<'a>>,
}

pub(in crate::activity) enum Target<'a> {
    Wide(&'a mut Activity),
    Narrow(&'a mut Narrow),
}

struct Route<'a> {
    profile: Profile,
    id: EvaluatorId,
    target: Target<'a>,
}

impl Route<'_> {
    fn finish(&mut self, trainer: Trainer) -> Result<()> {
        let factors = Factors::get(self.profile);
        let mut net = Network::zero(factors.rows);
        trainer.finish(&mut net)?;
        factors.fold(&mut net);
        match &mut self.target {
            Target::Wide(model) => model.update(&net),
            Target::Narrow(model) => model.update(&net),
        }
    }
}

fn batch_len(routes: &[Route], mut available: usize) -> Result<usize> {
    for (i, g) in routes.iter().enumerate() {
        let bytes = Trainer::bytes(g.profile);
        if bytes > available {
            anyhow::ensure!(
                i > 0,
                "insufficient GPU memory for {} (need {bytes} bytes, budget {available})",
                g.id.name()
            );
            return Ok(i);
        }
        available -= bytes;
    }
    Ok(routes.len())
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
    /// Optimize the complete feature tables, then pack only reachable rows for inference.
    pub fn for_training() -> Self {
        let mut state = Self::empty();
        for model in state.general.iter_mut().chain(&mut state.queenless) {
            model.profile = full(model.profile);
        }
        state
    }
}

impl<'a> TrainingBatch<'a> {
    pub(in crate::activity) fn add(&mut self, id: EvaluatorId, target: Target<'a>) {
        let profile = match &target {
            Target::Wide(model) => model.profile,
            Target::Narrow(model) => model.profile,
        };
        self.routes.push(Route {
            id,
            profile,
            target,
        });
    }

    /// Each model has its own optimizer. Reopen the input when device memory
    /// requires more than one batch of models.
    pub fn train_gpu<I>(
        &mut self,
        open_stream: impl Fn(&[EvaluatorId]) -> Result<I>,
        limit: i32,
        config: &TrainingConfig,
        cold: bool,
        source: &str,
    ) -> Result<Vec<Fit>>
    where
        I: ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
    {
        let routes = &mut self.routes;
        let total = routes.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(total);
        let mut counts = vec![0; EvaluatorId::all().count()];
        let schedule = if cold { config.cold } else { config.warm };
        let mut gpu = Gpu::new(schedule, limit)?;
        let mut remaining = routes.as_mut_slice();
        while !remaining.is_empty() {
            let n = batch_len(remaining, gpu.trainer_budget()?)?;
            let first = total - remaining.len() + 1;
            let (batch, rest) = remaining.split_at_mut(n);
            eprintln!(
                "Training routes {}–{} of {}",
                first,
                total - rest.len(),
                total
            );
            let ids: Vec<_> = batch.iter().map(|r| r.id).collect();
            let hashes = Self::train_routes(
                batch,
                &mut gpu,
                open_stream(&ids)?,
                limit,
                config.seed,
                &mut counts,
            )?;
            for (route, hash) in batch.iter().zip(hashes) {
                let positions = counts[route.id.index()];
                if positions == 0 {
                    continue;
                }
                let seed = config.seed;
                let width = match route.target {
                    Target::Wide(_) => WIDTH,
                    Target::Narrow(_) => NARROW_WIDTH,
                };
                let mut parameters = toml::toml! {
                    format = "ACT5"
                    profile = (format!("{:?}",route.profile))
                    width = (width)
                    hidden = (HIDDEN)
                    method = "cuda"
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
                    shuffle_seed = (seed.wrapping_add(route.id.index() as u64))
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
                    selection: toml::Table::new(),
                };
                results.push(Fit {
                    id: route.id,
                    positions,
                    work: positions.into(),
                    step: TrainingStep { data, parameters },
                });
            }
            remaining = rest;
        }
        Ok(results)
    }

    fn train_routes(
        routes: &mut [Route],
        gpu: &mut Gpu,
        stream: impl ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
        limit: i32,
        seed: u64,
        results: &mut [u64],
    ) -> Result<Vec<blake3::Hasher>> {
        let mut hashes = vec![blake3::Hasher::new(); routes.len()];
        let windows = stream.len();
        anyhow::ensure!(windows > 0, "empty training stream");
        let cfg = gpu.schedule;
        let mut trainers = routes
            .iter()
            .map(|g| {
                let mut network = match &g.target {
                    Target::Wide(model) => model.network(seed),
                    Target::Narrow(model) => model.network(seed),
                };
                network
                    .table
                    .resize(Factors::get(g.profile).rows, [0.; WIDTH]);
                Trainer::new(gpu, &network)
            })
            .collect::<Result<Vec<_>>>()?;
        // Each route's shuffle must be independent of how many routes fit.
        let mut rngs: Vec<_> = routes
            .iter()
            .map(|g| Random(seed.wrapping_add(g.id.index() as u64)))
            .collect();
        let mut lookup = vec![None; results.len()];
        for (index, route) in routes.iter().enumerate() {
            lookup[route.id.index()] = Some(index);
        }

        let profiles: Vec<_> = routes.iter().map(|g| g.profile).collect();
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
                    *total += n;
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
        for (route, trainer) in routes.iter_mut().zip(trainers) {
            route.finish(trainer)?;
        }
        Ok(hashes)
    }
}

#[test]
fn every_trainable_evaluator_registers_one_job() {
    let mut state = EvalState::for_training();
    let ids: Vec<_> = EvaluatorId::trainable().collect();
    let batch = state.prepare_training(&ids);
    let gpu = batch.routes.iter().map(|r| r.id);
    let cpu = batch.cpu.iter().map(|(id, _)| *id);
    assert!(gpu.eq(ids.iter().copied().filter(|id| id.is_activity())));
    assert!(cpu.eq(ids.iter().copied().filter(|id| !id.is_activity())));
}

#[test]
fn batches_use_actual_model_sizes() {
    let mut ids = EvaluatorId::trainable();
    let mut models = [Profile::Opening, Profile::Attack].map(Activity::new);
    let routes = models.each_mut().map(|model| Route {
        profile: model.profile,
        id: ids.next().unwrap(),
        target: Target::Wide(model),
    });
    let first = Trainer::bytes(Profile::Opening);
    let both = first + Trainer::bytes(Profile::Attack);
    assert!(batch_len(&routes, first - 1).is_err());
    assert_eq!(batch_len(&routes, first).unwrap(), 1);
    assert_eq!(batch_len(&routes, both - 1).unwrap(), 1);
    assert_eq!(batch_len(&routes, both).unwrap(), 2);
}

#[test]
fn direct_compact_training_starts_with_four_mirrored_pairs() {
    let mut state = EvalState::for_training();
    check(&mut state.general[0]);
    check(&mut state.queenless[0]);
    check(&mut state.narrow[0]);
    fn check<const W: usize>(seed: &mut Model<W>) {
        let net = seed.network(4);
        let h = &net.dense;
        for j in 0..HIDDEN / 2 {
            assert_ne!(h.output[j], 0.);
            assert_eq!(h.output[j], -h.output[j + HIDDEN / 2]);
            for i in 0..WIDTH {
                assert_eq!(h.hidden[0][i][j], h.hidden[1][i][j + HIDDEN / 2]);
            }
        }
        seed.update(&net).unwrap();
    }
}

#[test]
fn cold_training_seeds_only_the_dense_layer() {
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
    let (routes, counts) = prepare(
        rows,
        &lookup,
        &[Profile::Pawns],
        &mut [Random(77)],
        &mut hashes,
        300,
    );
    assert_eq!(hashes[0].finalize(), expected_hash.finalize());
    assert_eq!(counts[id] as usize, expected.len());
    assert_eq!(routes[0].len(), 2);
    assert_eq!(routes[0][0].items.len(), CHUNK);
    assert_eq!(routes[0][1].items.len(), 1);
    let targets = routes[0]
        .iter()
        .flat_map(|chunk| chunk.items.iter().map(|s| s.target));
    assert!(targets.eq(expected));
}

#[test]
#[ignore = "requires NVIDIA GPU, NVRTC and cuBLAS"]
fn cuda_learns_independent_opening_and_endgame_targets() -> Result<()> {
    let examples = [
        Sample::test("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b", 50),
        Sample::test("1n5k/8/8/8/8/8/PP6/1N2K3 w", 150),
    ];
    let ids = examples.map(|s| s.board.evaluator_id());
    let mut state = EvalState::for_training();
    let config = TrainingConfig::test();
    let loss = |state: &EvalState| {
        examples.map(|s| s.cross_entropy(state.evaluator(s.board.evaluator_id()), 300))
    };
    let initial = loss(&state);
    let fits = state.prepare_training(&ids).train_gpu(
        |_| Ok(std::iter::once(Ok(examples.repeat(1024)))),
        300,
        &config,
        true,
        "test",
    )?;
    for (i, id) in ids.into_iter().enumerate() {
        let fit = &fits[i];
        assert_eq!(fit.id, id);
        assert_eq!(fit.positions, 1024);
        let step = &fit.step;
        assert_eq!(step.parameters["hidden"].as_integer(), Some(8));
        assert!(loss(&state)[i] < initial[i]);
    }
    Ok(())
}
