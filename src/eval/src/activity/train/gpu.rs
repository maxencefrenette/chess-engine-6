//! ACT7 quantization-aware training. Overlap feature extraction for the
//! next Parquet window with the current window's CUDA updates.
mod cuda;
mod factors;
use super::*;
use crate::{
    EvalState, EvaluatorId, Fit, Sample, TrainingBatch, TrainingConfig, TrainingData, TrainingStep,
};
use cuda::{Gpu, Shape, Trainer};
use factors::Factors;
use rayon::prelude::*;
use std::collections::HashMap;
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
    weight: f32,
    slope: f32,
    scale: f32,
}
const _: () = assert!(size_of::<Item>() == 28);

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
        weight: u32,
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
            weight: weight as f32,
            slope: s.wdl_scale() as f32,
            scale: UNITS / s.units_per_pawn as f32,
        });
    }
}

// Keep one in four decisive endings when the material lead agrees with
// the search. Weight the retained examples by the inverse sampling rate.
const DECISIVE_STRIDE: u32 = 4;
const DECISIVE_GAP: i32 = 2;

fn sample_weight(s: &Sample, limit: i32) -> u32 {
    if s.search_cp.abs() < limit || (s.board.white | s.board.black).count_ones() > 16 {
        return 1;
    }
    let gap = s.board.material_balance();
    let us = if s.white_to_move { gap } else { -gap };
    if us * s.search_cp.signum() >= DECISIVE_GAP {
        DECISIVE_STRIDE
    } else {
        1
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
            let weight = sample_weight(s, limit);
            if weight > 1 && !rngs[route].next().is_multiple_of(weight) {
                continue;
            }
            counts[id] += 1;
            buckets[route].push((s, weight));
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
            for &(row, _) in &rows {
                TrainingData::hash_sample(hash, row);
            }
            rows.par_chunks(CHUNK)
                .map(|rows| {
                    let mut f = Features::default();
                    let mut data = Data {
                        items: Vec::with_capacity(rows.len()),
                        ids: Vec::with_capacity(rows.len() * 100),
                    };
                    for &(s, weight) in rows {
                        data.push(&mut f, s, weight, profile, factors, limit);
                    }
                    debug_assert!(data.ids.iter().all(|&id| usize::from(id) < factors.rows));
                    data
                })
                .collect()
        })
        .collect();
    (data, counts)
}

impl<const W: usize, const H: usize> Model<W, H> {
    fn shape(&self) -> Shape {
        Shape::of::<W, H>()
    }
    fn network(&self, seed: u64) -> Network<W, H> {
        if !self.table.is_empty() {
            return Network::from_model(self);
        }
        // Start with no residuals on top of the material and tempo prior.
        Network::new(self.profile, &mut Random(seed))
    }

    fn start(&self, gpu: &Gpu, seed: u64) -> Result<Trainer> {
        let mut network = self.network(seed);
        network
            .table
            .resize(Factors::get(self.profile).rows, [0.; W]);
        Trainer::new(gpu, &network)
    }

    fn finish(&mut self, trainer: Trainer) -> Result<()> {
        let factors = Factors::get(self.profile);
        let mut net = Network::<W, H>::zero(factors.rows);
        trainer.finish(&mut net)?;
        factors.fold(&mut net);
        *self = net.quantize(self.profile)?;
        Ok(())
    }
}

const CHUNK: usize = 16_384;
const MIN_BATCH: usize = 16;
const EMA_DECAY: f32 = 0.92;
const RATE_FLOOR: f32 = 0.025;
const DECAY: f32 = 1.36;

pub(crate) struct Route<'a> {
    profile: Profile,
    id: EvaluatorId,
    shape: Shape,
    target: &'a mut Instance,
}

fn batch_len(routes: &[Route], mut available: usize) -> Result<usize> {
    for (i, g) in routes.iter().enumerate() {
        let bytes = Trainer::bytes(g.profile, g.shape);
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
        | Profile::PiecePawns
        | Profile::Opening
        | Profile::Imbalanced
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
        for model in &mut state.activity {
            with_model!(model,m => m.profile = full(m.profile));
        }
        state
    }
}

impl<'a> TrainingBatch<'a> {
    pub(in crate::activity) fn add(&mut self, id: EvaluatorId, target: &'a mut Instance) {
        let (profile, shape) = with_model!(&*target,m => (m.profile,m.shape()));
        self.routes.push(Route {
            id,
            profile,
            shape,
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
        // Compile once per shape. Optimizers with different settings can
        // reuse the same kernels and scratch buffers on the default stream.
        let mut sizes = HashMap::<Shape, usize>::new();
        for route in routes.iter() {
            let size = sizes.entry(route.shape).or_default();
            *size = (*size).max(config.schedule(route.id, cold).1.batch_size);
        }
        let mut backends = sizes
            .into_iter()
            .map(|(shape, batch)| Ok((shape, Gpu::new(shape, batch, limit)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let mut remaining = routes.as_mut_slice();
        while !remaining.is_empty() {
            let n = batch_len(remaining, backends[&remaining[0].shape].trainer_budget()?)?;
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
                &mut backends,
                open_stream(&ids)?,
                limit,
                config,
                cold,
                &mut counts,
            )?;
            for (route, hash) in batch.iter().zip(hashes) {
                let positions = counts[route.id.index()];
                if positions == 0 {
                    continue;
                }
                let seed = config.seed;
                let (recipe, schedule) = config.schedule(route.id, cold);
                let mut parameters = toml::toml! {
                    format = "ACT7"
                    hidden_slope = (decimal(HIDDEN_SLOPE))
                    activation = "clipped_square"
                    profile = (format!("{:?}",route.profile))
                    input_scale = (INPUT_SCALE)
                    center_gain = (decimal(CENTER_GAIN))
                    center_limit_pawns = (decimal(CENTER_LIMIT))
                    score_gradient = "straight_through"
                    width = (route.shape.width)
                    hidden = (route.shape.hidden)
                    recipe = (recipe)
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
                    decisive_endgame_stride = (DECISIVE_STRIDE)
                    decisive_endgame_gap = (DECISIVE_GAP)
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
        backends: &mut HashMap<Shape, Gpu>,
        stream: impl ExactSizeIterator<Item = Result<Vec<Sample>>> + Send,
        limit: i32,
        config: &TrainingConfig,
        cold: bool,
        results: &mut [u64],
    ) -> Result<Vec<blake3::Hasher>> {
        let mut hashes = vec![blake3::Hasher::new(); routes.len()];
        let windows = stream.len();
        anyhow::ensure!(windows > 0, "empty training stream");
        let seed = config.seed;
        let mut trainers = routes
            .iter()
            .map(|route| {
                let gpu = &backends[&route.shape];
                let trainer = with_model!(&*route.target,m => m.start(gpu,seed))?;
                let (_, schedule) = config.schedule(route.id, cold);
                Ok((route.shape, schedule, trainer))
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
                let rate_scale = (RATE_FLOOR + DECAY * (1. - progress)).min(1.);
                for ((shape, schedule, trainer), rows) in trainers.iter_mut().zip(&data) {
                    backends
                        .get_mut(shape)
                        .unwrap()
                        .train(trainer, rows, *schedule, rate_scale, average)?;
                }
                backends[&trainers[0].0].stream.synchronize()?;
                eprintln!(
                    "Window {}/{windows}, {} positions, {:.1}s",
                    step + 1,
                    fitted,
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        })?;
        for (route, (_, _, trainer)) in routes.iter_mut().zip(trainers) {
            with_model!(&mut *route.target,m => m.finish(trainer))?;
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
    let mut first_model = Instance::W64H8(Model::new(Profile::Opening));
    let mut second_model = Instance::W32H4(Model::new(Profile::Attack));
    let mut batch = TrainingBatch::default();
    batch.add(ids.next().unwrap(), &mut first_model);
    batch.add(ids.next().unwrap(), &mut second_model);
    let routes = batch.routes;
    let first = Trainer::bytes(Profile::Opening, Shape::of::<64, 8>());
    let both = first + Trainer::bytes(Profile::Attack, Shape::of::<32, 4>());
    assert!(batch_len(&routes, first - 1).is_err());
    assert_eq!(batch_len(&routes, first).unwrap(), 1);
    assert_eq!(batch_len(&routes, both - 1).unwrap(), 1);
    assert_eq!(batch_len(&routes, both).unwrap(), 2);
}

#[test]
fn direct_training_starts_with_mirrored_pairs() {
    fn check<const W: usize, const H: usize>() {
        let net = Model::<W, H>::new(Profile::Attack).network(4);
        let h = &net.dense;
        for j in 0..H / 2 {
            assert_ne!(h.output[j], 0.);
            assert_eq!(h.output[j], -h.output[j + H / 2]);
            for i in 0..W {
                assert_eq!(h.hidden[0][i][j], h.hidden[1][i][j + H / 2]);
            }
        }
    }
    check::<32, 4>();
    check::<32, 8>();
    check::<64, 4>();
    check::<64, 8>();
    check::<64, 16>();
    check::<128, 16>();
}

#[test]
fn cold_training_seeds_only_the_dense_layer() {
    let mut model = Model::<32, 8>::new(Profile::Pawns);
    let mut cold = model.network(4);
    assert!(cold.table.iter().flatten().all(|&v| v == 0.));
    assert!(cold.dense.output.iter().any(|&v| v != 0.));
    cold.table[0][0] = 0.25;
    model = cold.quantize(model.profile).unwrap();
    let warm = model.network(17);
    assert_eq!(warm.table[0][0], 0.25);
    assert_eq!(cold.dense.output, warm.dense.output);
}

#[test]
fn decisive_sampling_requires_a_material_lead_for_the_predicted_winner() {
    let mut s = Sample::test("8/4k3/8/8/2PP4/8/4K3/8 w", 300);
    assert_eq!(sample_weight(&s, 300), DECISIVE_STRIDE);
    s.white_to_move = false;
    assert_eq!(sample_weight(&s, 300), 1);
    s.search_cp = -301;
    assert_eq!(sample_weight(&s, 300), DECISIVE_STRIDE);
    s.search_cp = -299;
    assert_eq!(sample_weight(&s, 300), 1);
    let one = Sample::test("8/4k3/8/8/3P4/8/4K3/8 w", 301);
    assert_eq!(sample_weight(&one, 300), 1);
    let opening = Sample::test("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w", 401);
    assert_eq!(sample_weight(&opening, 300), 1);
}

#[test]
fn only_retained_examples_count_towards_a_fit() {
    let s = Sample::test("8/4k3/8/8/2PP4/8/4K3/8 w", 320);
    let mut lookup = vec![None; EvaluatorId::all().count()];
    let id = s.board.evaluator_id().index();
    lookup[id] = Some(0);
    let mut hashes = [blake3::Hasher::new()];
    let (routes, counts) = prepare(
        vec![s; 128],
        &lookup,
        &[Profile::Pawns],
        &mut [Random(77)],
        &mut hashes,
        300,
    );
    let items = &routes[0][0].items;
    assert!((1..128).contains(&items.len()));
    assert_eq!(counts[id], items.len() as u64);
    let mut hash = blake3::Hasher::new();
    for item in items {
        assert_eq!(item.weight, DECISIVE_STRIDE as f32);
        TrainingData::hash_sample(&mut hash, &s);
    }
    assert_eq!(hashes[0].finalize(), hash.finalize());
}

#[test]
fn parallel_feature_extraction_preserves_shuffled_batches() {
    let mut lookup = vec![None; EvaluatorId::all().count()];
    let mut sample = Sample::test("8/2p1pp1p/3k4/1pPP4/1P3P2/P3K3/8/8 w", 0);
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
    let mut opening = Instance::W128H16(Model::new(Profile::Opening));
    let mut endgame = Instance::W32H4(Model::new(Profile::Minors));
    let config = TrainingConfig::test_recipes(&format!(
        r#"
[recipes.small]
evaluators = [{:?}]
cold.batch_size = 24
cold.rate = 0.0003
"#,
        ids[1].name()
    ))?;
    let loss = |s: &Sample, model: &Instance| s.cross_entropy(model, 300);
    let initial = [loss(&examples[0], &opening), loss(&examples[1], &endgame)];
    let mut batch = TrainingBatch::default();
    opening.prepare_training(ids[0], &mut batch);
    endgame.prepare_training(ids[1], &mut batch);
    let fits = batch.train_gpu(
        |batch_ids| {
            assert_eq!(batch_ids, ids);
            Ok(std::iter::once(Ok(examples.repeat(1024))))
        },
        300,
        &config,
        true,
        "test",
    )?;
    for (i, model) in [&opening, &endgame].into_iter().enumerate() {
        let fit = &fits[i];
        assert_eq!(fit.id, ids[i]);
        assert_eq!(fit.positions, 1024);
        let params = &fit.step.parameters;
        assert_eq!(params["width"].as_integer(), Some([128, 32][i]));
        assert_eq!(params["hidden"].as_integer(), Some([16, 4][i]));
        assert_eq!(params["recipe"].as_str(), Some(["default", "small"][i]));
        assert_eq!(
            params["batch_size"].as_integer(),
            Some([config.cold.batch_size as i64, 24][i])
        );
        assert!(loss(&examples[i], model) < initial[i]);
    }
    Ok(())
}
