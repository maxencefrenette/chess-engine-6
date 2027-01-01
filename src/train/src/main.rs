use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task, parquet::Partition};
use chess_eval::{
    Artifact, EvalState, Evaluator, EvaluatorId, TrainingConfig, TrainingLoss, TrainingStep,
    total_error,
};
use clap::Parser;
use rayon::prelude::*;
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Totals {
    count: usize,
    before: f64,
    after: f64,
}

impl Totals {
    fn add(&mut self, count: usize, loss: TrainingLoss) {
        self.count += count;
        self.before += loss.before;
        self.after += loss.after;
    }

    fn report(&self, label: &str) {
        let n = self.count as f64;
        if self.count == 0 {
            println!("{label} (0 positions): n/a");
        } else {
            println!(
                "{label} ({} positions): {:.7} -> {:.7} nats",
                self.count,
                self.before / n,
                self.after / n
            );
        }
    }
}

fn fit(
    data: &Partition,
    model: &mut dyn Evaluator,
    limit: i32,
    config: &TrainingConfig,
) -> Result<(TrainingLoss, TrainingLoss)> {
    let before = total_error(model, &data.validation, limit)?;
    let loss = model.train_cpu(&data.training, limit, config)?;
    let after = if loss.after != loss.before {
        total_error(model, &data.validation, limit)?
    } else {
        before
    };
    Ok((loss, TrainingLoss { before, after }))
}

#[derive(Parser)]
#[command(about = "Fit evaluator weights without overwriting existing files")]
struct Args {
    /// Initialize from scratch even if weights/ contains a trained model.
    #[arg(long, group = "source", conflicts_with = "init_from")]
    cold: bool,
    /// Re-encode existing checkpoints without fitting.
    #[arg(long, requires="from", conflicts_with_all=["init_from","train_positions","test_positions","start"])]
    repack: bool,
    /// Skip N positions in the neural training stream before sampling.
    #[arg(long)]
    start: Option<usize>,
    /// Output directory for new files.
    #[arg(long, default_value = "weights", value_name = "DIR")]
    weights: std::path::PathBuf,
    /// Require existing weights in this directory for every selected evaluator.
    #[arg(long, group = "source", value_name = "DIR")]
    from: Option<std::path::PathBuf>,
    /// Initialize selected targets from one compatible evaluator in the source directory.
    #[arg(long, requires = "evaluators")]
    init_from: Option<String>,
    /// Training positions to sample before evaluator selection.
    #[arg(long)]
    train_positions: Option<usize>,
    /// CPU validation positions to sample before evaluator selection.
    #[arg(long)]
    test_positions: Option<usize>,
    /// Print available evaluator names and exit.
    #[arg(long, conflicts_with = "evaluators")]
    list: bool,
    /// Evaluators, families, phases or training recipes (activity, trees, rook-minor). Defaults to all.
    evaluators: Vec<String>,
}

fn initialize(targets: &Targets, args: &Args) -> Result<(EvalState, Vec<Option<Artifact>>)> {
    // Check the entire selection before scanning Parquet. The final save also
    // refuses existing files in case two runs race for the same destination.
    let mut state = EvalState::for_training();
    let seed = args.init_from.as_deref().map(Targets::source).transpose()?;
    let dir = args.from.as_deref().unwrap_or(Path::new("weights"));
    let mut inputs = Vec::new();
    let mut history = vec![None; EvaluatorId::all().count()];
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let path = id.weight_path(&args.weights);
        for path in [&path, &path.with_extension("toml")] {
            ensure!(
                !path.try_exists()? && !path.is_symlink(),
                "refusing to overwrite {}. Use --weights <new-directory>",
                path.display()
            );
        }
        if args.cold {
            continue;
        }
        let input = seed.unwrap_or(id).weight_path(dir);
        if seed.is_some()
            || args.from.is_some()
            || input.try_exists()?
            || input.is_symlink()
            || input.with_extension("toml").try_exists()?
        {
            inputs.push((id, model, input));
        }
    }
    let loaded = inputs
        .into_par_iter()
        .map(|(id, model, input)| {
            Artifact::load(model, &input)
                .map(|meta| (id, meta))
                .with_context(|| format!("initializing {}", id.name()))
        })
        .collect::<Result<Vec<_>>>()?;
    for (id, meta) in loaded {
        history[id.index()] = Some(meta);
    }
    Ok((state, history))
}

fn report_time(elapsed: Duration, positions: u64, total: Duration) {
    println!(
        "Training run: {:.3} s, {positions} fitted positions",
        elapsed.as_secs_f64()
    );
    println!(
        "Cumulative training time for saved weights: {:.3} s",
        total.as_secs_f64()
    );
}

// This changes only the encoding. There is no training step to charge.
fn repack(state: &mut EvalState, history: &[Option<Artifact>], output: &Path) -> Result<()> {
    state
        .instances()
        .filter_map(|(id, model)| Some((id, model, history[id.index()].clone()?)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .try_for_each(|(id, model, metadata)| {
            model
                .prepare(&id.weight_path(output), Some(id))?
                .publish(metadata.repack(id))
                .map(|_| ())
        })
}

struct Pending {
    id: EvaluatorId,
    positions: u64,
    step: TrainingStep,
    checkpoint: chess_eval::Checkpoint,
    work: u128,
}

fn gpu(
    state: &mut EvalState,
    ids: &[EvaluatorId],
    stride: usize,
    cold: bool,
    config: &Config,
    settings: &TrainingConfig,
    args: &Args,
) -> Result<Vec<Pending>> {
    let start = args.start.unwrap_or_default();
    let stream = config
        .dataset
        .training_stream(start, args.train_positions)?;
    let count = stream.count;
    let window = chess_dataset::parquet::TrainingStream::WINDOW;
    eprintln!(
        "{} networks, Parquet rows {start}..{}, stride {stride}",
        ids.len(),
        start + count
    );
    let mut fits = state.train_gpu(
        ids,
        |batch| stream.windows(batch, stride),
        config.wdl.limit_cp,
        settings,
        cold,
        &config.dataset.parquet.to_string_lossy(),
    )?;
    let jobs = state
        .instances()
        .filter_map(|(id, model)| {
            let fit = &mut fits[id.index()];
            Some((id, model, fit.positions, fit.step.take()?))
        })
        .collect::<Vec<_>>();
    jobs.into_par_iter()
        .map(|(id, model, positions, mut step)| {
            step.data.selection = toml::toml! {
                split = "train"
                start = (start)
                stride = (stride)
                train_positions = (count)
                window_positions = (window)
            };
            let checkpoint = model.prepare(&id.weight_path(&args.weights), Some(id))?;
            Ok(Pending {
                id,
                positions,
                step,
                checkpoint,
                work: positions.into(),
            })
        })
        .collect()
}

fn cpu(
    state: &mut EvalState,
    ids: Vec<EvaluatorId>,
    config: &Config,
    settings: &TrainingConfig,
    output: &Path,
) -> Result<Vec<Pending>> {
    let limit = config.wdl.limit_cp;
    let partitions = config.partitions(&Targets::exact(ids))?;
    let jobs = state
        .instances()
        .filter_map(|(id, model)| {
            let data = &partitions[id.index()];
            (data.training.height() > 0).then_some((id, model, data))
        })
        .collect::<Vec<_>>();
    let mut training = Totals::default();
    let mut validation = Totals::default();
    let results = jobs
        .into_par_iter()
        .map(|(id, model, data)| {
            let timer = Instant::now();
            let mut step = TrainingStep::cpu(
                model,
                &data.training,
                &config.dataset.parquet.to_string_lossy(),
                settings,
                limit,
            )?;
            step.data.selection = toml::toml! {
                split = "train"
                train_positions = (config.dataset.train_positions)
            };
            let (loss, valid) = fit(data, model, limit, settings)?;
            let checkpoint = model.prepare(&id.weight_path(output), Some(id))?;
            let pending = Pending {
                id,
                positions: data.training.height() as u64,
                step,
                checkpoint,
                work: timer.elapsed().as_nanos(),
            };
            Ok((pending, loss, valid, data.validation.height()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut pending = Vec::new();
    for (job, loss, valid, count) in results {
        training.add(job.positions as usize, loss);
        validation.add(count, valid);
        pending.push(job);
    }
    training.report("CPU training");
    validation.report("CPU validation");
    Ok(pending)
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    let started = Instant::now();
    let Some(targets) =
        Targets::select(Task::Train, std::mem::take(&mut args.evaluators), args.list)?
    else {
        return Ok(());
    };
    let (mut state, mut history) = initialize(&targets, &args)?;
    if args.repack {
        return repack(&mut state, &history, &args.weights);
    }
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    let config = Config::sample(
        args.train_positions.or(Some(settings.cpu.train_positions)),
        args.test_positions,
    )?;
    let mut batches = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut cpu_ids = Vec::new();
    for id in EvaluatorId::trainable().filter(|&id| targets.matches(id)) {
        if let Some(stride) = settings.stride(id) {
            let cold = history[id.index()].is_none();
            batches.entry((stride, cold)).or_default().push(id);
        } else {
            cpu_ids.push(id);
        }
    }
    ensure!(
        args.start.is_none() || cpu_ids.is_empty(),
        "--start requires neural evaluators only"
    );
    let mut last = started;
    let mut pending = Vec::new();
    let mut record = |jobs: Vec<Pending>| {
        let now = Instant::now();
        let mut budget = Budget {
            wall_ns: (now - last).as_nanos() as u64,
            work_ns: jobs.iter().map(|j| j.work).sum(),
        };
        last = now;
        for job in jobs {
            let cost = budget.allocate(job.work);
            let prior = history[job.id.index()].take();
            let artifact = Artifact::fit(prior, job.id, job.step, job.positions, cost);
            pending.push((job.id, job.positions, job.checkpoint, artifact));
        }
    };
    for ((stride, cold), ids) in batches {
        record(gpu(
            &mut state, &ids, stride, cold, &config, &settings, &args,
        )?);
    }
    if !cpu_ids.is_empty() {
        record(cpu(&mut state, cpu_ids, &config, &settings, &args.weights)?);
    }
    ensure!(
        !pending.is_empty(),
        "no training positions for the selected evaluators"
    );
    let mut positions = 0;
    let mut total = Duration::ZERO;
    for (id, n, checkpoint, artifact) in pending {
        let metadata = checkpoint
            .publish(artifact)
            .with_context(|| format!("saving {}", id.name()))?;
        positions += n;
        total += Duration::from_nanos(metadata.elapsed_ns);
        println!(
            "{}: {n} fitted positions, {} tracked total",
            id.name(),
            metadata.positions
        );
    }
    report_time(last - started, positions, total);
    Ok(())
}

// Split elapsed time (including shared setup) by each worker's share of the work.
// Subtract allocated shares so rounding never loses time across checkpoints.
struct Budget {
    wall_ns: u64,
    work_ns: u128,
}

impl Budget {
    fn allocate(&mut self, work: u128) -> u64 {
        let share = (self.wall_ns as u128 * work / self.work_ns.max(1)) as u64;
        self.work_ns -= work;
        self.wall_ns -= share;
        share
    }
}

#[test]
fn parallel_shares_sum_to_wall_time() {
    let mut budget = Budget {
        wall_ns: 101,
        work_ns: 300,
    };
    assert_eq!(budget.allocate(100), 33);
    assert_eq!(budget.allocate(200), 68);
}

#[test]
fn directory_flags_require_unique_values() {
    for args in [
        "--weights",
        "--weights --from old",
        "--weights one --weights two",
        "--from",
    ] {
        assert!(
            Args::try_parse_from(std::iter::once("train").chain(args.split_whitespace())).is_err()
        );
    }
    let args = Args::try_parse_from(["train", "endgame", "--weights", "results/run-1"]).unwrap();
    assert_eq!(args.evaluators, ["endgame"]);
    assert_eq!(args.weights, Path::new("results/run-1"));
}

#[test]
fn conflicting_sources_are_rejected() {
    for args in [
        "--cold --from seed",
        "--cold --init-from source openings",
        "--repack",
        "--repack --from seed --train-positions 10",
    ] {
        assert!(
            Args::try_parse_from(std::iter::once("train").chain(args.split_whitespace())).is_err()
        );
    }
}
