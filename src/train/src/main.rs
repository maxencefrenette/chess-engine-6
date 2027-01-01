use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task, parquet::Partition};
use chess_eval::{
    Artifact, EvalState, Evaluator, EvaluatorId, Pretraining, TrainingConfig, TrainingLoss,
    TrainingStep, total_error,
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
    distill: bool,
) -> Result<(TrainingLoss, TrainingLoss)> {
    let before = total_error(model, &data.validation, limit)?;
    let loss = if data.training.height() == 0 {
        TrainingLoss {
            before: 0.,
            after: 0.,
        }
    } else if distill {
        model.distill(&data.training, limit)?
    } else {
        model.train(&data.training, limit, config)?
    };
    let after = if distill || loss.after != loss.before {
        total_error(model, &data.validation, limit)?
    } else {
        before
    };
    Ok((loss, TrainingLoss { before, after }))
}

#[derive(Parser)]
#[command(about = "Fit evaluator weights without overwriting existing files")]
struct Args {
    /// Train activity models on the GPU using the full Parquet training split unless capped.
    #[arg(long, requires = "source", conflicts_with = "test_positions")]
    pretrain: bool,
    /// Initialize from scratch even if weights/ contains a trained model.
    #[arg(long, group = "source", conflicts_with_all = ["init_from", "distill"])]
    cold: bool,
    /// Compress the selected activity readouts from 16 to 8 units.
    #[arg(long, requires_all = ["from", "evaluators"], conflicts_with = "pretrain")]
    distill: bool,
    /// Re-encode existing checkpoints without changing their training history.
    #[arg(
        long,
        requires = "from",
        conflicts_with_all = ["distill", "pretrain", "init_from", "train_positions", "test_positions"]
    )]
    repack: bool,
    /// Skip N training positions before evaluator selection.
    #[arg(long, requires = "pretrain")]
    start: Option<usize>,
    /// Use every Nth position within each piece count, before evaluator selection.
    #[arg(long, requires = "pretrain")]
    stride: Option<std::num::NonZeroUsize>,
    /// Output directory for new files. Pretraining defaults to build/pretrained.
    #[arg(
        long,
        default_value = "weights",
        default_value_if("pretrain", "true", "build/pretrained"),
        value_name = "DIR"
    )]
    weights: std::path::PathBuf,
    /// Require weights from this directory. Only fine-tuning auto-loads weights/.
    #[arg(long, group = "source", value_name = "DIR")]
    from: Option<std::path::PathBuf>,
    /// Initialize selected targets from one compatible evaluator in the source directory.
    #[arg(long, requires = "evaluators")]
    init_from: Option<String>,
    /// Training positions to sample before evaluator selection.
    #[arg(long)]
    train_positions: Option<usize>,
    /// Test positions to sample before evaluator selection.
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
    let mut state = if args.pretrain {
        EvalState::for_pretraining()
    } else {
        EvalState::empty()
    };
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

fn score_fixed(
    state: &EvalState,
    partitions: &[Partition],
    limit: i32,
) -> Result<(Totals, Totals)> {
    let mut training = Totals::default();
    let mut validation = Totals::default();
    for &id in EvaluatorId::FIXED {
        let group = &partitions[id.index()];
        for (frame, metric) in [
            (&group.training, &mut training),
            (&group.validation, &mut validation),
        ] {
            let value = total_error(state.evaluator(id), frame, limit)?;
            metric.add(
                frame.height(),
                TrainingLoss {
                    before: value,
                    after: value,
                },
            );
        }
    }
    Ok((training, validation))
}

fn save_seeds(
    state: &mut EvalState,
    history: &[Option<Artifact>],
    results: &mut [Pretraining],
    output: &Path,
    started: Instant,
) -> Result<()> {
    let checkpoints = state
        .instances()
        .filter_map(|(id, model)| {
            let prior = history[id.index()].clone();
            (prior.is_some() || results[id.index()].step.is_some()).then_some((id, model, prior))
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(id, model, prior)| {
            // Pooled seeds need the union of their siblings' features. Specialize
            // only when saving the individual fine-tuned checkpoints.
            let checkpoint = model.prepare(&id.weight_path(output), None)?;
            Ok((checkpoint, prior, id))
        })
        .collect::<Result<Vec<_>>>()?;
    let elapsed = started.elapsed();
    let positions = results.iter().map(|r| r.positions).sum::<u64>();
    ensure!(
        positions > 0,
        "no training positions for selected evaluators"
    );
    let mut budget = Budget {
        wall_ns: elapsed.as_nanos() as u64,
        work_ns: positions.into(),
    };
    let mut total = Duration::ZERO;
    for (checkpoint, prior, id) in checkpoints {
        let result = &mut results[id.index()];
        let n = result.positions;
        let fitted = result
            .step
            .as_ref()
            .and_then(|step| step.data.group_positions)
            .unwrap_or(n);
        let artifact = match result.step.take() {
            Some(step) => Artifact::fit(prior, id, step, n, budget.allocate(n.into())),
            None => prior.context("missing pass-through weights")?.repack(id),
        };
        let metadata = checkpoint.publish(artifact)?;
        total += Duration::from_nanos(metadata.elapsed_ns);
        println!(
            "{}: {fitted} fitted positions, {} tracked total",
            id.name(),
            metadata.positions
        );
    }
    report_time(elapsed, positions, total);
    Ok(())
}

fn report_fit(
    id: EvaluatorId,
    n: usize,
    loss: TrainingLoss,
    meta: chess_eval::TrainingMetadata,
    distilled: bool,
) {
    println!(
        "{} ({n} positions, {} tracked total): {:.7} -> {:.7} nats  {}",
        id.name(),
        meta.positions,
        loss.before / n as f64,
        loss.after / n as f64,
        if distilled {
            "distilled"
        } else if !meta.warm {
            "initialized"
        } else if loss.after < loss.before {
            "saved"
        } else {
            "saved unchanged"
        }
    );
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

fn pretrain(
    state: &mut EvalState,
    selected: Option<impl Fn(EvaluatorId) -> bool>,
    config: &Config,
    settings: &TrainingConfig,
    args: &Args,
) -> Result<Vec<Pretraining>> {
    let start = args.start.unwrap_or_default();
    let stream = config
        .dataset
        .training_stream(start, args.train_positions)?;
    let path = &config.dataset.parquet;
    let count = stream.count;
    let stride = args.stride.map_or(1, std::num::NonZeroUsize::get);
    let window = chess_dataset::parquet::TrainingStream::WINDOW;
    eprintln!(
        "Parquet training positions {start}..{} with stride {stride} before evaluator selection",
        start + count
    );
    let mut results = state.pretrain(
        selected,
        |batch| stream.windows(batch, stride),
        config.wdl.limit_cp,
        settings,
        args.cold,
        &path.to_string_lossy(),
    )?;
    for step in results.iter_mut().filter_map(|r| r.step.as_mut()) {
        step.data.selection.extend(toml::toml! {
            start = (start)
            stride = (stride)
            train_positions = (count)
            window_positions = (window)
            split = "train"
        });
    }
    Ok(results)
}

fn main() -> Result<()> {
    let mut args = Args::parse();
    let output = &args.weights;
    let started = Instant::now();
    let evaluators = std::mem::take(&mut args.evaluators);
    let train_all = evaluators.is_empty();
    let task = if args.pretrain {
        Task::Pretrain
    } else {
        Task::Train
    };
    let Some(targets) = Targets::select(task, evaluators, args.list)? else {
        return Ok(());
    };
    let (mut state, mut history) = initialize(&targets, &args)?;
    if args.repack {
        return repack(&mut state, &history, output);
    }
    let config = Config::sample(args.train_positions, args.test_positions)?;
    let limit = config.wdl.limit_cp;
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    if args.pretrain {
        let selected = (!train_all).then_some(|id| targets.matches(id));
        let mut results = pretrain(&mut state, selected, &config, &settings, &args)?;
        return save_seeds(&mut state, &history, &mut results, output, started);
    }
    let partitions = config.partitions(&targets)?;
    let (mut training, mut validation) = score_fixed(&state, &partitions, limit)?;
    let results = state
        .instances()
        .filter_map(|(id, model)| {
            let data = &partitions[id.index()];
            (data.training.height() + data.validation.height() > 0).then_some((model, data))
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(model, data)| {
            let timer = Instant::now();
            let step = if data.training.height() > 0 {
                let mut step = TrainingStep::cpu(
                    model,
                    &data.training,
                    &config.dataset.parquet.to_string_lossy(),
                    &settings,
                    limit,
                    args.distill,
                )?;
                step.data.selection = toml::toml! {
                    train_positions = (config.dataset.train_positions)
                    split = "train"
                };
                Some(step)
            } else {
                None
            };
            let (loss, valid) = fit(data, model, limit, &settings, args.distill)?;
            let checkpoint = step
                .map(|step| {
                    let path = data.evaluator.weight_path(output);
                    model
                        .prepare(&path, Some(data.evaluator))
                        .with_context(|| format!("preparing {}", path.display()))
                        .map(|c| (c, step))
                })
                .transpose()?;
            Ok((data, loss, valid, checkpoint, timer.elapsed().as_nanos()))
        })
        .collect::<Result<Vec<_>>>()?;
    let elapsed = started.elapsed();
    let mut budget = Budget {
        wall_ns: elapsed.as_nanos() as u64,
        work_ns: results
            .iter()
            .filter_map(|(_, _, _, checkpoint, ns)| checkpoint.as_ref().map(|_| *ns))
            .sum(),
    };
    let mut positions = 0;
    let mut total = Duration::ZERO;
    for (group, loss, valid, checkpoint, work) in results {
        let id = group.evaluator;
        validation.add(group.validation.height(), valid);
        let n = group.training.height();
        let Some((checkpoint, step)) = checkpoint else {
            continue;
        };
        let previous = history[id.index()].take();
        positions += n as u64;
        let artifact = Artifact::fit(previous, id, step, n as u64, budget.allocate(work));
        let metadata = checkpoint
            .publish(artifact)
            .with_context(|| format!("saving {}", id.name()))?;
        total += Duration::from_nanos(metadata.elapsed_ns);
        training.add(n, loss);
        report_fit(id, n, loss, metadata, args.distill);
    }
    println!("WDL cross-entropy (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    report_time(elapsed, positions, total);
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
fn pretraining_does_not_target_engine_weights_by_default() {
    assert!(Args::try_parse_from(["train", "--pretrain"]).is_err());
    let args = Args::try_parse_from(["train", "--pretrain", "--cold"]).unwrap();
    assert_eq!(args.weights, Path::new("build/pretrained"));
    assert!(Args::try_parse_from(["train", "--pretrain", "--cold", "--from", "seed"]).is_err());
    let args = Args::try_parse_from(["train", "--pretrain", "--from", "seed"]).unwrap();
    assert_eq!(args.weights, Path::new("build/pretrained"));
    let args = Args::try_parse_from(["train"]).unwrap();
    assert_eq!(args.weights, Path::new("weights"));
}

#[test]
fn stride_requires_pretraining_and_a_positive_step() {
    assert!(Args::try_parse_from(["train", "--stride", "2"]).is_err());
    let parse = |step| Args::try_parse_from(["train", "--pretrain", "--cold", "--stride", step]);
    assert!(parse("0").is_err());
    assert_eq!(parse("16").unwrap().stride.unwrap().get(), 16);
}

#[test]
fn distillation_requires_a_source_and_selected_models() {
    for args in [
        "--repack",
        "--repack --from seed --pretrain",
        "--repack --from seed --distill openings",
        "--distill openings",
        "--distill --from seed",
        "--distill --from seed --pretrain openings",
        "--distill --from seed --cold openings",
        "--cold --from seed",
        "--cold --init-from source openings",
    ] {
        assert!(
            Args::try_parse_from(std::iter::once("train").chain(args.split_whitespace())).is_err()
        );
    }
    let args = Args::try_parse_from(["train", "--distill", "--from", "seed", "openings"]).unwrap();
    assert!(args.distill);
}
