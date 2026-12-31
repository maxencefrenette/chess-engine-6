use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task, parquet::Partition};
use chess_eval::TrainingMetadata;
use chess_eval::{EvalState, Evaluator, EvaluatorId, TrainingConfig, TrainingLoss, total_error};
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
    let loss = if data.training.height() == 0 {
        TrainingLoss {
            before: 0.,
            after: 0.,
        }
    } else {
        model.train(&data.training, limit, config)?
    };
    let after = if loss.after < loss.before {
        total_error(model, &data.validation, limit)?
    } else {
        before
    };
    Ok((loss, TrainingLoss { before, after }))
}

#[derive(Parser)]
#[command(about = "Fit evaluator weights without overwriting existing files")]
struct Args {
    /// Continue activity training from --from on the GPU using the binpack.
    #[arg(long, requires = "from", conflicts_with_all = ["train_positions", "test_positions"])]
    pretrain: bool,
    /// Read N consecutive binpack chunks (default: 352 windows of 12).
    #[arg(long, requires = "pretrain")]
    chunks: Option<usize>,
    /// Resume at this chunk using the matching sequence offset.
    #[arg(long, requires_all = ["pretrain", "offset"])]
    start: Option<usize>,
    /// Number of sequences before the resumed chunk, including held-out games.
    #[arg(long, requires = "start")]
    offset: Option<usize>,
    /// Output directory for new files. Pretraining defaults to build/pretrained.
    #[arg(
        long,
        default_value = "weights",
        default_value_if("pretrain", "true", "build/pretrained"),
        value_name = "DIR"
    )]
    weights: std::path::PathBuf,
    /// Require weights from this directory. Only fine-tuning auto-loads weights/.
    #[arg(long, value_name = "DIR")]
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
    /// Evaluator, family or phase names. Omit to select all.
    evaluators: Vec<String>,
}

fn initialize(
    targets: &Targets,
    output: &Path,
    source: Option<&Path>,
    init_from: Option<&str>,
    pretrain: bool,
) -> Result<(EvalState, Vec<Option<TrainingMetadata>>)> {
    // Check the entire selection before scanning Parquet. The final save also
    // refuses existing files in case two runs race for the same destination.
    let mut state = if pretrain {
        EvalState::for_pretraining()
    } else {
        EvalState::empty()
    };
    let seed = init_from.map(Targets::source).transpose()?;
    let dir = source.unwrap_or(Path::new("weights"));
    let mut inputs = Vec::new();
    let mut history = vec![None; EvaluatorId::all().count()];
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let path = id.weight_path(output);
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "refusing to overwrite {}. Use --weights <new-directory>",
            path.display()
        );
        let input = seed.unwrap_or(id).weight_path(dir);
        if seed.is_some() || source.is_some() || input.try_exists()? || input.is_symlink() {
            inputs.push((id, model, input));
        }
    }
    let loaded = inputs
        .into_par_iter()
        .map(|(id, model, input)| {
            model
                .load(&input)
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
    history: &[Option<TrainingMetadata>],
    counts: &[u64],
    output: &Path,
    started: Instant,
) -> Result<()> {
    let checkpoints = state
        .instances()
        .filter_map(|(id, model)| history[id.index()].map(|prior| (id, model, prior)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(id, model, prior)| {
            let checkpoint = model.prepare(&id.weight_path(output))?;
            Ok((checkpoint, prior, counts[id.index()]))
        })
        .collect::<Result<Vec<_>>>()?;
    let elapsed = started.elapsed();
    let positions = counts.iter().sum::<u64>();
    ensure!(
        positions > 0,
        "no full training batches for selected evaluators"
    );
    let mut budget = Budget {
        wall_ns: elapsed.as_nanos() as u64,
        work_ns: positions.into(),
    };
    let mut total = Duration::ZERO;
    for (checkpoint, prior, n) in checkpoints {
        // Specialists outside the GPU recipe pass through unchanged.
        let metadata = if n == 0 {
            prior
        } else {
            TrainingMetadata::after_step(Some(prior), n, budget.allocate(n.into()))?
        };
        total += Duration::from_nanos(metadata.elapsed_ns);
        checkpoint.publish(metadata)?;
    }
    report_time(elapsed, positions, total);
    Ok(())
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

fn main() -> Result<()> {
    let args = Args::parse();
    let output = args.weights;
    let started = Instant::now();
    let train_all = args.evaluators.is_empty();
    let Some(targets) = Targets::select(Task::Train, args.evaluators, args.list)? else {
        return Ok(());
    };
    let (mut state, history) = initialize(
        &targets,
        &output,
        args.from.as_deref(),
        args.init_from.as_deref(),
        args.pretrain,
    )?;
    let config = Config::sample(args.train_positions, args.test_positions)?;
    let limit = config.wdl.limit_cp;
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    if args.pretrain {
        let open_stream = || {
            chess_dataset::binpack::training_windows(
                &config.dataset.binpack,
                args.start.unwrap_or_default(),
                args.offset.unwrap_or_default(),
                args.chunks.unwrap_or(352 * 12),
            )
        };
        let selected = (!train_all).then_some(|id| targets.matches(id));
        let counts = state.pretrain(selected, open_stream, limit, &settings)?;
        return save_seeds(&mut state, &history, &counts, &output, started);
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
            let (loss, valid) = fit(data, model, limit, &settings)?;
            let checkpoint = if data.training.height() > 0 {
                let path = data.evaluator.weight_path(&output);
                Some(
                    model
                        .prepare(&path)
                        .with_context(|| format!("preparing {}", path.display()))?,
                )
            } else {
                None
            };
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
        let Some(checkpoint) = checkpoint else {
            continue;
        };
        let name = id.name();
        let previous = history[id.index()];
        positions += n as u64;
        let metadata = TrainingMetadata::after_step(previous, n as u64, budget.allocate(work))?;
        total += Duration::from_nanos(metadata.elapsed_ns);
        checkpoint
            .publish(metadata)
            .with_context(|| format!("saving {name}"))?;
        training.add(n, loss);
        println!(
            "{name} ({n} positions): {:.7} -> {:.7} nats  {}",
            loss.before / n as f64,
            loss.after / n as f64,
            if previous.is_none() {
                "initialized"
            } else if loss.after < loss.before {
                "saved"
            } else {
                "saved unchanged"
            }
        );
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
    let args = Args::try_parse_from(["train", "--pretrain", "--from", "seed"]).unwrap();
    assert_eq!(args.weights, Path::new("build/pretrained"));
    let args = Args::try_parse_from(["train"]).unwrap();
    assert_eq!(args.weights, Path::new("weights"));
}
