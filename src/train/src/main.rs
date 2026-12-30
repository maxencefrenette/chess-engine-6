use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task, parquet::Partition};
use chess_eval::{EvalState, Evaluator, EvaluatorId, TrainingConfig, TrainingLoss, total_error};
use clap::Parser;
use rayon::prelude::*;
use std::path::Path;

#[derive(Default)]
struct Totals {
    count: usize,
    before: u64,
    after: u64,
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
                "{label} ({} positions): {:.3} -> {:.3} cp",
                self.count,
                self.before as f64 / n,
                self.after as f64 / n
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
            before: 0,
            after: 0,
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
    /// Output directory for new files.
    #[arg(long, default_value = "weights", value_name = "DIR")]
    weights: std::path::PathBuf,
    /// Require starting weights from this directory. Defaults to weights/ when available.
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
) -> Result<(EvalState, Vec<EvaluatorId>)> {
    // Check the entire selection before scanning Parquet. The final save also
    // refuses existing files in case two runs race for the same destination.
    let mut state = EvalState::empty();
    let seed = init_from.map(Targets::source).transpose()?;
    let dir = source.unwrap_or(Path::new("weights"));
    let mut inputs = Vec::new();
    let mut cold = Vec::new();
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
        } else {
            cold.push(id);
        }
    }
    inputs.into_par_iter().try_for_each(|(id, model, input)| {
        model
            .load(&input)
            .with_context(|| format!("initializing {}", id.name()))
    })?;
    Ok((state, cold))
}

fn main() -> Result<()> {
    let Args {
        weights: output,
        from: source,
        init_from,
        train_positions,
        test_positions,
        list,
        evaluators,
    } = Args::parse();
    let Some(targets) = Targets::select(Task::Train, evaluators, list)? else {
        return Ok(());
    };
    let (mut state, cold) = initialize(&targets, &output, source.as_deref(), init_from.as_deref())?;
    let config = Config::sample(train_positions, test_positions)?;
    let limit = config.mae.limit_cp;
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    let partitions = config.partitions(&targets)?;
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
    // Only publish checkpoints after all fits succeed.
    let mut jobs: Vec<_> = state
        .instances()
        .filter_map(|(id, model)| {
            let group = &partitions[id.index()];
            (group.training.height() + group.validation.height() > 0).then_some((model, group))
        })
        .collect();
    let results: Vec<_> = jobs
        .par_iter_mut()
        .map(|(model, data)| fit(data, *model, limit, &settings))
        .collect::<Result<_>>()?;
    jobs.par_iter_mut()
        .try_for_each(|(model, group)| -> Result<()> {
            if group.training.height() > 0 {
                let path = group.evaluator.weight_path(&output);
                model
                    .save(&path)
                    .with_context(|| format!("saving {}", path.display()))?;
            }
            Ok(())
        })?;
    for ((_, group), (loss, valid)) in jobs.into_iter().zip(results) {
        let id = group.evaluator;
        validation.add(group.validation.height(), valid);
        let n = group.training.height();
        if n == 0 {
            continue;
        }
        let name = id.name();
        let initialize = cold.contains(&id);
        training.add(n, loss);
        println!(
            "{name} ({n} positions): {:.3} -> {:.3} cp  {}",
            loss.before as f64 / n as f64,
            loss.after as f64 / n as f64,
            if initialize {
                "initialized"
            } else if loss.after < loss.before {
                "saved"
            } else {
                "saved unchanged"
            }
        );
    }
    println!("MAE (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    Ok(())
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
