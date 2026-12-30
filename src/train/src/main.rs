use anyhow::{Context, Result, ensure};
use chess_dataset::{
    Config, Mae, Targets, Task,
    parquet::{EVALUATORS, positions},
};
use chess_eval::{
    EvalState, Evaluator, EvaluatorId, Sample, Samples, TrainingConfig, TrainingLoss, total_error,
};
use clap::Parser;
use polars::prelude::DataFrame;
use rayon::prelude::*;
use std::path::Path;

#[derive(Default)]
struct Partition {
    training: DataFrame,
    validation: DataFrame,
}

struct Fit {
    training: TrainingLoss,
    validation: TrainingLoss,
}

fn partitions(config: &Config, targets: &Targets) -> Result<Vec<Partition>> {
    let mut groups: Vec<_> = EVALUATORS.iter().map(|_| Partition::default()).collect();
    config.for_each_batch(targets, |batch| {
        for mut frame in batch.partition_by_stable(["evaluator", "validation"], true)? {
            let id = frame.drop_in_place("evaluator")?.u32()?.get(0).unwrap();
            let validation = frame.drop_in_place("validation")?.bool()?.get(0).unwrap();
            let group = &mut groups[id as usize];
            let dest = if validation {
                &mut group.validation
            } else {
                &mut group.training
            };
            dest.vstack_mut_owned(frame)?;
        }
        Ok(())
    })?;
    Ok(groups)
}

struct Rows<I>(I);

impl<I: ExactSizeIterator<Item = Sample> + Clone> Samples for Rows<I> {
    fn rows(&self) -> Box<dyn ExactSizeIterator<Item = Sample> + '_> {
        Box::new(self.0.clone())
    }
}

fn error(frame: &DataFrame, model: &dyn Evaluator, limit: i32) -> Result<u64> {
    if frame.height() == 0 {
        return Ok(0);
    }
    Ok(total_error(
        model,
        &Rows(positions(frame)?.map(|p| p.sample())),
        limit,
    ))
}

impl Partition {
    fn fit(
        &mut self,
        model: &mut dyn Evaluator,
        limit: i32,
        config: &TrainingConfig,
    ) -> Result<Fit> {
        let before = error(self.validation.rechunk_mut(), model, limit)?;
        let training = if self.training.height() == 0 {
            TrainingLoss {
                before: 0,
                after: 0,
            }
        } else {
            let rows = Rows(positions(self.training.rechunk_mut())?.map(|p| p.sample()));
            model.train(&rows, limit, config)?
        };
        let after = if training.after < training.before {
            error(&self.validation, model, limit)?
        } else {
            before
        };
        Ok(Fit {
            training,
            validation: TrainingLoss { before, after },
        })
    }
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
    /// Number of complete sequences to read.
    #[arg(long)]
    sequences: Option<usize>,
    /// Skip this many complete sequences.
    #[arg(long)]
    offset: Option<usize>,
    /// Print available evaluator names and exit.
    #[arg(long, conflicts_with = "evaluators")]
    list: bool,
    /// Evaluator, family or phase names. Omit to select all.
    evaluators: Vec<String>,
}

fn main() -> Result<()> {
    let Args {
        weights: output,
        from: source,
        init_from,
        sequences,
        offset,
        list,
        evaluators,
    } = Args::parse();
    let Some(targets) = Targets::select(Task::Train, evaluators, list)? else {
        return Ok(());
    };
    // Check the entire selection before scanning Parquet. The final save also
    // refuses existing files in case two runs race for the same destination.
    let mut state = EvalState::empty();
    let seed = init_from.as_deref().map(Targets::source).transpose()?;
    let dir = source.as_deref().unwrap_or(Path::new("weights"));
    let mut cold = Vec::new();
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let path = id.weight_path(&output);
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "refusing to overwrite {}. Use --weights <new-directory>",
            path.display()
        );
        let input = seed.unwrap_or(id).weight_path(dir);
        if seed.is_some() || source.is_some() || input.try_exists()? || input.is_symlink() {
            model
                .load(&input)
                .with_context(|| format!("initializing {}", id.name()))?;
        } else {
            cold.push(id);
        }
    }
    let config = Config::window(offset, sequences)?;
    let limit = config.mae.limit_cp;
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    let mut partitions = partitions(&config, &targets)?;
    let mut training = Mae::default();
    let mut validation = Mae::default();
    for (i, &id) in EVALUATORS
        .iter()
        .enumerate()
        .filter(|(_, id)| EvaluatorId::FIXED.contains(id))
    {
        let group = &mut partitions[i];
        for (frame, metric) in [
            (&mut group.training, &mut training),
            (&mut group.validation, &mut validation),
        ] {
            let value = error(frame.rechunk_mut(), state.evaluator(id), limit)?;
            metric.add(frame.height(), value, Some(value));
        }
    }
    // Fit independent routes concurrently, then save and report in registry order.
    let mut jobs: Vec<_> = state
        .instances()
        .zip(partitions)
        .enumerate()
        .filter_map(|(i, ((id, model), group))| {
            assert_eq!(EVALUATORS[i], id);
            (group.training.height() + group.validation.height() > 0).then_some((id, model, group))
        })
        .collect();
    let results: Vec<_> = jobs
        .par_iter_mut()
        .map(|(_, model, samples)| samples.fit(*model, limit, &settings))
        .collect::<Result<_>>()?;
    for ((id, evaluator, group), fit) in jobs.into_iter().zip(results) {
        validation.add(
            group.validation.height(),
            fit.validation.before,
            Some(fit.validation.after),
        );
        let n = group.training.height();
        if n == 0 {
            continue;
        }
        let name = id.name();
        let initialize = cold.contains(&id);
        let loss = fit.training;
        training.add(n, loss.before, Some(loss.after));
        let path = id.weight_path(&output);
        evaluator
            .save(&path)
            .with_context(|| format!("saving {}", path.display()))?;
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
