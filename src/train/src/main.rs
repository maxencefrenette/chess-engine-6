use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Mae, Split, Targets, Task};
use chess_eval::{
    EvalState, Evaluator, EvaluatorId, Sample, TrainingConfig, TrainingLoss, total_error,
};
use clap::Parser;
use rayon::prelude::*;
use std::{collections::HashMap, path::Path};

#[derive(Default)]
struct Samples {
    training: Vec<Sample>,
    validation: Vec<Sample>,
}

struct Fit {
    training: TrainingLoss,
    validation: TrainingLoss,
    initialize: bool,
}

impl Samples {
    fn fit(
        &self,
        path: &Path,
        model: &mut dyn Evaluator,
        limit: i32,
        config: &TrainingConfig,
    ) -> Result<Fit> {
        let initialize = !path.try_exists()?;
        if !initialize {
            model.load(path)?;
        }
        let before = total_error(model, &self.validation, limit);
        let training = if self.training.is_empty() {
            TrainingLoss {
                before: 0,
                after: 0,
            }
        } else {
            model.train(&self.training, limit, config)?
        };
        let after = if training.after < training.before {
            total_error(model, &self.validation, limit)
        } else {
            before
        };
        Ok(Fit {
            training,
            validation: TrainingLoss { before, after },
            initialize,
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
        list,
        evaluators,
    } = Args::parse();
    let Some(targets) = Targets::select(Task::Train, evaluators, list)? else {
        return Ok(());
    };
    // Check the entire selection before scanning Parquet. The final save also
    // refuses existing files in case two runs race for the same destination.
    for id in EvaluatorId::trainable().filter(|&id| targets.matches(id)) {
        let path = id.weight_path(&output);
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "refusing to overwrite {}. Use --weights <new-directory>",
            path.display()
        );
        if let Some(dir) = &source {
            let input = id.weight_path(dir);
            ensure!(input.is_file(), "missing input weights {}", input.display());
        }
    }
    let source = source.as_deref().unwrap_or(Path::new("weights"));
    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let settings = TrainingConfig::load(Path::new("config/train.toml"))?;
    let mut state = EvalState::empty();
    let mut buckets = HashMap::<EvaluatorId, Samples>::new();
    let mut training = Mae::default();
    let mut validation = Mae::default();
    config.for_each_sample(&targets, |id, split, sample| {
        if EvaluatorId::FIXED.contains(&id) {
            let error = sample.residual(state.evaluator(id), limit).unsigned_abs();
            match split {
                Split::Training => training.add(1, error, Some(error)),
                Split::Validation => validation.add(1, error, Some(error)),
            }
            return;
        }
        let samples = buckets.entry(id).or_default();
        match split {
            Split::Training => samples.training.push(sample),
            Split::Validation => samples.validation.push(sample),
        }
    })?;
    // Fit independent routes concurrently, then save and report in registry order.
    let mut jobs: Vec<_> = state
        .instances()
        .filter_map(|(id, model)| buckets.remove(&id).map(|samples| (id, model, samples)))
        .collect();
    let results: Vec<_> = jobs
        .par_iter_mut()
        .map(|(id, model, samples)| samples.fit(&id.weight_path(source), *model, limit, &settings))
        .collect::<Result<_>>()?;
    for ((id, evaluator, samples), fit) in jobs.into_iter().zip(results) {
        validation.add(
            samples.validation.len(),
            fit.validation.before,
            Some(fit.validation.after),
        );
        let n = samples.training.len();
        if n == 0 {
            continue;
        }
        let name = id.name();
        let initialize = fit.initialize;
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
