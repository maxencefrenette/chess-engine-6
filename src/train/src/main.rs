use anyhow::{Context, Result};
use chess_dataset::{Config, Mae, Split, Targets, Task};
use chess_eval::{EvalState, EvaluatorId, Sample, total_error};
use std::collections::HashMap;

#[derive(Default)]
struct Samples {
    training: Vec<Sample>,
    validation: Vec<Sample>,
}

fn main() -> Result<()> {
    let Some(targets) = Targets::from_args(Task::Train, std::env::args().skip(1))? else {
        return Ok(());
    };
    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let mut state = EvalState::for_training();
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
    for (id, evaluator) in state.instances() {
        let Some(samples) = buckets.remove(&id) else {
            continue;
        };
        let name = id.name();
        let path = id.weight_path();
        let initialize = !path.try_exists()?;
        if !initialize {
            evaluator.load(&path)?;
        }
        let held_out = total_error(evaluator, &samples.validation, limit);
        let mut final_validation = held_out;
        let n = samples.training.len();
        if n == 0 {
            validation.add(samples.validation.len(), held_out, Some(held_out));
            continue;
        }
        let loss = evaluator.train(&samples.training, limit)?;
        training.add(n, loss.before, Some(loss.after));
        if initialize || loss.after < loss.before {
            evaluator
                .save(&path)
                .with_context(|| format!("saving {}", path.display()))?;
            final_validation = total_error(evaluator, &samples.validation, limit);
        }
        validation.add(samples.validation.len(), held_out, Some(final_validation));
        println!(
            "{name} ({n} positions): {:.3} -> {:.3} cp  {}",
            loss.before as f64 / n as f64,
            loss.after as f64 / n as f64,
            if initialize {
                "initialized"
            } else if loss.after < loss.before {
                "saved"
            } else {
                "unchanged"
            }
        );
    }
    println!("MAE (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    Ok(())
}
