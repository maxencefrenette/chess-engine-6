use anyhow::{Context, Result};
use chess_dataset::{Config, Mae, Split, Targets};
use chess_eval::{BUCKETS, Sample, chess_init, total_error};
use std::path::Path;

fn main() -> Result<()> {
    let Some(targets) = Targets::from_args("train")? else {
        return Ok(());
    };
    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let mut state = chess_init().clone();
    let mut buckets: [Vec<Sample>; BUCKETS.len()] = std::array::from_fn(|_| Vec::new());
    let mut validation = Vec::new();
    let mut training = Mae::default();
    let mut final_loss = 0;
    config.for_each_sample(&targets, |split, sample| match split {
        Split::Validation => validation.push(sample),
        Split::Training => match sample.board.training_bucket() {
            Some(i) => buckets[i].push(sample),
            None => {
                let error = sample.residual(&state, limit).unsigned_abs();
                training.add(1, error);
                final_loss += error;
            }
        },
    })?;

    let mut held_out = Mae::default();
    held_out.add(validation.len(), total_error(&state, &validation, limit));
    for ((name, evaluator), samples) in state.instances().zip(buckets) {
        if samples.is_empty() {
            continue;
        }
        let path = Path::new("config").join(format!("{name}.toml"));
        evaluator
            .load(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let before = total_error(evaluator, &samples, limit);
        evaluator.train(&samples, limit)?;
        let after = total_error(evaluator, &samples, limit);
        if after < before {
            evaluator
                .save(&path)
                .with_context(|| format!("saving {}", path.display()))?;
        }
        let n = samples.len();
        println!(
            "{name} ({n} positions): {:.3} -> {:.3} cp  {}",
            before as f64 / n as f64,
            after as f64 / n as f64,
            if after < before { "saved" } else { "unchanged" }
        );
        training.add(n, before);
        final_loss += after;
    }
    println!("MAE (±{limit} cp)");
    training.report("Training", Some(final_loss));
    held_out.report("Validation", Some(total_error(&state, &validation, limit)));
    Ok(())
}
