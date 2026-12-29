use anyhow::{Context, Result};
use chess_eval::{BUCKETS, Sample, chess_init, total_error};
use std::path::Path;

fn main() -> Result<()> {
    let limit = chess_mae::limit_cp()?;
    let mut state = chess_init().clone();
    let mut buckets: [Vec<Sample>; BUCKETS.len()] = std::array::from_fn(|_| Vec::new());
    let mut fixed_loss = 0;
    let count = chess_mae::for_each_sample(|sample| match sample.board.hce_bucket() {
        Some(i) => buckets[i].push(sample),
        None => fixed_loss += sample.residual(&state, limit).unsigned_abs(),
    })?;

    let mut initial = fixed_loss;
    let mut final_loss = fixed_loss;
    for ((name, evaluator), samples) in state.instances().zip(buckets) {
        if samples.is_empty() {
            continue;
        }
        let path = Path::new("config/hce").join(format!("{name}.toml"));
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
            "{name} pieces ({n} positions): {:.3} -> {:.3} cp  {}",
            before as f64 / n as f64,
            after as f64 / n as f64,
            if after < before { "saved" } else { "unchanged" }
        );
        initial += before;
        final_loss += after;
    }
    println!(
        "MAE (±{limit} cp): {:.3} -> {:.3} cp over {count} positions",
        initial as f64 / count as f64,
        final_loss as f64 / count as f64
    );
    Ok(())
}
