use anyhow::Result;
use chess_eval::chess_init;

fn main() -> Result<()> {
    let limit = chess_mae::limit_cp()?;
    let state = chess_init();
    let mut total = 0u64;
    let count = chess_mae::for_each_sample(|sample| {
        total += sample.residual(state, limit).unsigned_abs();
    })?;
    println!(
        "MAE (±{limit} cp): {:.2} cp over {count} positions",
        total as f64 / count as f64
    );
    Ok(())
}
