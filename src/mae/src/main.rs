use anyhow::Result;
use chess_eval::chess_init;
use chess_mae::{Mae, Split};

fn main() -> Result<()> {
    let limit = chess_mae::limit_cp()?;
    let state = chess_init();
    let mut training = Mae::default();
    let mut validation = Mae::default();
    chess_mae::for_each_sample(|split, sample| {
        let metric = match split {
            Split::Training => &mut training,
            Split::Validation => &mut validation,
        };
        metric.add(1, sample.residual(state, limit).unsigned_abs());
    })?;
    println!("MAE (±{limit} cp)");
    training.report("Training", None);
    validation.report("Validation", None);
    Ok(())
}
