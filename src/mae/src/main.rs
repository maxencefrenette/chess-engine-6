use anyhow::Result;
use chess_dataset::{Config, Mae, Split, Targets, Task};
use chess_eval::chess_init;

fn main() -> Result<()> {
    let Some(targets) = Targets::from_args(Task::Mae)? else {
        return Ok(());
    };
    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let state = chess_init();
    let mut training = Mae::default();
    let mut validation = Mae::default();
    config.for_each_sample(&targets, |id, split, sample| {
        let metric = match split {
            Split::Training => &mut training,
            Split::Validation => &mut validation,
        };
        metric.add(
            1,
            sample.residual(state.evaluator(id), limit).unsigned_abs(),
            None,
        );
    })?;
    println!("MAE (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    Ok(())
}
