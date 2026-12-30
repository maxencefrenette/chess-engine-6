use crate::Experiment;
use anyhow::{Result, ensure};
use chess_dataset::{Config, Targets};
use chess_eval::{EvaluatorId, chess_init, experiment, samples};
use std::time::{Duration, Instant};

// Measure at match time. Re-fitting saved games must not depend on which
// weights, Parquet sample or CPU happen to be available later.
pub fn inputs(trial: Experiment) -> Result<String> {
    match trial {
        Experiment::Control => Ok(String::new()),
        Experiment::Noise(amplitude) => {
            let (base, noisy) = validation(amplitude)?;
            println!(
                "Validation MAE {base:.4} -> {noisy:.4} cp ({:+.4} cp)",
                noisy - base
            );
            Ok(format!("control_mae_cp = {base:?}\nmae_cp = {noisy:?}\n"))
        }
        Experiment::Latency(delay) => {
            let ns = elapsed_ns(delay);
            println!("Measured extra latency {ns:.1} ns/eval");
            Ok(format!("extra_ns = {ns:?}\n"))
        }
    }
}

fn validation(amplitude: u32) -> Result<(f64, f64)> {
    let mut config = Config::load()?;
    config.dataset.validation_only = true;
    let engine = chess_init();
    let (mut base, mut noisy, mut n) = (0, 0, 0_u64);
    let models: Vec<_> = EvaluatorId::all().map(|id| engine.evaluator(id)).collect();
    config.for_each_batch(&Targets::default(), |frame| {
        let ids = frame.column("evaluator")?.u32()?.no_null_iter();
        for (id, s) in ids.zip(samples(&frame)?) {
            let score = models[id as usize].eval(&s.board, s.white_to_move);
            let offset = experiment::noise(&s.board, s.white_to_move, amplitude as i32);
            let error = |v| s.residual_from_score(v, config.mae.limit_cp).unsigned_abs();
            base += error(score);
            noisy += error(score + offset);
            n += 1;
        }
        Ok(())
    })?;
    ensure!(n > 0, "no validation positions");
    println!(
        "Validation: {n} positions, clipped at ±{} cp",
        config.mae.limit_cp
    );
    Ok((base as f64 / n as f64, noisy as f64 / n as f64))
}

// Include the cost of reading the clock and the last partial spin interval.
fn elapsed_ns(ns: u32) -> f64 {
    let delay = Duration::from_nanos(ns.into());
    let mut times = [0.; 7];
    let iterations = (10_000_000 / ns).clamp(100, 50_000);
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..iterations {
            experiment::wait(delay);
        }
        *t = start.elapsed().as_nanos() as f64 / iterations as f64;
    }
    times.sort_by(f64::total_cmp);
    times[3]
}
