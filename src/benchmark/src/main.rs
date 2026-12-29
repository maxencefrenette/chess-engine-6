use anyhow::{Result, ensure};
use chess_calibration::Calibration;
use chess_dataset::{Config, Mae, Split, Targets, Task};
use chess_eval::{EvalBoard, EvalState, chess_evaluate, chess_init};
use serde::{Deserialize, Serialize};
use std::{fs, hint::black_box, path::PathBuf, time::Instant};

const BASELINE: &str = "results/benchmark/baseline.toml";

#[derive(Serialize, Deserialize)]
struct Baseline {
    parquet: PathBuf,
    sequences: usize,
    limit_cp: i32,
    validation_positions: usize,
    mae_cp: f64,
    eval_ns: f64,
}

impl Baseline {
    fn changes(&self, old: &Self) -> Result<(f64, f64)> {
        ensure!(
            self.parquet == old.parquet
                && self.sequences == old.sequences
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions,
            "baseline uses a different validation sample or MAE limit"
        );
        Ok((self.mae_cp - old.mae_cp, self.eval_ns - old.eval_ns))
    }
}

// Time the production entry point, including routing, outside the Parquet scan.
// Repeat small selections so clock reads don't dominate the measurement.
fn latency(state: &EvalState, positions: &[(EvalBoard, bool)]) -> f64 {
    let repeats = 10_000usize.div_ceil(positions.len());
    let mut times = [0.; 5];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..repeats {
            for (board, white) in positions {
                black_box(chess_evaluate(state, black_box(board), *white));
            }
        }
        *time = start.elapsed().as_nanos() as f64 / (repeats * positions.len()) as f64;
    }
    times.sort_by(f64::total_cmp);
    times[2]
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    let save = first.as_deref() == Some("--save-baseline");
    let targets = if save {
        ensure!(args.next().is_none(), "--save-baseline takes no arguments");
        Targets::default()
    } else {
        let Some(targets) = Targets::from_args(Task::Benchmark)? else {
            return Ok(());
        };
        targets
    };

    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let state = chess_init();
    let mut training = Mae::default();
    let mut validation = Mae::default();
    let mut positions = Vec::new();
    config.for_each_sample(&targets, |id, split, sample| {
        let error = sample.residual(state.evaluator(id), limit).unsigned_abs();
        match split {
            Split::Training => training.add(1, error, None),
            Split::Validation => {
                validation.add(1, error, None);
                positions.push((sample.board, sample.white_to_move));
            }
        }
    })?;
    println!("MAE (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    let Some(mae_cp) = validation.mean_cp() else {
        ensure!(
            !save && first.is_some(),
            "no validation positions to compare"
        );
        println!("Evaluation latency: n/a");
        return Ok(());
    };
    let current = Baseline {
        parquet: config.dataset.parquet,
        sequences: config.dataset.sequences,
        limit_cp: limit,
        validation_positions: positions.len(),
        mae_cp,
        eval_ns: latency(state, &positions),
    };
    println!(
        "Evaluation latency: {:.1} ns/eval (validation, median of 5 passes)",
        current.eval_ns
    );
    if save {
        fs::create_dir_all("results/benchmark")?;
        fs::write(BASELINE, toml::to_string(&current)?)?;
        println!("Saved {BASELINE}");
    } else if first.is_none() && fs::exists(BASELINE)? {
        let old = toml::from_str(&fs::read_to_string(BASELINE)?)?;
        let (cp, ns) = current.changes(&old)?;
        println!("Change vs baseline: {cp:+.3} cp, {ns:+.1} ns/eval");
        Calibration::load()?.report(cp, ns)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_matching_samples_new_minus_old() {
        let old = Baseline {
            parquet: "data/positions".into(),
            sequences: 100,
            limit_cp: 300,
            validation_positions: 42,
            mae_cp: 54.,
            eval_ns: 800.,
        };
        let mut new: Baseline = toml::from_str(&toml::to_string(&old).unwrap()).unwrap();
        new.mae_cp -= 1.;
        new.eval_ns += 100.;
        assert_eq!(new.changes(&old).unwrap(), (-1., 100.));
        new.sequences += 1;
        assert!(new.changes(&old).is_err());
        new.sequences = old.sequences;
        new.limit_cp -= 1;
        assert!(new.changes(&old).is_err());
    }
}
