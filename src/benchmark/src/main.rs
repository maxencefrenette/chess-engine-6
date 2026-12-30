use anyhow::{Result, ensure};
use chess_calibration::Calibration;
use chess_dataset::{Config, Mae, Split, Targets, Task, directory_arg};
use chess_eval::{EvalBoard, EvalState, EvaluatorId, chess_evaluate};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs, hint::black_box, path::PathBuf, time::Instant};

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

#[derive(Default)]
struct Group {
    error: u64,
    positions: Vec<(EvalBoard, bool)>,
}

fn metrics(error: u64, count: usize, total: usize) -> (f64, f64, f64) {
    let share = count as f64 / total as f64;
    let mae = error as f64 / count as f64;
    (100. * share, mae, error as f64 / total as f64)
}

fn report_breakdown(state: &EvalState, groups: HashMap<EvaluatorId, Group>, total: usize) {
    let mut rows: Vec<_> = groups.into_iter().collect();
    rows.sort_unstable_by_key(|(id, group)| (std::cmp::Reverse(group.error), id.name()));
    let width = rows
        .iter()
        .map(|(id, _)| id.name().len())
        .max()
        .unwrap_or(0)
        .max(9);
    println!(
        "\nValidation by evaluator (contribution to selected MAE, latency measured separately)"
    );
    println!(
        "{:<width$} {:>9} {:>8} {:>10} {:>9} {:>15}",
        "Evaluator", "Positions", "Share", "MAE (cp)", "ns/eval", "Contribution cp"
    );
    for (id, group) in rows {
        let count = group.positions.len();
        let (share, mae, contribution) = metrics(group.error, count, total);
        let ns = latency(state, &group.positions);
        println!(
            "{:<width$} {count:>9} {share:>7.3}% {mae:>10.3} {ns:>9.1} {contribution:>15.5}",
            id.name()
        );
    }
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    let weights = directory_arg(&mut args, "--weights")?.unwrap_or_else(|| "weights".into());
    let breakdown = args.iter().any(|a| a == "--breakdown");
    args.retain(|a| a != "--breakdown");
    let full = args.is_empty();
    let save = args.first().is_some_and(|a| a == "--save-baseline");
    let targets = if save {
        ensure!(args.len() == 1, "--save-baseline takes no evaluator names");
        Targets::default()
    } else {
        let Some(targets) = Targets::from_args(Task::Benchmark, args.into_iter())? else {
            return Ok(());
        };
        targets
    };

    let config = Config::load()?;
    let limit = config.mae.limit_cp;
    let mut state = EvalState::for_training();
    for (id, model) in state.instances() {
        if targets.matches(id) {
            model.load(&id.weight_path(&weights))?;
        }
    }
    let mut training = Mae::default();
    let mut validation = Mae::default();
    let mut positions = Vec::new();
    let mut groups = HashMap::<EvaluatorId, Group>::new();
    config.for_each_sample(&targets, |id, split, sample| {
        let error = sample.residual(state.evaluator(id), limit).unsigned_abs();
        match split {
            Split::Training => training.add(1, error, None),
            Split::Validation => {
                validation.add(1, error, None);
                let position = (sample.board, sample.white_to_move);
                positions.push(position);
                if breakdown {
                    let group = groups.entry(id).or_default();
                    group.error += error;
                    group.positions.push(position);
                }
            }
        }
    })?;
    println!("MAE (±{limit} cp)");
    training.report("Training");
    validation.report("Validation");
    let Some(mae_cp) = validation.mean_cp() else {
        ensure!(!save && !full, "no validation positions to compare");
        println!("Evaluation latency: n/a");
        return Ok(());
    };
    let current = Baseline {
        parquet: config.dataset.parquet,
        sequences: config.dataset.sequences,
        limit_cp: limit,
        validation_positions: positions.len(),
        mae_cp,
        eval_ns: latency(&state, &positions),
    };
    println!(
        "Evaluation latency: {:.1} ns/eval (validation, median of 5 passes)",
        current.eval_ns
    );
    if breakdown {
        report_breakdown(&state, groups, positions.len());
    }
    if save {
        fs::create_dir_all("results/benchmark")?;
        fs::write(BASELINE, toml::to_string(&current)?)?;
        println!("Saved {BASELINE}");
    } else if full && fs::exists(BASELINE)? {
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
    fn contributions_sum_to_selected_mae() {
        let a = metrics(40, 1, 4);
        let b = metrics(60, 3, 4);
        assert_eq!(a, (25., 40., 10.));
        assert_eq!(b, (75., 20., 15.));
        assert_eq!(a.2 + b.2, 100. / 4.);
    }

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
