use crate::{
    Experiment,
    experiment::{Measurement, TestSample},
};
use anyhow::{Result, ensure};
use chess_dataset::{Config, Targets};
use chess_eval::{Evaluator, Sample, chess_init, experiment, samples};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Metrics {
    sums: [f64; 7],
    pairs: usize,
    previous: Option<(u32, i32, i32)>,
}

// Stockfish 19's material-dependent WDL model (uci.cpp), without rounding
// probabilities to per mille. Both distributions come from scores, not results.
fn wdl(cp: i32, a: f64, b: f64) -> [f64; 3] {
    let win = |v: f64| 1. / (1. + ((a - v) / b).exp());
    let score = f64::from(cp) * a / 100.;
    let (w, l) = (win(score), win(-score));
    [w, (1. - w - l).max(0.), l]
}

impl Metrics {
    fn add(&mut self, s: &Sample, score: i32, limit: i32, b: f64) {
        let target = s.search_cp.clamp(-limit, limit);
        let residual = s.residual_from_score(score, limit) as i32;
        let prediction = target - residual;
        let error = f64::from(residual).abs();
        let sigmoid = |v: i32| 1. / (1. + (-f64::from(v) / 100.).exp());
        self.sums[0] += error;
        self.sums[1] += error * error;
        self.sums[2] += if error < 50. {
            error * error / 100.
        } else {
            error - 25.
        };
        self.sums[3] += (sigmoid(prediction) - sigmoid(target)).abs();
        self.sums[4] -= wdl(target, s.units_per_pawn, b)
            .into_iter()
            .zip(wdl(prediction, s.units_per_pawn, b))
            .map(|(p, q)| p * q.max(1e-15).ln())
            .sum::<f64>();
        self.sums[5] += f64::from(prediction.signum() != target.signum());
        // Disjoint consecutive positions within one piece count. This measures
        // relative ordering, not move ordering among children of the same node.
        let count = (s.board.white | s.board.black).count_ones();
        if let Some((last, t, p)) = self.previous.take()
            && count == last
        {
            if t != target {
                self.pairs += 1;
                self.sums[6] += if p == prediction {
                    0.5
                } else {
                    f64::from((t < target) != (p < prediction))
                };
            }
        } else {
            self.previous = Some((count, target, prediction));
        }
    }

    fn finish(mut self, n: usize) -> [f64; 7] {
        for x in &mut self.sums[..6] {
            *x /= n as f64;
        }
        self.sums[1] = self.sums[1].sqrt();
        self.sums[6] /= self.pairs as f64;
        self.sums
    }
}

// One inference per test position, no matter how many perturbations are requested.
pub fn inputs(trials: &[Option<Experiment>]) -> Result<BTreeMap<Experiment, Measurement>> {
    let mut inputs = BTreeMap::new();
    let mut metrics = BTreeMap::new();
    for &trial in trials.iter().flatten() {
        match trial {
            Experiment::Latency(delay) => {
                let ns = elapsed_ns(delay);
                println!("Measured extra latency {ns:.1} ns/eval");
                inputs.insert(
                    trial,
                    Measurement {
                        extra_ns: Some(ns),
                        ..Measurement::default()
                    },
                );
            }
            Experiment::Control => {
                inputs.insert(trial, Measurement::default());
            }
            Experiment::Noise(..) => {
                metrics
                    .entry(Experiment::Control)
                    .or_insert_with(Metrics::default);
                metrics.insert(trial, Metrics::default());
            }
        }
    }
    if !metrics.is_empty() {
        evaluate(metrics, &mut inputs)?;
    }
    Ok(inputs)
}

pub fn report() -> Result<()> {
    let mut results = BTreeMap::new();
    evaluate(
        BTreeMap::from([(Experiment::Control, Metrics::default())]),
        &mut results,
    )?;
    let control = &results[&Experiment::Control];
    let sample = control.sample.as_ref().unwrap();
    println!(
        "Test sample {} ({} ranking pairs)",
        sample.test_blake3, sample.ranking_pairs
    );
    let metrics = control.metrics.unwrap();
    for (i, value) in metrics.into_iter().enumerate() {
        let (name, unit) = crate::study::METRICS[i];
        println!("{name}: {:.6} {unit}", value * crate::study::scale(i));
    }
    println!(
        "Fixed blend (RMSE + 75 × WDL cross-entropy): {:.6}",
        crate::study::fixed_score(&metrics)
    );
    crate::study::report_estimate(sample, metrics)
}

fn evaluate(
    mut metrics: BTreeMap<Experiment, Metrics>,
    inputs: &mut BTreeMap<Experiment, Measurement>,
) -> Result<()> {
    let mut config = Config::load()?;
    config.dataset.validation_only = true;
    let limit = config.mae.limit_cp;
    let engine = chess_init();
    let mut hash = blake3::Hasher::new();
    let mut n = 0;
    config.for_each_batch(&Targets::default(), |frame| {
        for s in samples(&frame)? {
            let x = &s.board;
            let score = engine.eval(x, s.white_to_move);
            for v in [
                x.white, x.black, x.pawns, x.knights, x.bishops, x.rooks, x.queens, x.kings,
            ] {
                hash.update(&v.to_le_bytes());
            }
            hash.update(&[s.white_to_move as u8]);
            hash.update(&s.search_cp.to_le_bytes());
            let (_, b) = chess_dataset::win_rate_params(x);
            for (&trial, acc) in &mut metrics {
                let noisy = experiment::noisy_score(
                    x,
                    s.white_to_move,
                    score,
                    trial.kind(),
                    trial.values().0 as i32,
                );
                acc.add(&s, noisy, limit, b);
            }
            n += 1;
        }
        Ok(())
    })?;
    ensure!(n == config.dataset.test_positions, "incomplete test sample");
    let digest = hash.finalize();
    let base = metrics[&Experiment::Control].sums[0] / n as f64;
    for (trial, acc) in metrics {
        let pairs = acc.pairs;
        ensure!(pairs > 0, "no comparable test pairs");
        let values = acc.finish(n);
        println!("{trial:?} on {n} test positions: MAE {:.4} cp", values[0]);
        inputs.insert(
            trial,
            Measurement {
                control_mae_cp: Some(base),
                mae_cp: Some(values[0]),
                metrics: Some(values),
                sample: Some(TestSample {
                    test_positions: n,
                    test_blake3: digest.to_string(),
                    limit_cp: limit,
                    ranking_pairs: pairs,
                }),
                extra_ns: None,
            },
        );
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use chess_eval::EvalBoard;

    fn sample(cp: i32) -> Sample {
        Sample {
            board: EvalBoard {
                white: 1,
                black: 1 << 63,
                kings: 1 | (1 << 63),
                pawns: 0,
                knights: 0,
                bishops: 0,
                rooks: 0,
                queens: 0,
            },
            white_to_move: true,
            search_cp: cp,
            units_per_pawn: 300.,
        }
    }

    #[test]
    fn metrics_use_clipped_search_and_prediction() {
        let mut m = Metrics::default();
        m.add(&sample(400), 1200, 300, 70.);
        m.add(&sample(-50), 150, 300, 70.);
        let [mae, rmse, huber, sigmoid, entropy, sign, order] = m.finish(2);
        assert_eq!(mae, 50.);
        assert_eq!(rmse, 5000_f64.sqrt());
        assert_eq!(huber, 37.5);
        assert!((sigmoid - 0.1224593312).abs() < 1e-9);
        assert!(entropy.is_finite() && entropy > 0.);
        assert_eq!(sign, 0.5);
        assert_eq!(order, 0.);
    }

    #[test]
    fn order_ignores_equal_targets_and_half_counts_prediction_ties() {
        let mut m = Metrics::default();
        for (target, prediction) in [(1, 1), (1, 0), (0, 1), (1, 1), (0, 1), (1, -1)] {
            m.add(&sample(target), prediction * 3, 300, 70.);
        }
        assert_eq!(m.pairs, 2);
        assert_eq!(m.finish(6)[6], 0.75);
    }
}
