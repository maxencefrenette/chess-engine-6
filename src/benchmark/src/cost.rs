use anyhow::{Result, ensure};
use chess_eval::TrainingMetadata;
use polars::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
pub struct Training {
    elapsed_ns: u64,
    positions: u64,
    warm: usize,
    cold: usize,
    #[serde(skip)]
    missing: usize,
}

impl Training {
    pub fn add(&mut self, meta: Option<TrainingMetadata>) {
        if let Some(m) = meta {
            self.elapsed_ns += m.elapsed_ns;
            self.positions += m.positions;
            self.warm += usize::from(m.warm);
            self.cold += usize::from(!m.warm);
        } else {
            self.missing += 1;
        }
    }

    pub fn complete(self) -> Option<Self> {
        if self.missing > 0 {
            None
        } else {
            (self.warm + self.cold > 0).then_some(self)
        }
    }

    fn start(&self) -> &'static str {
        match (self.warm, self.cold) {
            (_, 0) => "warm",
            (0, _) => "cold",
            _ => "mixed",
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Costs {
    pub weighted_mib: f64,
    pub evaluators: usize,
    pub training: Option<Training>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Penalties {
    elo_per_weighted_mib: f64,
    elo_per_training_minute: f64,
    elo_per_million_positions: f64,
    elo_per_evaluator: f64,
}

pub fn weighted_mib(totals: &DataFrame, sizes: &[usize], n: usize) -> Result<f64> {
    let valid = totals.filter(totals.column("validation")?.bool()?)?;
    let bytes = valid
        .column("evaluator")?
        .u32()?
        .no_null_iter()
        .zip(valid.column("count")?.u64()?.no_null_iter())
        .map(|(id, count)| sizes[id as usize] as f64 * count as f64)
        .sum::<f64>();
    Ok(bytes / n as f64 / 1048576.)
}

impl Costs {
    pub fn report(&self) {
        println!(
            "Weighted size: {:.4} MiB ({} evaluators)",
            self.weighted_mib, self.evaluators
        );
        if let Some(run) = &self.training {
            println!(
                "Training cost: {:.3} s, {} fitted positions ({})",
                run.elapsed_ns as f64 / 1e9,
                run.positions,
                run.start()
            );
        }
    }

    pub fn compare(
        &self,
        old: &Self,
        nats: f64,
        timing: crate::timing::Timing,
        share: f64,
    ) -> Result<()> {
        #[derive(Deserialize)]
        struct Config {
            penalties: Penalties,
        }
        let rates =
            toml::from_str::<Config>(&std::fs::read_to_string("config/eval.toml")?)?.penalties;
        let calibration = chess_calibration::Calibration::load()?;
        let (accuracy, speed) = calibration.contributions(nats, timing.median);
        let noise = timing.mad * calibration.elo_per_eval_ns.abs();
        let mut adjusted = accuracy + speed;
        println!(
            "\n{:<26} {:>12} {:>12}",
            "Change vs baseline", "Delta", "Elo"
        );
        let row = |label: &str, delta: f64, elo: f64| {
            let elo = if elo.abs() < 0.00005 { 0. } else { elo };
            println!("{label:<26} {delta:>+12.6} {elo:>+12.4}");
        };
        row("Validation WDL (nats)", nats, accuracy);
        row("Latency (ns/eval)", timing.median, speed);
        println!("{:<26} {:>+25.4}", "Predicted Elo", adjusted);
        for (label, rate, delta) in rates.changes(self, old, share) {
            ensure!(
                rate.is_finite() && rate >= 0.,
                "invalid penalty for {label}"
            );
            if let Some(delta) = delta {
                adjusted -= rate * delta;
                row(label, delta, -rate * delta);
            } else {
                let why = if rate == 0. {
                    "disabled"
                } else {
                    "no comparable data"
                };
                println!("{label:<26} {why:>25}");
            }
        }
        ensure!(adjusted.is_finite(), "invalid adjusted score");
        println!("{:<26} {:>+25.4}", "Adjusted score", adjusted);
        println!("Timing noise (paired MAD): {noise:.4} Elo");
        let shift = |time| adjusted + (time - timing.median) * calibration.elo_per_eval_ns;
        let (a, b): (f64, f64) = (shift(timing.min), shift(timing.max));
        println!(
            "Adjusted range from timing: {:+.4} to {:+.4} Elo",
            a.min(b),
            a.max(b)
        );
        if speed.abs() <= noise || (timing.min <= 0. && timing.max >= 0.) {
            println!("Latency change is within timing noise.");
        }
        if adjusted.abs() <= noise || (a.min(b) <= 0. && a.max(b) >= 0.) {
            println!("Adjusted score is within timing noise.");
        }
        Ok(())
    }
}

impl Penalties {
    fn changes(
        &self,
        new: &Costs,
        old: &Costs,
        share: f64,
    ) -> [(&'static str, f64, Option<f64>); 4] {
        let runs = new
            .training
            .as_ref()
            .zip(old.training.as_ref())
            .filter(|(a, b)| a.start() == b.start());
        [
            (
                "Weighted MiB",
                self.elo_per_weighted_mib,
                Some((new.weighted_mib - old.weighted_mib) * share),
            ),
            (
                "Evaluators",
                self.elo_per_evaluator,
                Some(new.evaluators as f64 - old.evaluators as f64),
            ),
            (
                "Training minutes",
                self.elo_per_training_minute,
                runs.map(|(a, b)| (a.elapsed_ns as f64 - b.elapsed_ns as f64) / 60e9),
            ),
            (
                "Million fitted positions",
                self.elo_per_million_positions,
                runs.map(|(a, b)| (a.positions as f64 - b.positions as f64) / 1e6),
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_weights_by_validation_frequency_across_batches() {
        let data = df!(
            "validation" => [true, true, false, true],
            "evaluator" => [0u32, 1, 0, 1],
            "count" => [1u64, 1, 100, 2],
        )
        .unwrap();
        assert_eq!(weighted_mib(&data, &[1 << 20, 3 << 20], 4).unwrap(), 2.5);
    }

    #[test]
    fn sum_loaded_files_only_when_metadata_is_complete() {
        let mut training = Training::default();
        for warm in [true, false] {
            training.add(Some(TrainingMetadata {
                warm,
                positions: 42,
                elapsed_ns: 17,
            }));
        }
        let mut total = training.complete().unwrap();
        assert_eq!(total.start(), "mixed");
        assert_eq!((total.positions, total.elapsed_ns), (84, 34));
        total.add(None);
        assert!(total.complete().is_none());
    }

    #[test]
    fn only_compare_matching_training_runs() {
        let rates = Penalties {
            elo_per_weighted_mib: 2.,
            elo_per_training_minute: 3.,
            elo_per_million_positions: 4.,
            elo_per_evaluator: 0.,
        };
        let costs = |n| Costs {
            weighted_mib: 4. - n as f64,
            evaluators: n,
            training: Some(Training {
                elapsed_ns: 30_000_000_000 * n as u64,
                positions: 1_000_000 * n as u64,
                warm: n,
                ..Training::default()
            }),
        };
        let old = costs(1);
        let mut new = costs(2);
        let changes = |new: &Costs| {
            rates
                .changes(new, &old, 1.)
                .map(|(_, rate, delta)| delta.map(|v| rate * v))
        };
        assert_eq!(changes(&new), [Some(-2.), Some(0.), Some(1.5), Some(4.)]);
        let selected = rates.changes(&new, &old, 0.25).map(|(_, _, delta)| delta);
        assert_eq!(selected, [Some(-0.25), Some(1.), Some(0.5), Some(1.)]);
        new.training.as_mut().unwrap().cold = 1;
        assert_eq!(&changes(&new)[2..], &[None, None]);
        new.training = None;
        assert_eq!(&changes(&new)[2..], &[None, None]);
    }
}
