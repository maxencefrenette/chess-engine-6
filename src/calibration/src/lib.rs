//! The offline benchmark and match-estimate use the same calibrated slopes.
use anyhow::{Result, ensure};

mod fit;
mod robust;
pub use fit::{Arm, Fit, elo, fit};
pub use robust::{Line, rating};

#[derive(serde::Deserialize)]
pub struct Calibration {
    pub elo_per_wdl_nat: f64,
    pub elo_per_eval_ns: f64,
}

impl Calibration {
    pub fn load() -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Config {
            calibration: Calibration,
        }
        let text = std::fs::read_to_string("config/eval.toml")?;
        Ok(toml::from_str::<Config>(&text)?.calibration)
    }

    pub fn contributions(&self, delta_nats: f64, delta_ns: f64) -> (f64, f64) {
        (
            self.elo_per_wdl_nat * delta_nats,
            self.elo_per_eval_ns * delta_ns,
        )
    }

    pub fn report(&self, delta_nats: f64, delta_ns: f64) -> Result<f64> {
        let (accuracy, speed) = self.contributions(delta_nats, delta_ns);
        let total = accuracy + speed;
        ensure!(total.is_finite(), "changes must be finite");
        for (label, value) in [
            ("Validation WDL cross-entropy", accuracy),
            ("Evaluation latency", speed),
            ("Combined estimate", total),
        ] {
            if value.abs() < 0.05 {
                println!("{label}: 0.0 Elo");
            } else {
                println!("{label}: {value:+.1} Elo");
            }
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_error_and_higher_latency_have_opposite_effects() {
        let calibration = Calibration {
            elo_per_wdl_nat: -358.012052,
            elo_per_eval_ns: -0.05,
        };
        let (accuracy, speed) = calibration.contributions(-0.01, 100.);
        assert!((accuracy - 3.58012052).abs() < 1e-9);
        assert!((speed + 5.0).abs() < 1e-9);
        assert!(calibration.report(f64::NAN, 0.).is_err());
    }
}
