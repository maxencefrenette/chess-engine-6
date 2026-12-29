//! The offline benchmark and match-estimate use the same calibrated slopes.
use anyhow::{Context, Result, ensure};

#[derive(serde::Deserialize)]
pub struct Calibration {
    elo_per_mae_cp: f64,
    elo_per_eval_ns: f64,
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

    fn contributions(&self, delta_cp: f64, delta_ns: f64) -> (f64, f64) {
        (
            self.elo_per_mae_cp * delta_cp,
            self.elo_per_eval_ns * delta_ns,
        )
    }

    pub fn report(&self, delta_cp: f64, delta_ns: f64) -> Result<()> {
        let (accuracy, speed) = self.contributions(delta_cp, delta_ns);
        let total = accuracy + speed;
        ensure!(total.is_finite(), "changes must be finite");
        for (label, value) in [
            ("Validation MAE", accuracy),
            ("Evaluation latency", speed),
            ("Combined estimate", total),
        ] {
            if value.abs() < 0.05 {
                println!("{label}: 0.0 Elo");
            } else {
                println!("{label}: {value:+.1} Elo");
            }
        }
        Ok(())
    }
}

pub fn estimate(changes: &[String]) -> Result<()> {
    let calibration = Calibration::load()?;
    if changes.is_empty() {
        println!("Validation MAE: {:+.2} Elo/cp", calibration.elo_per_mae_cp);
        println!(
            "Evaluation latency: {:+.2} Elo per 100 ns/eval",
            100. * calibration.elo_per_eval_ns
        );
        return Ok(());
    }
    let [mae, ns] = changes else {
        anyhow::bail!("expected changes in validation MAE (cp) and latency (ns/eval)");
    };
    calibration.report(
        mae.parse().context("invalid MAE change")?,
        ns.parse().context("invalid latency change")?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_error_and_higher_latency_have_opposite_effects() {
        let calibration = Calibration {
            elo_per_mae_cp: -6.,
            elo_per_eval_ns: -0.05,
        };
        assert_eq!(calibration.contributions(-1., 100.), (6., -5.));
        assert!(calibration.report(f64::NAN, 0.).is_err());
    }
}
