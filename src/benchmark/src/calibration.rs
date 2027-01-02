#[derive(serde::Deserialize)]
pub struct Calibration {
    pub elo_per_wdl_nat: f64,
    pub elo_per_eval_ns: f64,
}

impl Calibration {
    pub fn load() -> anyhow::Result<Self> {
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
    }
}
