use anyhow::{Context, Result, ensure};

#[derive(serde::Deserialize)]
struct Calibration {
    elo_per_mae_cp: f64,
    elo_per_eval_ns: f64,
}

pub fn estimate(changes: &[String]) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Config {
        calibration: Calibration,
    }

    let text = std::fs::read_to_string("config/eval.toml")?;
    let Config { calibration } = toml::from_str(&text)?;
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
    let accuracy = calibration.elo_per_mae_cp * mae.parse::<f64>().context("invalid MAE change")?;
    let speed =
        calibration.elo_per_eval_ns * ns.parse::<f64>().context("invalid latency change")?;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Experiment {
    Control,
    Noise(u32),
    Latency(u32),
}

impl Experiment {
    pub fn new(noise: u32, delay_ns: u32) -> Result<Self> {
        ensure!(noise <= 3000, "noise amplitude exceeds 3000 engine units");
        ensure!(delay_ns <= 100_000, "delay exceeds 100000 ns");
        Ok(match (noise, delay_ns) {
            (0, 0) => Self::Control,
            (n, 0) => Self::Noise(n),
            (0, n) => Self::Latency(n),
            _ => anyhow::bail!("vary only one input per match"),
        })
    }

    pub fn levels(command: &str, args: &[String]) -> Result<Vec<Self>> {
        let defaults: &[u32] = match command {
            "noise" => &[0, 80, 160, 225],
            "latency" => &[0, 800, 2000],
            _ => anyhow::bail!("expected noise or latency"),
        };
        let levels = if args.is_empty() {
            defaults.to_vec()
        } else {
            args.iter()
                .map(|s| s.parse::<u32>().context("expected a nonnegative integer"))
                .collect::<Result<Vec<_>>>()?
        };
        levels
            .into_iter()
            .map(|n| match command {
                "noise" => Self::new(n, 0),
                _ => Self::new(0, n),
            })
            .collect()
    }

    pub fn values(self) -> (u32, u32) {
        match self {
            Self::Control => (0, 0),
            Self::Noise(n) => (n, 0),
            Self::Latency(n) => (0, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Experiment::{self, *};

    #[test]
    fn both_sweeps_share_one_control() {
        assert_eq!(
            Experiment::levels("noise", &[]).unwrap(),
            [Control, Noise(80), Noise(160), Noise(225)]
        );
        assert_eq!(
            Experiment::levels("latency", &[]).unwrap(),
            [Control, Latency(800), Latency(2000)]
        );
        assert_eq!(
            Experiment::levels("latency", &["0".into(), "400".into()]).unwrap(),
            [Control, Latency(400)]
        );
        assert!(Experiment::new(1, 1).is_err());
        assert!(Experiment::levels("noise", &["-1".into()]).is_err());
        assert!(Experiment::levels("latency", &["200000".into()]).is_err());
    }
}
