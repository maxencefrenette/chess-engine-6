use anyhow::{Context, Result, ensure};

#[derive(serde::Deserialize, serde::Serialize)]
pub struct Run {
    pub kind: String,
    pub noise: u32,
    pub delay_ns: u32,
    pub offset: usize,
    pub pairs: usize,
    #[serde(flatten)]
    pub measurement: Measurement,
}

#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct Measurement {
    pub extra_ns: Option<f64>,
    pub metrics: Option<[f64; 7]>,
    #[serde(flatten)]
    pub sample: Option<TestSample>,
}

#[derive(Clone, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct TestSample {
    pub test_positions: usize,
    pub test_blake3: String,
    pub limit_cp: i32,
    pub ranking_pairs: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Experiment {
    Control,
    ValidationMetric(&'static str, u32),
    Latency(u32),
}

pub const SWEEP: [(&str, [u32; 2]); 7] = [
    ("uniform", [120, 240]),
    ("rare", [500, 1000]),
    ("near", [160, 320]),
    ("far", [240, 480]),
    ("bishop", [120, 240]),
    ("compress", [25, 50]),
    ("expand", [25, 50]),
];

impl Experiment {
    pub fn kind(self) -> &'static str {
        match self {
            Self::ValidationMetric(kind, _) => kind,
            _ => "uniform",
        }
    }

    pub fn named(kind: &str, noise: u32, delay_ns: u32) -> Result<Self> {
        let kind = SWEEP
            .iter()
            .find(|(name, _)| *name == kind)
            .context("unknown noise type")?
            .0;
        ensure!(
            kind == "uniform" || noise > 0,
            "expected a positive noise level"
        );
        ensure!(
            !matches!(kind, "compress" | "expand") || noise < 100,
            "expected a percentage below 100"
        );
        ensure!(noise <= 3000, "noise amplitude exceeds 3000 engine units");
        ensure!(delay_ns <= 100_000, "delay exceeds 100000 ns");
        Ok(match (noise, delay_ns) {
            (0, 0) => Self::Control,
            (n, 0) => Self::ValidationMetric(kind, n),
            (0, n) => Self::Latency(n),
            _ => anyhow::bail!("vary only one input per match"),
        })
    }

    pub fn levels(command: &str, args: &[String]) -> Result<Vec<Self>> {
        if command == "validation-metric" {
            ensure!(args.is_empty(), "validation-metric uses fixed levels");
            let mut runs = vec![Self::Control];
            for (kind, levels) in SWEEP {
                for level in levels {
                    runs.push(Self::named(kind, level, 0)?);
                }
            }
            return Ok(runs);
        }
        ensure!(
            command == "latency",
            "expected latency or validation-metric"
        );
        let levels = if args.is_empty() {
            vec![0, 800, 2000]
        } else {
            args.iter()
                .map(|s| s.parse::<u32>().context("expected a nonnegative integer"))
                .collect::<Result<Vec<_>>>()?
        };
        levels
            .into_iter()
            .map(|n| Self::named("uniform", 0, n))
            .collect()
    }

    pub fn values(self) -> (u32, u32) {
        match self {
            Self::Control => (0, 0),
            Self::ValidationMetric(_, n) => (n, 0),
            Self::Latency(n) => (0, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Experiment::{self, *};

    #[test]
    fn validation_metric_measurements_round_trip() {
        let mut run = super::Run {
            kind: "rare".into(),
            noise: 500,
            delay_ns: 0,
            offset: 0,
            pairs: 24,
            measurement: Default::default(),
        };
        run.measurement.sample = Some(super::TestSample {
            test_positions: 100,
            test_blake3: "digest".into(),
            limit_cp: 300,
            ranking_pairs: 40,
        });
        run.measurement.metrics = Some([1.; 7]);
        let saved = toml::to_string(&run).unwrap();
        let parsed: super::Run = toml::from_str(&saved).unwrap();
        assert_eq!(parsed.measurement.sample.unwrap().ranking_pairs, 40);
        assert_eq!(parsed.measurement.metrics, Some([1.; 7]));
    }

    #[test]
    fn latency_levels() {
        assert_eq!(
            Experiment::levels("latency", &[]).unwrap(),
            [Control, Latency(800), Latency(2000)]
        );
        assert_eq!(
            Experiment::levels("latency", &["0".into(), "400".into()]).unwrap(),
            [Control, Latency(400)]
        );
        assert!(Experiment::named("uniform", 1, 1).is_err());
        assert!(Experiment::levels("latency", &["-1".into()]).is_err());
        assert!(Experiment::levels("latency", &["200000".into()]).is_err());
    }
}
