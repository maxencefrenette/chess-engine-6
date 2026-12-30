use anyhow::{Context, Result, ensure};

#[derive(serde::Deserialize, serde::Serialize)]
pub struct Run {
    pub kind: Option<String>,
    pub noise: u32,
    pub delay_ns: u32,
    pub uci_elo: Option<u16>,
    pub offset: usize,
    pub pairs: usize,
    #[serde(flatten)]
    pub measurement: Measurement,
}

#[derive(Clone, Default, serde::Deserialize, serde::Serialize)]
pub struct Measurement {
    pub control_mae_cp: Option<f64>,
    pub mae_cp: Option<f64>,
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
    Noise(&'static str, u32),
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
            Self::Noise(kind, _) => kind,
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
        Ok(match Self::new(noise, delay_ns)? {
            Self::Noise(_, n) => Self::Noise(kind, n),
            other => other,
        })
    }

    pub fn new(noise: u32, delay_ns: u32) -> Result<Self> {
        ensure!(noise <= 3000, "noise amplitude exceeds 3000 engine units");
        ensure!(delay_ns <= 100_000, "delay exceeds 100000 ns");
        Ok(match (noise, delay_ns) {
            (0, 0) => Self::Control,
            (n, 0) => Self::Noise("uniform", n),
            (0, n) => Self::Latency(n),
            _ => anyhow::bail!("vary only one input per match"),
        })
    }

    pub fn levels(command: &str, args: &[String]) -> Result<Vec<Self>> {
        if command == "study" {
            ensure!(args.is_empty(), "study uses fixed levels");
            let mut runs = vec![Self::Control];
            for (kind, levels) in SWEEP {
                for level in levels {
                    runs.push(Self::named(kind, level, 0)?);
                }
            }
            return Ok(runs);
        }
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
            Self::Noise(_, n) => (n, 0),
            Self::Latency(n) => (0, n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Experiment::{self, *};

    #[test]
    fn study_measurements_round_trip_and_old_runs_still_parse() {
        let legacy = "noise = 0\ndelay_ns = 0\noffset = 0\npairs = 24\nuci_elo = 3190\n";
        let old: super::Run = toml::from_str(legacy).unwrap();
        assert!(old.measurement.sample.is_none());
        let mut run = old;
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
    fn both_sweeps_share_one_control() {
        assert_eq!(
            Experiment::levels("noise", &[]).unwrap(),
            [
                Control,
                Noise("uniform", 80),
                Noise("uniform", 160),
                Noise("uniform", 225)
            ]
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
