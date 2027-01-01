mod experiment;
mod fit;
mod latency;
mod measure;
mod robust;
mod validation_dataset;
mod validation_metric;

use anyhow::{Context, Result, ensure};
use chess_match::{
    BOOK, MatchConfig, OPPONENT, Series, canonical_clock, fastchess::Perturbation, results,
};
use clap::Parser;
use experiment::Experiment;
use std::fs;

#[derive(serde::Deserialize)]
struct Evals {
    experiments: Experiments,
}

#[derive(serde::Deserialize)]
struct Experiments {
    latency: MatchConfig,
    validation_metric: MatchConfig,
}

impl Evals {
    fn load() -> Result<Self> {
        let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
        toml::from_str(&config).context("invalid config/eval.toml")
    }
}

#[derive(Parser)]
#[command(name = "experiments", rename_all = "snake_case")]
enum Command {
    /// Measure Elo against added evaluation latency in nanoseconds.
    Latency { delays: Vec<String> },
    /// Compare validation metrics against Elo across noise types.
    ValidationMetric,
    /// Generate validation datasets and compare their predictions.
    ValidationDataset {
        #[arg(long)]
        resume: Option<String>,
    },
    /// Measure validation metrics without playing games.
    Metrics,
    /// Plot saved latency results or import match directories.
    ChartLatency { dirs: Vec<String> },
    /// Plot saved validation metric results or import match directories.
    ChartValidationMetric { dirs: Vec<String> },
    /// Plot saved validation dataset results.
    ChartValidationDataset,
}

fn main() -> Result<()> {
    match Command::parse() {
        Command::Metrics => measure::report(),
        Command::ChartLatency { dirs } => latency::report(&dirs, true),
        Command::ChartValidationMetric { dirs } => validation_metric::report(&dirs),
        Command::ChartValidationDataset => validation_dataset::report::redraw(),
        Command::ValidationDataset { resume } => validation_dataset::run(resume.as_deref()),
        Command::ValidationMetric => {
            let config = Evals::load()?.experiments.validation_metric;
            ensure!(
                config.opening_pairs.get() >= 2,
                "validation_metric needs at least two opening pairs"
            );
            let dirs = play(&config, Experiment::levels("validation_metric", &[])?)?;
            validation_metric::report(&dirs)
        }
        Command::Latency { delays } => {
            let levels = Experiment::levels("latency", &delays)?;
            let compare = levels.len() > 1 && levels.contains(&Experiment::Control);
            let dirs = play(&Evals::load()?.experiments.latency, levels)?;
            if compare {
                latency::report(&dirs, false)?;
            }
            Ok(())
        }
    }
}

fn play(config: &MatchConfig, levels: Vec<Experiment>) -> Result<Vec<String>> {
    let series = Series::new(config, "build/stockfish-experiment")?;
    let measurements = measure::inputs(&levels)?;
    let mut dirs = Vec::new();
    for trial in levels {
        println!("Experiment {trial:?}");
        let (noise, delay_ns) = trial.values();
        let dir = series.play(Some(Perturbation {
            kind: trial.kind(),
            noise,
            delay_ns,
        }))?;
        let run = experiment::Run {
            kind: trial.kind().into(),
            noise,
            delay_ns,
            offset: 0,
            pairs: config.opening_pairs.get(),
            measurement: measurements[&trial].clone(),
        };
        fs::write(dir.join("experiment.toml"), toml::to_string(&run)?)?;
        dirs.push(dir.display().to_string());
    }
    Ok(dirs)
}

#[test]
fn experiment_commands_accept_their_own_arguments() {
    let parse = |args: &[&str]| {
        Command::try_parse_from(std::iter::once("experiments").chain(args.iter().copied()))
    };
    assert!(
        matches!(parse(&["latency", "0", "800"]), Ok(Command::Latency { delays }) if delays == ["0","800"])
    );
    assert!(matches!(
        parse(&["validation_metric"]),
        Ok(Command::ValidationMetric)
    ));
    assert!(parse(&["validation_metric", "800"]).is_err());
    assert!(
        matches!(parse(&["validation_dataset","--resume","trial"]), Ok(Command::ValidationDataset {resume:Some(dir)}) if dir=="trial")
    );
}

#[test]
fn experiments_read_separate_clocks_and_opening_counts() {
    let config: Evals = toml::from_str(
        r#"
        [experiments.validation_metric]
        time_control = "2+0.02"
        opening_pairs = 45
        [experiments.latency]
        time_control = "3+0.03"
        opening_pairs = 100
    "#,
    )
    .unwrap();
    let settings = config.experiments;
    assert_eq!(settings.validation_metric.time_control, "2+0.02");
    assert_eq!(settings.validation_metric.opening_pairs.get(), 45);
    assert_eq!(settings.latency.time_control, "3+0.03");
    assert_eq!(settings.latency.opening_pairs.get(), 100);
}
