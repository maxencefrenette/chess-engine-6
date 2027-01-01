use anyhow::{Context, Result, ensure};
use chess_match::{
    BOOK, Experiment, OPPONENT, RESULTS, canonical_clock, cores, experiment, fastchess, openings,
    results, stockfish_path,
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

mod fit;
#[cfg(feature = "calibration")]
mod measure;
mod validation_metric;

#[derive(serde::Deserialize)]
struct Evals {
    stockfish: MatchConfig,
    experiments: Experiments,
}

#[derive(serde::Deserialize)]
struct Experiments {
    latency: MatchConfig,
    validation_metric: MatchConfig,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MatchConfig {
    time_control: String,
    opening_pairs: std::num::NonZeroUsize,
}

impl Evals {
    fn load() -> Result<Self> {
        let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
        toml::from_str(&config).context("invalid config/eval.toml")
    }

    fn for_command(&self, command: &str) -> &MatchConfig {
        match command {
            "validation-metric" => &self.experiments.validation_metric,
            "latency" => &self.experiments.latency,
            _ => &self.stockfish,
        }
    }
}

#[test]
fn each_command_uses_its_own_pair_count_and_clock() {
    let config = r#"
        [stockfish]
        time_control = "1+0.01"
        opening_pairs = 25
        [experiments.validation_metric]
        time_control = "2+0.02"
        opening_pairs = 45
        [experiments.latency]
        time_control = "3+0.03"
        opening_pairs = 100
    "#;
    let config: Evals = toml::from_str(config).unwrap();
    for (command, clock, pairs) in [
        ("match", "1+0.01", 25),
        ("validation-metric", "2+0.02", 45),
        ("latency", "3+0.03", 100),
    ] {
        let settings = config.for_command(command);
        assert_eq!(settings.time_control, clock);
        assert_eq!(settings.opening_pairs.get(), pairs);
    }
}

fn output(cmd: &mut Command) -> Result<String> {
    let out = cmd.output().with_context(|| format!("starting {cmd:?}"))?;
    ensure!(
        out.status.success(),
        "{cmd:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8(out.stdout)?.trim_end().to_owned())
}

fn estimate(changes: &[String]) -> Result<()> {
    let calibration = chess_calibration::Calibration::load()?;
    if changes.is_empty() {
        println!(
            "Validation WDL cross-entropy: {:+.2} Elo/nat",
            calibration.elo_per_wdl_nat
        );
        println!(
            "Evaluation latency: {:+.2} Elo per 100 ns/eval",
            100. * calibration.elo_per_eval_ns
        );
        return Ok(());
    }
    let [wdl, ns] = changes else {
        anyhow::bail!(
            "expected changes in validation WDL cross-entropy (nats) and latency (ns/eval)"
        );
    };
    calibration.report(
        wdl.parse().context("invalid WDL cross-entropy change")?,
        ns.parse().context("invalid latency change")?,
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let experiments = match args.as_slice() {
        #[cfg(feature = "calibration")]
        [name] if name == "metrics" => return measure::report(),
        [name, changes @ ..] if name == "estimate" => return estimate(changes),
        [name, dirs @ ..] if name == "charts" => return validation_metric::report(dirs),
        [name, dirs @ ..] if name == "fit" => return fit::report(dirs, true),
        [name, values @ ..] if matches!(name.as_str(), "latency" | "validation-metric") => {
            ensure!(
                cfg!(feature = "calibration"),
                "run mise run experiment-{name} or enable the calibration feature"
            );
            Experiment::levels(name, values)?
                .into_iter()
                .map(Some)
                .collect()
        }
        [] => vec![None],
        _ => anyhow::bail!(
            "usage: chess-match [metrics | validation-metric | charts [match directories ...] | latency [ns ...] | fit [latency directories ...] | estimate [delta_wdl_nats delta_ns]]"
        ),
    };
    play(experiments, args.first().map_or("match", String::as_str))
}

fn play(experiments: Vec<Option<Experiment>>, command: &str) -> Result<()> {
    let config = Evals::load()?;
    let settings = config.for_command(command);
    let clock = canonical_clock(&settings.time_control)
        .context("invalid time_control in config/eval.toml")?;
    let pairs = settings.opening_pairs.get();
    ensure!(
        command != "validation-metric" || pairs >= 2,
        "validation-metric needs at least two opening pairs"
    );
    let engine = if experiments[0].is_some() {
        "build/stockfish-experiment"
    } else {
        "build/stockfish-rust"
    };
    ensure!(
        Path::new(engine).is_file(),
        "missing {engine}, run the corresponding mise match task"
    );
    let _lock = chess_match::lock()?;

    let cpus = cores()?;
    let baseline = stockfish_path()?;
    let fens = openings(pairs, 0)?;
    let mut dirs = Vec::new();
    let snapshot = tempfile::tempdir_in("build")?;
    let engine_path = snapshot.path().canonicalize()?.join("Rust");
    fs::copy(engine, &engine_path)?;
    let compare = experiments.len() > 1 && experiments.contains(&Some(Experiment::Control));
    #[cfg(feature = "calibration")]
    let measurements = measure::inputs(&experiments)?;
    for experiment in experiments {
        if let Some(trial) = experiment {
            println!("Experiment {trial:?}");
        }
        let dir = prepare(&baseline, &fens, &cpus, &clock, &engine_path, experiment)?;
        #[cfg(feature = "calibration")]
        if let Some(trial) = experiment {
            let (noise, delay_ns) = trial.values();
            let run = experiment::Run {
                kind: trial.kind().into(),
                noise,
                delay_ns,
                offset: 0,
                pairs,
                measurement: measurements[&trial].clone(),
            };
            fs::write(dir.join("experiment.toml"), toml::to_string(&run)?)?;
        }
        let summary = fastchess::play(
            &dir,
            fastchess::Player::rust(&engine_path),
            &baseline,
            &clock,
            &cpus,
            pairs,
            experiment,
        )?;
        results::verify(&fs::read_to_string(dir.join("games.pgn"))?, &fens, &clock)?;
        fs::write(dir.join("summary.txt"), summary)?;
        println!("Verified {pairs} pairs in {}", dir.display());
        dirs.push(dir.display().to_string());
    }
    if command == "validation-metric" {
        validation_metric::report(&dirs)?;
    } else if compare {
        fit::report(&dirs, false)?;
    }
    Ok(())
}

fn prepare(
    baseline: &Path,
    fens: &[String],
    cpus: &[String],
    clock: &str,
    engine: &Path,
    experiment: Option<Experiment>,
) -> Result<PathBuf> {
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let prefix = if experiment.is_some() {
        "experiment-"
    } else {
        ""
    };
    let dir = PathBuf::from(RESULTS).join(format!("{prefix}{date}-{}{dirty}-full", &revision[..7]));
    fs::create_dir(&dir)?;
    let pairs = fens.len();
    println!("Match files: {}", dir.display());
    fs::write(dir.join("openings.epd"), fens.join("\n") + "\n")?;
    let version = output(Command::new("fastchess").arg("-version"))?;
    let hashes = output(
        Command::new("sha256sum")
            .current_dir(&dir)
            .arg(engine)
            .arg(baseline)
            .arg("openings.epd"),
    )?;
    let list = cpus.join(",");
    fs::write(
        dir.join("manifest.txt"),
        format!(
            "{revision}\n{status}\n{version}\nCPUs {list}, TC {clock}, opponent {OPPONENT}\nBook: {BOOK}, {pairs} positions at offset 0\n{hashes}\n"
        ),
    )?;

    Ok(dir)
}
