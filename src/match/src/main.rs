use anyhow::{Context, Result, ensure};
use experiment::Experiment;
use resources::{BOOK, book, cores, stockfish_path};
use std::{
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    process::Command,
};

mod experiment;
mod fastchess;
mod fit;
#[cfg(feature = "calibration")]
mod measure;
mod resources;
mod results;
mod study;

const RESULTS: &str = "results/match";
const CLOCK: &str = "3+0.03";

#[derive(serde::Deserialize)]
struct Evals {
    stockfish: Stockfish,
    study: StudySettings,
}

#[derive(serde::Deserialize)]
struct StudySettings {
    opening_pairs: usize,
    #[serde(flatten)]
    opponent: Stockfish,
}

#[derive(serde::Deserialize)]
struct Stockfish {
    uci_elo: Option<u16>,
}

impl Stockfish {
    fn name(&self) -> String {
        self.uci_elo
            .map_or_else(|| "SF19".into(), |elo| format!("SF19-Elo{elo}"))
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

fn openings(pairs: usize, offset: usize) -> Result<Vec<String>> {
    let mut zip = book()?;
    let lines = BufReader::new(zip.by_name(BOOK)?)
        .lines()
        .skip(offset)
        .take(pairs)
        .collect::<io::Result<Vec<_>>>()?;
    ensure!(lines.len() == pairs, "PAIRS exceeds the opening book");
    Ok(lines)
}

fn estimate(changes: &[String]) -> Result<()> {
    let calibration = chess_calibration::Calibration::load()?;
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

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let experiments = match args.as_slice() {
        #[cfg(feature = "calibration")]
        [name] if name == "metrics" => return measure::report(),
        [name] if name == "history" => return results::history(),
        [name, changes @ ..] if name == "estimate" => return estimate(changes),
        [name, dirs @ ..] if name == "charts" => return study::report(dirs),
        [name, dirs @ ..] if name == "fit" => return fit::report(dirs),
        [name, values @ ..] if matches!(name.as_str(), "noise" | "latency" | "study") => {
            ensure!(
                cfg!(feature = "calibration"),
                "run mise run match-{name} or enable the calibration feature"
            );
            Experiment::levels(name, values)?
                .into_iter()
                .map(Some)
                .collect()
        }
        [] => vec![None],
        _ => anyhow::bail!(
            "usage: chess-match [history | metrics | study | charts [match directories ...] | noise [units ...] | latency [ns ...] | fit <match directories ...> | estimate [delta_mae_cp delta_ns]]"
        ),
    };
    play(experiments, args.first().is_some_and(|cmd| cmd == "study"))
}

fn settings(study: bool) -> Result<(Stockfish, usize, usize)> {
    let offset = env::var("PAIR_OFFSET")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .context("invalid PAIR_OFFSET")?;
    for key in ["CONCURRENCY", "NODES", "SF_NODES", "TC", "SF_ELO"] {
        ensure!(
            env::var_os(key).is_none(),
            "remove {key} to use the standard match settings"
        );
    }
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let config: Evals = toml::from_str(&config).context("invalid config/eval.toml")?;
    let (stockfish, default_pairs) = if study {
        (config.study.opponent, config.study.opening_pairs)
    } else {
        (config.stockfish, 100)
    };
    ensure!(
        stockfish
            .uci_elo
            .is_none_or(|elo| (1320..=3190).contains(&elo)),
        "uci_elo must be between 1320 and 3190"
    );
    let pairs: usize = env::var("PAIRS")
        .unwrap_or_else(|_| default_pairs.to_string())
        .parse()
        .context("invalid PAIRS")?;
    ensure!(pairs > 0, "PAIRS must be positive");
    ensure!(
        !study || pairs >= 2,
        "study needs at least two opening pairs"
    );
    Ok((stockfish, pairs, offset))
}

fn play(experiments: Vec<Option<Experiment>>, study: bool) -> Result<()> {
    let (stockfish, pairs, offset) = settings(study)?;
    let engine = if experiments[0].is_some() {
        "build/stockfish-experiment"
    } else {
        "build/stockfish-rust"
    };
    ensure!(
        Path::new(engine).is_file(),
        "missing {engine}, run the corresponding mise match task"
    );
    fs::create_dir_all(RESULTS)?;
    let lock = File::create(format!("{RESULTS}/match.lock"))?;
    lock.try_lock().context("a match is already running")?;

    let cpus = cores()?;
    let baseline = stockfish_path()?;
    let fens = openings(pairs, offset)?;
    let mut dirs = Vec::new();
    let mut snapshot = None;
    let compare = experiments.len() > 1 && experiments.contains(&Some(Experiment::Control));
    #[cfg(feature = "calibration")]
    let measurements = measure::inputs(&experiments)?;
    for experiment in experiments {
        if let Some(trial) = experiment {
            println!("Experiment {trial:?}");
        }
        let dir = prepare(
            &baseline,
            &fens,
            &cpus,
            &stockfish,
            snapshot.as_deref().unwrap_or(Path::new(engine)),
            offset,
            experiment,
        )?;
        snapshot.get_or_insert_with(|| dir.join("Rust"));
        #[cfg(feature = "calibration")]
        if let Some(trial) = experiment {
            let (noise, delay_ns) = trial.values();
            let run = experiment::Run {
                kind: Some(trial.kind().into()),
                noise,
                delay_ns,
                offset,
                pairs,
                uci_elo: stockfish.uci_elo,
                measurement: measurements[&trial].clone(),
            };
            fs::write(dir.join("experiment.toml"), toml::to_string(&run)?)?;
        }
        let summary = fastchess::play(&dir, &baseline, &stockfish, &cpus, pairs, experiment)?;
        results::verify(
            &fs::read_to_string(dir.join("games.pgn"))?,
            &fens,
            &stockfish.name(),
        )?;
        fs::write(dir.join("summary.txt"), summary)?;
        println!("Verified {pairs} pairs in {}", dir.display());
        dirs.push(dir.display().to_string());
    }
    if study {
        study::report(&dirs)?;
    } else if compare {
        fit::report(&dirs)?;
    }
    Ok(())
}

fn prepare(
    baseline: &Path,
    fens: &[String],
    cpus: &[String],
    stockfish: &Stockfish,
    engine: &Path,
    offset: usize,
    experiment: Option<Experiment>,
) -> Result<PathBuf> {
    let opponent = stockfish.name();
    let strength = stockfish
        .uci_elo
        .map_or_else(|| "full".into(), |elo| format!("elo{elo}"));
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let prefix = if experiment.is_some() {
        "experiment-"
    } else {
        ""
    };
    let dir = PathBuf::from(RESULTS).join(format!(
        "{prefix}{date}-{}{dirty}-{strength}",
        &revision[..7]
    ));
    fs::create_dir(&dir)?;
    let pairs = fens.len();
    println!("Match files: {}", dir.display());
    fs::write(dir.join("openings.epd"), fens.join("\n") + "\n")?;
    // All levels of a sweep use the same large, immutable experiment binary.
    if engine.starts_with(RESULTS) {
        fs::hard_link(engine, dir.join("Rust"))?;
    } else {
        fs::copy(engine, dir.join("Rust"))?;
    }
    let version = output(Command::new("fastchess").arg("-version"))?;
    let hashes = output(
        Command::new("sha256sum")
            .current_dir(&dir)
            .arg("Rust")
            .arg(baseline)
            .arg("openings.epd"),
    )?;
    let list = cpus.join(",");
    fs::write(
        dir.join("manifest.txt"),
        format!(
            "{revision}\n{status}\n{version}\nCPUs {list}, TC {CLOCK}, opponent {opponent}\nBook: {BOOK}, {pairs} positions at offset {offset}\n{hashes}\n"
        ),
    )?;

    Ok(dir)
}
