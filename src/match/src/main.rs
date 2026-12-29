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

const RESULTS: &str = "results/match";
const CLOCK: &str = "3+0.03";

#[derive(serde::Deserialize)]
struct Evals {
    stockfish: Stockfish,
}

#[derive(serde::Deserialize)]
struct Stockfish {
    uci_elo: u16,
}

impl Stockfish {
    fn name(&self) -> String {
        format!("SF19-Elo{}", self.uci_elo)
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
        [name] if name == "history" => return results::history(),
        [name, changes @ ..] if name == "estimate" => return estimate(changes),
        [name, dirs @ ..] if name == "fit" => return fit::report(dirs),
        [name, values @ ..] if matches!(name.as_str(), "noise" | "latency") => {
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
            "usage: chess-match [history | noise [units ...] | latency [ns ...] | fit <match directories ...> | estimate [delta_mae_cp delta_ns]]"
        ),
    };
    let offset = env::var("PAIR_OFFSET")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .context("invalid PAIR_OFFSET")?;
    let engine = if experiments[0].is_some() {
        "build/stockfish-experiment"
    } else {
        "build/stockfish-rust"
    };
    for key in ["CONCURRENCY", "NODES", "SF_NODES", "TC", "SF_ELO"] {
        ensure!(
            env::var_os(key).is_none(),
            "remove {key} to use the standard match settings"
        );
    }
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let Evals { stockfish } = toml::from_str(&config).context("invalid config/eval.toml")?;
    ensure!(
        (1320..=3190).contains(&stockfish.uci_elo),
        "uci_elo must be between 1320 and 3190"
    );
    let pairs: usize = env::var("PAIRS")
        .unwrap_or_else(|_| "100".into())
        .parse()
        .context("invalid PAIRS")?;
    ensure!(pairs > 0, "PAIRS must be positive");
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
    let compare = experiments.len() > 1 && experiments.contains(&Some(Experiment::Control));
    for experiment in experiments {
        if let Some(trial) = experiment {
            println!("Experiment {trial:?}");
        }
        let dir = prepare(
            &baseline, &fens, &cpus, &stockfish, engine, offset, experiment,
        )?;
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
    if compare {
        fit::report(&dirs)?;
    }
    Ok(())
}

fn prepare(
    baseline: &Path,
    fens: &[String],
    cpus: &[String],
    stockfish: &Stockfish,
    engine: &str,
    offset: usize,
    experiment: Option<Experiment>,
) -> Result<PathBuf> {
    let opponent = stockfish.name();
    let elo = stockfish.uci_elo;
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let prefix = if experiment.is_some() {
        "experiment-"
    } else {
        ""
    };
    let dir =
        PathBuf::from(RESULTS).join(format!("{prefix}{date}-{}{dirty}-elo{elo}", &revision[..7]));
    fs::create_dir(&dir)?;
    let pairs = fens.len();
    println!("Match files: {}", dir.display());
    fs::write(dir.join("openings.epd"), fens.join("\n") + "\n")?;
    fs::copy(engine, dir.join("Rust"))?;
    #[cfg(feature = "calibration")]
    if let Some(trial) = experiment {
        let (noise, delay) = trial.values();
        let inputs = measure::inputs(trial)?;
        let text = format!(
            "noise = {noise}\ndelay_ns = {delay}\noffset = {offset}\npairs = {pairs}\nuci_elo = {elo}\n{inputs}"
        );
        fs::write(dir.join("experiment.toml"), text)?;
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
