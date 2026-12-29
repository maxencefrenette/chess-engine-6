use anyhow::{Context, Result, ensure};
use resources::{BOOK, book, cores, stockfish_path};
use std::{
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    process::Command,
};

mod fastchess;
mod resources;
mod results;

const RESULTS: &str = "bench/results";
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

fn openings(pairs: usize) -> Result<Vec<String>> {
    let mut zip = book()?;
    let lines = BufReader::new(zip.by_name(BOOK)?)
        .lines()
        .take(pairs)
        .collect::<io::Result<Vec<_>>>()?;
    ensure!(lines.len() == pairs, "PAIRS exceeds the opening book");
    Ok(lines)
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (Some("history"), None) => return results::history(),
        (None, None) => {}
        _ => anyhow::bail!("usage: chess-benchmark [history]"),
    }

    for key in ["CONCURRENCY", "NODES", "SF_NODES", "TC", "SF_ELO"] {
        ensure!(
            env::var_os(key).is_none(),
            "only PAIRS can be set, remove {key}"
        );
    }
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let Evals { stockfish } = toml::from_str(&config).context("invalid config/eval.toml")?;
    ensure!(
        (1320..=3190).contains(&stockfish.uci_elo),
        "stockfish.uci_elo must be between 1320 and 3190"
    );
    let pairs: usize = env::var("PAIRS")
        .unwrap_or_else(|_| "100".into())
        .parse()
        .context("invalid PAIRS")?;
    ensure!(pairs > 0, "PAIRS must be positive");
    ensure!(
        Path::new("build/stockfish-rust").is_file(),
        "missing engine, run mise run build-stockfish first"
    );
    fs::create_dir_all(RESULTS)?;
    let lock = File::create(format!("{RESULTS}/match.lock"))?;
    lock.try_lock().context("a benchmark is already running")?;

    let cpus = cores()?;
    let baseline = stockfish_path()?;
    let fens = openings(pairs)?;
    let dir = prepare(&baseline, &fens, &cpus, &stockfish)?;
    let summary = fastchess::play(&dir, &baseline, &stockfish, &cpus, pairs)?;
    results::verify(
        &fs::read_to_string(dir.join("games.pgn"))?,
        &fens,
        &stockfish.name(),
    )?;
    fs::write(dir.join("summary.txt"), summary)?;
    println!("Verified {pairs} pairs in {}", dir.display());
    Ok(())
}

fn prepare(
    baseline: &Path,
    fens: &[String],
    cpus: &[String],
    stockfish: &Stockfish,
) -> Result<PathBuf> {
    let opponent = stockfish.name();
    let elo = stockfish.uci_elo;
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let dir = PathBuf::from(RESULTS).join(format!("{date}-{}{dirty}-elo{elo}", &revision[..7]));
    fs::create_dir(&dir)?;
    let pairs = fens.len();
    println!("Match files: {}", dir.display());
    fs::write(dir.join("openings.epd"), fens.join("\n") + "\n")?;
    fs::copy("build/stockfish-rust", dir.join("Rust"))?;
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
            "{revision}\n{status}\n{version}\nCPUs {list}, TC {CLOCK}, opponent {opponent}\nBook: {BOOK}, first {pairs} positions\n{hashes}\n"
        ),
    )?;

    Ok(dir)
}
