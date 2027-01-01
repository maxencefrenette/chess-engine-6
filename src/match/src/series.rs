use crate::{OPPONENT, RESULTS, canonical_clock, cores, fastchess, results, stockfish_path};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchConfig {
    pub time_control: String,
    pub opening_pairs: std::num::NonZeroUsize,
}

pub struct Series {
    _lock: fs::File,
    _snapshot: tempfile::TempDir,
    engine: PathBuf,
    baseline: PathBuf,
    clock: String,
    cpus: Vec<String>,
    draw: fastchess::Draw,
}

impl Series {
    pub fn new(settings: &MatchConfig, engine: &str) -> Result<Self> {
        let clock = canonical_clock(&settings.time_control)
            .context("invalid time_control in config/eval.toml")?;
        let _lock = crate::lock()?;
        let snapshot = tempfile::tempdir_in("build")?;
        let engine_path = snapshot.path().canonicalize()?.join("Rust");
        fs::copy(engine, &engine_path).with_context(|| format!("copying {engine}"))?;
        Ok(Self {
            _lock,
            _snapshot: snapshot,
            engine: engine_path,
            baseline: stockfish_path()?,
            clock,
            cpus: cores()?,
            draw: fastchess::Draw::random(settings.opening_pairs.get()),
        })
    }

    pub fn play(&self, experiment: Option<fastchess::Perturbation>) -> Result<PathBuf> {
        let Self {
            engine,
            baseline,
            clock,
            cpus,
            ..
        } = self;
        let pairs = self.draw.pairs;
        let dir = prepare(
            baseline,
            self.draw,
            cpus,
            clock,
            engine,
            experiment.is_some(),
        )?;
        let summary = fastchess::play(
            &dir,
            fastchess::Player::rust(engine),
            baseline,
            clock,
            cpus,
            self.draw,
            experiment,
        )?;
        results::verify(&fs::read_to_string(dir.join("games.pgn"))?, pairs, clock)?;
        fs::write(dir.join("summary.txt"), summary)?;
        println!("Verified {pairs} pairs in {}", dir.display());
        Ok(dir)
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

fn prepare(
    baseline: &Path,
    draw: fastchess::Draw,
    cpus: &[String],
    clock: &str,
    engine: &Path,
    experiment: bool,
) -> Result<PathBuf> {
    let revision = output(Command::new("git").args(["rev-parse", "HEAD"]))?;
    let status = output(Command::new("git").args(["status", "--short"]))?;
    let dirty = if status.is_empty() { "" } else { "-dirty" };
    let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
    let prefix = if experiment { "experiment-" } else { "" };
    let dir = PathBuf::from(RESULTS).join(format!("{prefix}{date}-{}{dirty}-full", &revision[..7]));
    fs::create_dir(&dir)?;
    println!("Match files: {}", dir.display());
    let book = openings::BOOK;
    let book_revision = openings::REVISION;
    let fastchess::Draw { pairs, seed } = draw;
    let version = output(Command::new("fastchess").arg("-version"))?;
    let hashes = output(
        Command::new("sha256sum")
            .current_dir(&dir)
            .arg(engine)
            .arg(baseline),
    )?;
    let list = cpus.join(",");
    fs::write(
        dir.join("manifest.txt"),
        format!(
            "{revision}\n{status}\n{version}\nCPUs {list}, TC {clock}, opponent {OPPONENT}\nBook: {book}, {pairs} pairs, seed {seed}\n{hashes}\n{book_revision}\n"
        ),
    )?;

    Ok(dir)
}
