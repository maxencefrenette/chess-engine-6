use crate::{Challenger, Engines, RESULTS, canonical_clock, fastchess, output, stockfish_path};
use anyhow::{Context, Result};
use std::{fs, path::PathBuf, process::Command};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchConfig {
    pub time_control: String,
    pub opening_pairs: std::num::NonZeroUsize,
}

pub struct Series {
    _lock: fs::File,
    _snapshot: tempfile::TempDir,
    engines: Engines,
    clock: String,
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
            engines: Engines::from_paths(stockfish_path()?, engine_path)?,
            clock,
            draw: fastchess::Draw::random(settings.opening_pairs.get()),
        })
    }

    pub fn play(&self, experiment: Option<fastchess::Perturbation>) -> Result<PathBuf> {
        let revision = output(Command::new("git").args([
            "describe",
            "--always",
            "--dirty",
            "--exclude",
            "*",
        ]))?;
        let date = output(Command::new("date").args(["-u", "+%Y%m%dT%H%M%SZ"]))?;
        let prefix = if experiment.is_some() {
            "experiment-"
        } else {
            ""
        };
        let dir = PathBuf::from(RESULTS).join(format!("{prefix}{date}-{revision}-full"));
        self.engines
            .play(&dir, &self.clock, self.draw, Challenger::Rust(experiment))?;
        Ok(dir)
    }
}
