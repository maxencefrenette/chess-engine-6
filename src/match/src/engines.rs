//! The same verified, color-reversed book pairs drive self-play and Elo tests.
use crate::{canonical_clock, cores, fastchess, results, stockfish_path};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const PEER: &str = "SF19-A";

pub fn digest(path: &Path) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(
        fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
    )?;
    Ok(hasher.finalize().to_hex().to_string())
}

#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Conditions {
    pub clock: String,
    pub opponent: String,
    pub book: String,
    pub seed: Option<u32>,
    book_revision: Option<String>,
    fastchess: Option<String>,
    cpus: Vec<String>,
    engine_hash: String,
    stockfish_hash: String,
    weights_hash: Option<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    pub pairs: usize,
    pub player: String,
    #[serde(flatten)]
    pub conditions: Conditions,
}

pub enum Challenger<'a> {
    SelfPlay,
    Runtime { weights: &'a Path, hash: String },
    Rust(Option<fastchess::Perturbation>),
}

pub struct MatchResult {
    pub pgn: String,
    pub fens: Vec<String>,
    pub scores: Vec<f64>,
}

pub struct Engines {
    sf: PathBuf,
    rust: PathBuf,
    cpus: Vec<String>,
    version: String,
    pub sf_hash: String,
    pub rust_hash: String,
}

impl Engines {
    pub fn load() -> Result<Self> {
        let sf = stockfish_path()?;
        let rust = Path::new("build/stockfish-runtime")
            .canonicalize()
            .context("run mise run build-runtime")?;
        Self::from_paths(sf, rust)
    }

    // Leave a long sweep independent of later builds and mise updates.
    pub fn frozen(dir: &Path, resume: bool) -> Result<Self> {
        let sf = dir.join("SF19");
        let rust = dir.join("Rust");
        if !resume {
            let builtin = Self::load()?;
            fs::copy(builtin.sf, &sf)?;
            fs::copy(builtin.rust, &rust)?;
        }
        Self::from_paths(sf.canonicalize()?, rust.canonicalize()?)
    }

    pub(crate) fn from_paths(sf: PathBuf, rust: PathBuf) -> Result<Self> {
        Ok(Self {
            sf_hash: digest(&sf)?,
            rust_hash: digest(&rust)?,
            sf,
            rust,
            cpus: cores()?,
            version: crate::output(std::process::Command::new("fastchess").arg("-version"))?,
        })
    }

    /// A failed game or interrupted run never publishes a match directory.
    pub fn play(
        &self,
        dir: &Path,
        clock: &str,
        draw: fastchess::Draw,
        challenger: Challenger,
    ) -> Result<MatchResult> {
        let clock = canonical_clock(clock)?;
        let fastchess::Draw { pairs, seed } = draw;
        ensure!(pairs > 0, "opening_pairs must be positive");
        let (name, engine, engine_hash) = if matches!(challenger, Challenger::SelfPlay) {
            (PEER, &self.sf, &self.sf_hash)
        } else {
            ("Rust", &self.rust, &self.rust_hash)
        };
        let (weights, weights_hash, experiment) = match challenger {
            Challenger::Runtime { weights, hash } => (Some(weights), Some(hash), None),
            Challenger::Rust(experiment) => (None, None, experiment),
            Challenger::SelfPlay => (None, None, None),
        };
        let manifest = toml::to_string(&Manifest {
            pairs,
            player: name.into(),
            conditions: Conditions {
                clock: clock.clone(),
                opponent: crate::OPPONENT.into(),
                book: openings::BOOK.into(),
                book_revision: Some(openings::REVISION.into()),
                seed: Some(seed),
                fastchess: Some(self.version.clone()),
                cpus: self.cpus.clone(),
                engine_hash: engine_hash.clone(),
                stockfish_hash: self.sf_hash.clone(),
                weights_hash,
            },
        })?;
        let verify = |from: &Path| -> Result<MatchResult> {
            let pgn = fs::read_to_string(from.join("games.pgn"))?;
            let (fens, scores) = results::verify_as(&pgn, pairs, &clock, name)?;
            Ok(MatchResult { pgn, fens, scores })
        };
        if dir.try_exists()? {
            ensure!(
                weights.is_some(),
                "match directory already exists: {}",
                dir.display()
            );
            ensure!(
                fs::read_to_string(dir.join("manifest.toml"))? == manifest,
                "different engines, weights, clock or openings at {}",
                dir.display()
            );
            return verify(dir);
        }
        let root = dir.parent().context("missing parent directory")?;
        fs::create_dir_all(root)?;
        let pending = tempfile::tempdir_in(root)?;
        let path = pending.path();
        fs::write(path.join("manifest.toml"), &manifest)?;
        println!("{} · {pairs} pairs at {clock}, seed {seed}", dir.display());
        let summary = fastchess::play(
            path,
            (name, engine, weights),
            &self.sf,
            &clock,
            &self.cpus,
            draw,
            experiment,
        )?;
        fs::write(path.join("summary.txt"), summary)?;
        let result = verify(path)?;
        fs::rename(path, dir)?;
        Ok(result)
    }
}
