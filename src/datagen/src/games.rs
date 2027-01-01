//! The same verified, color-reversed book pairs drive self-play and Elo tests.
use anyhow::{Context, Result, ensure};
use chess_match::{canonical_clock, cores, fastchess, results, stockfish_path};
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

pub fn weights_hash(dir: &Path) -> Result<String> {
    let mut hash = blake3::Hasher::new();
    for id in chess_eval::EvaluatorId::trainable() {
        hash.update(id.name().as_bytes());
        hash.update(digest(&id.weight_path(dir))?.as_bytes());
    }
    Ok(hash.finalize().to_hex().to_string())
}

pub struct Engines {
    sf: PathBuf,
    rust: PathBuf,
    cpus: Vec<String>,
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

    fn from_paths(sf: PathBuf, rust: PathBuf) -> Result<Self> {
        Ok(Self {
            sf_hash: digest(&sf)?,
            rust_hash: digest(&rust)?,
            sf,
            rust,
            cpus: cores()?,
        })
    }

    /// A failed game or interrupted run never publishes a match directory.
    pub fn play(
        &self,
        dir: &Path,
        clock: &str,
        draw: fastchess::Draw,
        weights: Option<&Path>,
    ) -> Result<(Vec<String>, Vec<f64>)> {
        let clock = canonical_clock(clock)?;
        let fastchess::Draw { pairs, seed } = draw;
        ensure!(pairs > 0, "opening_pairs must be positive");
        let player = match weights {
            None => fastchess::Player {
                name: PEER,
                path: &self.sf,
                weights: None,
            },
            Some(_) => fastchess::Player {
                name: "Rust",
                path: &self.rust,
                weights,
            },
        };
        let name = player.name;
        let model = match weights {
            None => self.sf_hash.clone(),
            Some(path) => format!("{} {}", self.rust_hash, weights_hash(path)?),
        };
        let manifest = format!(
            "{name} {model}\nSF19 {}\n{clock} {pairs} seed={seed} {} {}\n",
            self.sf_hash,
            openings::BOOK,
            openings::REVISION
        );
        let verify = |from: &Path| -> Result<(Vec<String>, Vec<f64>)> {
            ensure!(
                fs::read_to_string(from.join("inputs.txt"))? == manifest,
                "different engines, weights, clock or openings at {}",
                from.display()
            );
            let pgn = fs::read_to_string(from.join("games.pgn"))?;
            results::verify_as(&pgn, pairs, &clock, name)
        };
        if dir.try_exists()? {
            return verify(dir);
        }
        let root = dir.parent().context("missing parent directory")?;
        fs::create_dir_all(root)?;
        let pending = tempfile::tempdir_in(root)?;
        let path = pending.path();
        fs::write(path.join("inputs.txt"), &manifest)?;
        println!("{} · {pairs} pairs at {clock}, seed {seed}", dir.display());
        let summary = fastchess::play(path, player, &self.sf, &clock, &self.cpus, draw, None)?;
        fs::write(path.join("summary.txt"), summary)?;
        let scores = verify(path)?;
        fs::rename(path, dir)?;
        Ok(scores)
    }
}
