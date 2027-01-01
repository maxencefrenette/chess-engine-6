use super::{Score, selection, timing};
use anyhow::{Context, Result};
use chess_eval::{Artifact, EvalBoard, EvaluatorId};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

pub(super) const REPLAY: &str = "results/benchmark/replay";
pub(super) const FILE: &str = "results/benchmark/replay/baseline.toml";

#[derive(Serialize, Deserialize)]
pub(super) struct Baseline {
    #[serde(flatten)]
    pub(super) score: Score,
    pub(super) provenance: Provenance,
    pub(super) models: selection::Models,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Provenance {
    commit: Option<String>,
    created_utc: String,
    weights: PathBuf,
    pub(super) weights_blake3: String,
    pub(super) executable_blake3: String,
}

pub(super) fn fingerprint(files: BTreeMap<&str, blake3::Hash>) -> blake3::Hash {
    // Stable across paths and registry reorderings.
    let mut hash = blake3::Hasher::new();
    for (name, digest) in files {
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(digest.as_bytes());
    }
    hash.finalize()
}

impl Provenance {
    fn capture(
        weights: PathBuf,
        files: BTreeMap<&str, blake3::Hash>,
        executable_blake3: String,
    ) -> Self {
        let commit = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
        Self {
            commit,
            created_utc: chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now())
                .to_rfc3339(),
            weights,
            weights_blake3: fingerprint(files).to_hex().to_string(),
            executable_blake3,
        }
    }
}

pub(super) struct Snapshot {
    dir: tempfile::TempDir,
    files: BTreeMap<&'static str, blake3::Hash>,
}

impl Snapshot {
    pub(super) fn new() -> Result<Self> {
        fs::create_dir_all("results/benchmark")?;
        Ok(Self {
            dir: tempfile::tempdir_in("results/benchmark")?,
            files: BTreeMap::new(),
        })
    }

    pub(super) fn add(&mut self, id: EvaluatorId, bytes: &[u8], metadata: &Artifact) -> Result<()> {
        let path = id.weight_path(&self.dir.path().join("weights"));
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path.with_extension("toml"), toml::to_string(metadata)?)?;
        fs::write(path, bytes)?;
        self.files
            .insert(id.name(), blake3::Hash::from_hex(&metadata.hash)?);
        Ok(())
    }

    pub(super) fn save(
        self,
        weights: &Path,
        score: Score,
        mut models: selection::Models,
    ) -> Result<()> {
        let exe = self.dir.path().join("benchmark");
        fs::copy(std::env::current_exe()?, &exe)?;
        let digest = blake3::hash(&fs::read(exe)?).to_hex().to_string();
        for (name, hash) in &self.files {
            models
                .get_mut(*name)
                .context("missing model summary")?
                .weights = Some(hash.to_string());
        }
        let baseline = Baseline {
            score,
            provenance: Provenance::capture(weights.to_owned(), self.files, digest),
            models,
        };
        fs::write(
            self.dir.path().join("baseline.toml"),
            toml::to_string(&baseline)?,
        )?;
        let previous = tempfile::tempdir_in("results/benchmark")?;
        if fs::exists(REPLAY)? {
            fs::rename(REPLAY, previous.path().join("replay"))?;
        }
        fs::rename(self.dir.path(), REPLAY)?;
        println!("Saved {FILE} and replay files");
        Ok(())
    }
}

pub(super) fn compare(
    current: &Score,
    weights: &Path,
    timed: &[(EvalBoard, bool)],
    selected: &selection::Models,
    trace_count: usize,
) -> Result<bool> {
    let Ok(mut old) = toml::from_str::<Baseline>(&fs::read_to_string(FILE)?) else {
        println!("Skipping Elo estimate: incompatible baseline, use --save-baseline to refresh");
        return Ok(false);
    };
    let mut share = 1.;
    if !selected.is_empty() {
        share = current.validation_positions as f64 / old.score.validation_positions as f64;
        if let Err(reason) = old.restrict(selected) {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    }
    // Subsets already checked each selected model in restrict().
    let nats = match current.change(&old.score, selected.is_empty()) {
        Ok(value) => value,
        Err(reason) => {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    };
    let p = &old.provenance;
    println!(
        "Baseline: {} at {}, {} ({})",
        p.commit.as_deref().unwrap_or("unknown commit"),
        p.created_utc,
        p.weights.display(),
        p.weights_blake3
    );
    let time_share = if trace_count > 0 {
        timed.len() as f64 / trace_count as f64
    } else {
        share
    };
    if !selected.is_empty() {
        println!(
            "Projected overall impact assuming unchanged behavior elsewhere ({:.4}% validation, {:.4}% timing)",
            share * 100.,
            time_share * 100.
        );
    }
    // The baseline stores model costs and validation loss. Both timing
    // workers receive the same positions from the current run.
    if current.trace_blake3 != old.score.trace_blake3 {
        let source = if trace_count > 0 {
            "on the current search trace"
        } else {
            "in validation order"
        };
        println!("Timing both builds {source}");
    }
    let delta = timing::paired(weights, timed, p, selected)?;
    current.costs.compare(
        &old.score.costs,
        nats * share,
        delta.scaled(time_share),
        share,
    )?;
    Ok(true)
}

#[test]
fn fingerprint_tracks_file_contents_and_ignores_directory() {
    let capture = |dir: &str, contents: &[u8]| {
        Provenance::capture(
            dir.into(),
            BTreeMap::from([("endgame/KRvKB", blake3::hash(contents))]),
            String::new(),
        )
        .weights_blake3
    };
    let original = capture("weights", b"first");
    assert_eq!(original, capture("results/copy", b"first"));
    assert_ne!(original, capture("weights", b"second"));
}
