//! A full baseline keeps enough detail to compare any subset without rescoring it.
use super::{
    Costs, Summary, Total, Training,
    baseline::{Baseline, FILE, REPLAY, fingerprint},
    weight_path,
};
use anyhow::{Context, Result, ensure};
use chess_dataset::Targets;
use chess_eval::Artifact;
use chess_eval::EvaluatorId;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Default, Serialize, Deserialize)]
pub struct Model {
    pub weights: Option<String>,
    pub sample: String,
    pub count: usize,
    pub error: f64,
}

pub type Models = BTreeMap<String, Model>;

pub fn changed(weights: &Path) -> Result<Option<Targets>> {
    let old: Baseline =
        toml::from_str(&fs::read_to_string(FILE).context("run benchmark --save-baseline first")?)
            .context("refresh with --save-baseline first")?;
    ensure!(
        weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    ensure!(
        EvaluatorId::all().count() == old.models.len()
            && EvaluatorId::all().all(|id| old.models.contains_key(id.name())),
        "evaluator registry changed, run a full comparison"
    );
    let mut ids = vec![];
    for id in EvaluatorId::trainable() {
        let path = weight_path(id, weights)?;
        let artifact = Artifact::read(&path, &fs::read(&path)?)?;
        let saved = id
            .weight_path(&Path::new(REPLAY).join("weights"))
            .with_extension("toml");

        if old.models[id.name()].weights.as_deref() != Some(&artifact.hash)
            || toml::to_string(&artifact)? != fs::read_to_string(saved)?
        {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        println!("No weight files changed since the baseline.");
        return Ok(None);
    }
    println!(
        "Changed checkpoints: {}",
        ids.iter()
            .map(|id| id.name())
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(Some(Targets::exact(ids)))
}

pub fn summary(targets: &Targets, rows: &[Summary], hashes: Vec<blake3::Hasher>) -> Models {
    EvaluatorId::all()
        .zip(rows)
        .zip(hashes)
        .filter(|((id, _), _)| targets.matches(*id))
        .map(|((id, row), hash)| {
            let Total { count, error } = row.validation;
            (
                id.name().to_owned(),
                Model {
                    sample: hash.finalize().to_hex().to_string(),
                    count,
                    error,
                    weights: None,
                },
            )
        })
        .collect()
}

impl Baseline {
    // Narrow the saved score and worker fingerprint to the exact selected names.
    pub fn restrict(&mut self, selected: &Models) -> Result<()> {
        let mut count = 0;
        let mut error = 0.;
        let mut bytes = 0.;
        let mut uncompressed_bytes = 0;
        let mut training = Training::default();
        let mut files = BTreeMap::new();
        for (name, model) in selected {
            let entry = self
                .models
                .get(name)
                .with_context(|| format!("new evaluator {name}, run a full comparison"))?;
            ensure!(
                entry.sample == model.sample && entry.count == model.count,
                "validation positions changed for {name}, run a full comparison"
            );
            count += entry.count;
            error += entry.error;
            if let Some(hash) = &entry.weights {
                let path = Path::new(REPLAY)
                    .join("weights")
                    .join(format!("{name}.bin"));
                let data = fs::read(&path)?;
                files.insert(name.as_str(), blake3::Hash::from_hex(hash)?);
                bytes += entry.count as f64 * data.len() as f64;
                uncompressed_bytes += chess_eval::uncompressed_weight_bytes(&data)?;
                training.add(Artifact::read(&path, &data)?.training()?);
            }
        }
        ensure!(count > 0, "no selected validation positions");
        self.provenance.weights_blake3 = fingerprint(files).to_hex().to_string();
        self.score.validation_positions = count;
        self.score.wdl_nats = error / count as f64;
        self.score.costs = Costs {
            weighted_mib: bytes / count as f64 / 1048576.,
            uncompressed_bytes,
            training: training.nonempty(),
        };
        Ok(())
    }
}
