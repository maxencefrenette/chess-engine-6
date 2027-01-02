//! A baseline's route indices refer to its own name table. Position order is
//! guarded by the full validation and replay digests, independent of routing.
use super::{
    Costs, Training,
    baseline::{Baseline, REPLAY, fingerprint},
    weight_path,
};
use anyhow::{Context, Result, ensure};
use chess_eval::{Artifact, EvaluatorId};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fs,
    path::Path,
};

#[derive(Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub weights: Option<String>,
}

pub type Names = BTreeSet<String>;

#[derive(Default)]
pub struct Positions {
    // Validation first, followed by the timing and frequency traces.
    pub routes: Vec<u16>,
    pub losses: Vec<f64>,
}

impl Positions {
    pub fn save(&self, dir: &Path) -> Result<String> {
        let mut bytes = bytemuck::cast_slice(&self.losses).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&self.routes));
        fs::write(dir.join("positions.bin"), &bytes)?;
        Ok(blake3::hash(&bytes).to_string())
    }

    pub fn load(old: &Baseline, len: usize) -> Result<Self> {
        let bytes = fs::read(Path::new(REPLAY).join("positions.bin"))?;
        let n = old.score.validation_positions;
        ensure!(
            bytes.len() == 8 * n + 2 * len
                && blake3::hash(&bytes).to_string() == old.positions_blake3,
            "incompatible baseline positions, refresh with --save-baseline"
        );
        let (losses, routes) = bytes.split_at(8 * n);
        Ok(Self {
            losses: losses
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_ne_bytes)
                .collect(),
            routes: routes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_ne_bytes)
                .collect(),
        })
    }
}

impl Baseline {
    pub fn changed(&self, weights: &Path) -> Result<Names> {
        ensure!(
            weights.is_dir(),
            "missing weights directory {}",
            weights.display()
        );
        let previous: BTreeMap<_, _> = self
            .models
            .iter()
            .map(|m| (m.name.as_str(), m.weights.as_deref()))
            .collect();
        let mut names = Names::new();
        for id in EvaluatorId::trainable() {
            let path = weight_path(id, weights)?;
            let artifact = Artifact::read(&path, &fs::read(&path)?)?;
            let saved = id
                .weight_path(&Path::new(REPLAY).join("weights"))
                .with_extension("toml");
            if previous.get(id.name()).copied().flatten() != Some(artifact.hash.as_str())
                || toml::to_string(&artifact)? != fs::read_to_string(saved)?
            {
                names.insert(id.name().to_owned());
            }
        }
        let current: HashSet<_> = EvaluatorId::all().map(|id| id.name()).collect();
        names.extend(
            self.models
                .iter()
                .filter(|m| !current.contains(m.name.as_str()))
                .map(|m| m.name.clone()),
        );
        Ok(names)
    }

    pub fn restrict(&mut self, names: &Names, positions: &Positions) -> Result<()> {
        let mut counts = vec![0; self.models.len()];
        let selected: Vec<_> = self
            .models
            .iter()
            .map(|m| names.contains(&m.name))
            .collect();
        let mut error = 0.;
        for (&id, &loss) in positions.routes.iter().zip(&positions.losses) {
            let i = id as usize;
            if selected[i] {
                counts[i] += 1usize;
                error += loss;
            }
        }
        let count: usize = counts.iter().sum();
        let mut bytes = 0.;
        let mut uncompressed_bytes = 0;
        let mut training = Training::default();
        let mut files = BTreeMap::new();
        for (model, n) in self.models.iter().zip(counts) {
            if names.contains(&model.name)
                && let Some(hash) = &model.weights
            {
                let path = Path::new(REPLAY)
                    .join("weights")
                    .join(format!("{}.bin", model.name));
                let data = fs::read(&path)?;
                files.insert(model.name.as_str(), blake3::Hash::from_hex(hash)?);
                bytes += n as f64 * data.len() as f64;
                uncompressed_bytes += chess_eval::uncompressed_weight_bytes(&data)?;
                training.add(Artifact::read(&path, &data)?.training()?);
            }
        }
        self.provenance.weights_blake3 = fingerprint(files).to_hex().to_string();
        self.models.retain(|m| names.contains(&m.name));
        self.score.validation_positions = count;
        self.score.wdl_nats = error / count.max(1) as f64;
        self.score.costs = Costs {
            weighted_mib: bytes / count.max(1) as f64 / 1048576.,
            uncompressed_bytes,
            training: training.nonempty(),
        };
        Ok(())
    }
}

// Include both sides of every split or merge, transitively. This ensures
// the same boards (and whole checkpoint costs) on both sides.
pub fn expand(
    names: &mut Names,
    changed: bool,
    old: &[Model],
    new: &[&str],
    previous: &[u16],
    current: &[u16],
) -> Result<()> {
    ensure!(
        previous.len() == current.len(),
        "baseline position count changed"
    );
    let mut edges = vec![HashSet::new(); old.len()];
    for (&a, &b) in previous.iter().zip(current) {
        edges
            .get_mut(a as usize)
            .context("invalid baseline route")?
            .insert(b);
    }
    loop {
        let before = names.len();
        for (model, targets) in old.iter().zip(&edges) {
            for &target in targets {
                let a = &model.name;
                let b = new[target as usize];
                if a != b && (changed || names.contains(a) || names.contains(b)) {
                    names.insert(a.clone());
                    names.insert(b.to_owned());
                }
            }
        }
        if names.len() == before || changed {
            return Ok(());
        }
    }
}

#[test]
fn split_merge_and_reordering_use_names_and_equal_position_sets() {
    let old = ["a", "b", "same"].map(|name| Model {
        name: name.into(),
        weights: None,
    });
    let new = ["same", "ab", "a2"];
    for changed in [true, false] {
        let mut names = if changed {
            Names::new()
        } else {
            Names::from(["a2".into()])
        };
        expand(
            &mut names,
            changed,
            &old,
            &new,
            &[0, 0, 1, 2],
            &[1, 2, 1, 0],
        )
        .unwrap();
        assert_eq!(names, Names::from(["a", "b", "ab", "a2"].map(String::from)));
    }
}
