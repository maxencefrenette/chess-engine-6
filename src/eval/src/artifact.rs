//! A weight file is independently loadable. Its sibling TOML follows it through
//! training and experiments, including when a route inherits another's weights.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingMetadata {
    pub warm: bool,
    /// Per-step route contribution in TOML, cumulative fitted rows in the summary.
    pub positions: u64,
    pub elapsed_ns: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub hash: String,
    history: Vec<Step>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Step {
    evaluator: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_hash: Option<String>,
    #[serde(flatten)]
    action: Action,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Action {
    Fit {
        training: TrainingMetadata,
        data: TrainingData,
        parameters: toml::Table,
    },
    Ablation {
        feature: String,
        level: i32,
    },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TrainingData {
    pub source: String,
    /// Ordered training inputs and labels.
    pub samples_blake3: String,
    #[serde(flatten)]
    pub selection: toml::Table,
}

impl Artifact {
    /// Even an incomplete pair must block overwrites, fallback weights and implicit cold starts.
    pub fn any_file_exists(path: &Path) -> std::io::Result<bool> {
        for file in [path, &path.with_extension("toml")] {
            match file.symlink_metadata() {
                Ok(_) => return Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e),
            }
        }
        Ok(false)
    }

    pub fn read(path: &Path, weights: &[u8]) -> Result<Self> {
        let sidecar = path.with_extension("toml");
        let text = fs::read_to_string(&sidecar)
            .with_context(|| format!("reading {}", sidecar.display()))?;
        let artifact: Self =
            toml::from_str(&text).with_context(|| format!("parsing {}", sidecar.display()))?;
        ensure!(
            artifact.hash == blake3::hash(weights).to_hex().as_str(),
            "weight hash mismatch for {}",
            path.display()
        );
        artifact
            .training()
            .with_context(|| format!("invalid history in {}", sidecar.display()))?;
        Ok(artifact)
    }

    /// Count every fit from initialization.
    pub fn training(&self) -> Result<TrainingMetadata> {
        ensure!(
            self.history
                .first()
                .is_some_and(|s| matches!(s.action, Action::Fit { .. })),
            "weight history must start with a cold fit"
        );
        let mut total = TrainingMetadata {
            warm: false,
            elapsed_ns: 0,
            positions: 0,
        };
        for (i, step) in self.history.iter().enumerate() {
            ensure!(
                step.parent_hash.is_some() == (i != 0),
                "missing or unexpected parent"
            );
            if let Some(hash) = &step.parent_hash {
                blake3::Hash::from_hex(hash).context("invalid parent hash")?;
            }
            let Action::Fit { training, data, .. } = &step.action else {
                continue;
            };
            ensure!(training.warm == (i != 0), "inconsistent warm start");
            ensure!(!data.source.is_empty(), "missing training source");
            blake3::Hash::from_hex(&data.samples_blake3).context("invalid sample fingerprint")?;
            ensure!(training.positions > 0, "empty training step");
            total.warm = training.warm;
            total.positions = total
                .positions
                .checked_add(training.positions)
                .context("cumulative training positions overflow")?;
            total.elapsed_ns = total
                .elapsed_ns
                .checked_add(training.elapsed_ns)
                .context("cumulative training time overflow")?;
        }
        Ok(total)
    }
}

#[cfg(feature = "training")]
pub struct TrainingStep {
    pub data: TrainingData,
    pub parameters: toml::Table,
}

#[cfg(feature = "training")]
impl TrainingData {
    pub(crate) fn hash_sample(hash: &mut blake3::Hasher, sample: &crate::Sample) {
        hash.update(bytemuck::bytes_of(&sample.board))
            .update(&[sample.white_to_move as u8])
            .update(&sample.search_cp.to_le_bytes())
            .update(&sample.units_per_pawn.to_le_bytes());
    }

    fn from_frame(source: &str, frame: &polars_core::prelude::DataFrame) -> Result<Self> {
        let mut hash = blake3::Hasher::new();
        for sample in crate::samples(frame)? {
            Self::hash_sample(&mut hash, &sample);
        }
        Ok(Self {
            source: source.into(),
            samples_blake3: hash.finalize().to_hex().to_string(),
            selection: toml::Table::new(),
        })
    }
}

#[cfg(feature = "training")]
impl Artifact {
    fn append(previous: Option<Self>, id: crate::EvaluatorId, action: Action) -> Self {
        let (parent_hash, mut history) = match previous {
            Some(parent) => (Some(parent.hash), parent.history),
            None => (None, Vec::new()),
        };
        history.push(Step {
            evaluator: id.name().into(),
            parent_hash,
            action,
        });
        Self {
            hash: String::new(),
            history,
        }
    }

    pub fn fit(
        previous: Option<Self>,
        id: crate::EvaluatorId,
        step: TrainingStep,
        positions: u64,
        elapsed_ns: u64,
    ) -> Self {
        let training = TrainingMetadata {
            warm: previous.is_some(),
            positions,
            elapsed_ns,
        };
        Self::append(
            previous,
            id,
            Action::Fit {
                training,
                data: step.data,
                parameters: step.parameters,
            },
        )
    }

    #[cfg(feature = "experiment")]
    pub fn ablate(self, id: crate::EvaluatorId, feature: String, level: i32) -> Self {
        Self::append(Some(self), id, Action::Ablation { feature, level })
    }

    pub fn load(model: &mut dyn crate::Evaluator, path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let artifact = Self::read(path, &bytes)?;
        model
            .load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        Ok(artifact)
    }
}

#[cfg(feature = "training")]
pub struct Fit {
    pub id: crate::EvaluatorId,
    pub positions: u64,
    pub step: TrainingStep,
    /// Relative share of wall time within one batch.
    pub work: u128,
}

#[cfg(feature = "training")]
impl Fit {
    pub(crate) fn cpu(
        id: crate::EvaluatorId,
        model: &mut dyn crate::CpuTrainer,
        frame: &polars_core::prelude::DataFrame,
        source: &str,
        config: &crate::TrainingConfig,
        limit: i32,
    ) -> Result<Self> {
        let timer = std::time::Instant::now();
        let step = TrainingStep::cpu(model, frame, source, config, limit)?;
        model.train_cpu(frame, limit, config)?;
        Ok(Self {
            id,
            positions: frame.height() as u64,
            step,
            work: timer.elapsed().as_nanos(),
        })
    }
}

#[cfg(feature = "training")]
impl TrainingStep {
    /// Snapshot the effective recipe before fitting can change the model's state.
    fn cpu(
        model: &dyn crate::CpuTrainer,
        frame: &polars_core::prelude::DataFrame,
        source: &str,
        config: &crate::TrainingConfig,
        limit: i32,
    ) -> Result<Self> {
        let data = TrainingData::from_frame(source, frame)?;
        let mut parameters = model.training_parameters(config)?;
        parameters.insert("limit_cp".into(), limit.into());
        Ok(Self { data, parameters })
    }
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;
    use crate::{
        EvaluatorId::{KRvKB, KRvKN},
        TrainingConfig,
        rook_minor::RookMinor,
        sample::test_frame,
    };

    #[test]
    fn partial_checkpoints_are_never_treated_as_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        assert!(!Artifact::any_file_exists(&path).unwrap());
        for extension in ["bin", "toml"] {
            let file = path.with_extension(extension);
            fs::write(&file, []).unwrap();
            assert!(Artifact::any_file_exists(&path).unwrap());
            fs::remove_file(file).unwrap();
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("missing", path.with_extension("toml")).unwrap();
            assert!(Artifact::any_file_exists(&path).unwrap());
        }
    }

    fn step(targets: &[i32]) -> TrainingStep {
        let frame = test_frame("4k3/8/8/8/8/8/4b3/R3K3 w - - 0 1", targets);
        TrainingStep::cpu(
            &RookMinor::default(),
            &frame,
            "positions",
            &TrainingConfig::test(),
            300,
        )
        .unwrap()
    }

    #[test]
    fn history_needs_a_cold_fit_and_accumulates_repeated_training() {
        assert!(
            Artifact::fit(None, KRvKB, step(&[]), 0, 1)
                .training()
                .is_err()
        );
        let mut parent = Artifact::fit(None, KRvKB, step(&[10]), 1, 50);
        for n in 1..=2 {
            parent.hash = blake3::hash(b"seed").to_string();
            parent = Artifact::fit(Some(parent), KRvKB, step(&[10, 20]), 2, 7);
            let total = parent.training().unwrap();
            assert_eq!(total.positions, 1 + 2 * n);
            assert_eq!(total.elapsed_ns, 50 + 7 * n);
        }
    }

    #[test]
    fn inherited_steps_preserve_data_and_costs_through_toml() {
        let mut parent = Artifact::fit(None, KRvKB, step(&[20, 30]), 2, 17);
        parent.hash = blake3::hash(b"old").to_string();
        let hash = parent.hash.clone();
        let mut next = Artifact::fit(Some(parent), KRvKN, step(&[90]), 1, 12);
        next.hash = blake3::hash(b"new").to_string();
        let text = toml::to_string(&next).unwrap();
        let read: Artifact = toml::from_str(&text).unwrap();
        assert_eq!(toml::to_string(&read).unwrap(), text);
        assert_eq!(read.history.len(), 2);
        assert_eq!(read.history[0].evaluator, KRvKB.name());
        assert_eq!(read.history[1].evaluator, KRvKN.name());
        assert_eq!(read.history[1].parent_hash.as_ref(), Some(&hash));
        let Action::Fit {
            data, parameters, ..
        } = &read.history[0].action
        else {
            panic!()
        };
        assert_eq!(data.source, "positions");
        assert_eq!(data.samples_blake3, step(&[20, 30]).data.samples_blake3);
        assert_ne!(data.samples_blake3, step(&[20, 31]).data.samples_blake3);
        assert_ne!(data.samples_blake3, step(&[30, 20]).data.samples_blake3);
        assert_eq!(parameters["limit_cp"].as_integer(), Some(300));
        assert_eq!(
            parameters["min_cell_samples"].as_integer(),
            Some(TrainingConfig::test().rook_minor.min_cell_samples as i64)
        );
        assert_eq!(
            read.training().unwrap(),
            TrainingMetadata {
                warm: true,
                positions: 3,
                elapsed_ns: 29
            }
        );
        assert!(
            Artifact::fit(Some(read), KRvKN, step(&[10]), 1, u64::MAX)
                .training()
                .is_err()
        );
    }
}
