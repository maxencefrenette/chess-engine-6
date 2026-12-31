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
    // Only the latest position count and cumulative time survived the old header.
    Imported {
        training: TrainingMetadata,
    },
    Fit {
        training: TrainingMetadata,
        data: TrainingData,
        parameters: toml::Table,
    },
    Repack,
    Ablation {
        feature: String,
        level: i32,
    },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TrainingData {
    pub source: String,
    /// Ordered inputs and labels, shared across the group for pooled fits.
    pub samples_blake3: String,
    /// Every member receives the same network trained on the entire group.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_positions: Option<u64>,
    #[serde(flatten)]
    pub selection: toml::Table,
}

impl Artifact {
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

    /// Sum fitted rows since tracking began. Imports retain their historical time
    /// but only contain a last-fit row count, so they start at zero tracked rows.
    pub fn training(&self) -> Result<TrainingMetadata> {
        let mut latest = None;
        let mut elapsed = 0u64;
        let mut positions = 0u64;
        for (i, step) in self.history.iter().enumerate() {
            ensure!(
                step.parent_hash.is_some() == (i != 0),
                "missing or unexpected parent"
            );
            if let Some(hash) = &step.parent_hash {
                blake3::Hash::from_hex(hash).context("invalid parent hash")?;
            }
            let training = match &step.action {
                Action::Imported { training } => {
                    ensure!(i == 0, "import must come first");
                    training
                }
                Action::Fit { training, data, .. } => {
                    ensure!(training.warm == (i != 0), "inconsistent warm start");
                    ensure!(!data.source.is_empty(), "missing training source");
                    blake3::Hash::from_hex(&data.samples_blake3)
                        .context("invalid sample fingerprint")?;
                    let fitted = data.group_positions.unwrap_or(training.positions);
                    ensure!(
                        fitted >= training.positions,
                        "group smaller than route contribution"
                    );
                    positions = positions
                        .checked_add(fitted)
                        .context("cumulative training positions overflow")?;
                    training
                }
                Action::Repack | Action::Ablation { .. } => continue,
            };
            elapsed = elapsed
                .checked_add(training.elapsed_ns)
                .context("cumulative training time overflow")?;
            latest = Some(TrainingMetadata {
                elapsed_ns: elapsed,
                positions,
                warm: training.warm,
            });
        }
        latest.context("missing training history")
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

    pub fn from_frame(source: &str, frame: &polars_core::prelude::DataFrame) -> Result<Self> {
        let mut hash = blake3::Hasher::new();
        for sample in crate::samples(frame)? {
            Self::hash_sample(&mut hash, &sample);
        }
        Ok(Self {
            source: source.into(),
            samples_blake3: hash.finalize().to_hex().to_string(),
            group_positions: None,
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

    pub fn repack(self, id: crate::EvaluatorId) -> Self {
        Self::append(Some(self), id, Action::Repack)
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
impl TrainingStep {
    /// Snapshot the effective recipe before fitting can change the model's state.
    pub fn cpu(
        model: &dyn crate::Evaluator,
        frame: &polars_core::prelude::DataFrame,
        source: &str,
        config: &crate::TrainingConfig,
        limit: i32,
        distill: bool,
    ) -> Result<Self> {
        let data = TrainingData::from_frame(source, frame)?;
        let mut parameters = model.training_parameters(config, frame.height(), distill)?;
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

    fn step(targets: &[i32]) -> TrainingStep {
        let frame = test_frame("4k3/8/8/8/8/8/4b3/R3K3 w - - 0 1", targets);
        TrainingStep::cpu(
            &RookMinor::default(),
            &frame,
            "positions",
            &TrainingConfig::test(),
            300,
            false,
        )
        .unwrap()
    }

    #[test]
    fn imported_counts_are_excluded_and_repeat_fits_accumulate() {
        let mut parent = Artifact::append(
            None,
            KRvKB,
            Action::Imported {
                training: TrainingMetadata {
                    warm: true,
                    positions: 921,
                    elapsed_ns: 50,
                },
            },
        );
        assert_eq!(parent.training().unwrap().positions, 0);
        for n in 1..=2 {
            parent.hash = blake3::hash(b"seed").to_string();
            parent = Artifact::fit(Some(parent), KRvKB, step(&[10, 20]), 2, 7);
            let total = parent.training().unwrap();
            assert_eq!(total.positions, 2 * n);
            assert_eq!(total.elapsed_ns, 50 + 7 * n);
        }
    }

    #[test]
    fn each_pooled_checkpoint_counts_the_rows_that_trained_its_network() {
        for contribution in [0, 1, 2] {
            let mut pooled = step(&[10, 20]);
            pooled.data.group_positions = Some(2);
            let mut model = Artifact::fit(None, KRvKB, pooled, contribution, 1);
            model.hash = blake3::hash(b"pooled").to_string();
            let saved = toml::to_string(&model).unwrap();
            let model: Artifact = toml::from_str(&saved).unwrap();
            assert_eq!(model.training().unwrap().positions, 2);
            let tuned = Artifact::fit(Some(model), KRvKB, step(&[30]), 1, 1);
            assert_eq!(tuned.training().unwrap().positions, 3);
        }
    }

    #[test]
    fn inherited_steps_preserve_data_and_costs_through_toml() {
        let mut parent = Artifact::fit(None, KRvKB, step(&[20, 30]), 2, 17);
        parent.hash = blake3::hash(b"old").to_string();
        let hash = parent.hash.clone();
        let mut next = Artifact::fit(Some(parent), KRvKN, step(&[90]), 1, 12);
        next.hash = blake3::hash(b"new").to_string();
        let mut packed = next.repack(KRvKN);
        packed.hash = blake3::hash(b"repacked").to_string();
        let text = toml::to_string(&packed).unwrap();
        let read: Artifact = toml::from_str(&text).unwrap();
        assert_eq!(toml::to_string(&read).unwrap(), text);
        assert_eq!(read.history.len(), 3);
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
