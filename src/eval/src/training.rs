//! Settings used only while fitting models. Model dimensions belong to the binary format.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub(crate) seed: u64,
    stride: Stride,
    pub(crate) cold: Schedule,
    pub(crate) warm: Schedule,
    pub(crate) trees: TreeConfig,
    pub(crate) rook_minor: RookMinorConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stride {
    openings: std::num::NonZeroUsize,
    middlegame: std::num::NonZeroUsize,
    endgame: std::num::NonZeroUsize,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Schedule {
    pub batch_size: usize,
    pub target_batches: usize,
    pub rate: f32,
    pub dense_multiplier: f32,
    pub epsilon: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub table_decay: f32,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TreeConfig {
    #[serde(skip_serializing)]
    pub train_positions: usize,
    pub learning_rate: f64,
    pub split_sample: usize,
    pub split_regularization: u32,
    pub leaf_regularization: u32,
    pub min_bin_samples: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RookMinorConfig {
    pub train_positions: usize,
    pub min_cell_samples: usize,
}

impl TrainingConfig {
    pub fn cpu_positions(&self, id: crate::EvaluatorId) -> Option<usize> {
        use crate::EvaluatorId::*;
        match id {
            SinglePawn(_) => Some(self.trees.train_positions),
            KRvKB | KRvKN => Some(self.rook_minor.train_positions),
            _ => None,
        }
    }

    pub fn stride(&self, id: crate::EvaluatorId) -> Option<usize> {
        if !id.is_activity() {
            return None;
        }
        let stride = &self.stride;
        let value = match id.name().split('/').next() {
            Some("openings") => stride.openings,
            Some("middlegame") => stride.middlegame,
            Some("endgame") => stride.endgame,
            _ => unreachable!("unknown phase for {}", id.name()),
        };
        Some(value.get())
    }

    #[cfg(feature = "experiment")]
    pub fn finetune(mut self, rate: f32) -> Result<Self> {
        self.warm.rate = rate;
        self.warm.target_batches = 24;
        self.validate()?;
        Ok(self)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let config: Self = toml::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let p = self;
        for schedule in [p.cold, p.warm] {
            ensure!(
                (1..=16384).contains(&schedule.batch_size) && schedule.target_batches > 0,
                "invalid activity batch size"
            );
            ensure!(
                (0.0..1.0).contains(&schedule.beta1) && (0.0..1.0).contains(&schedule.beta2),
                "Adam betas must be in [0, 1)"
            );
            ensure!(
                (0.0..=1.0).contains(&schedule.table_decay),
                "table decay must be in [0, 1]"
            );
        }
        for rate in [
            f64::from(p.cold.rate),
            f64::from(p.cold.dense_multiplier),
            f64::from(p.cold.epsilon),
            f64::from(p.warm.rate),
            f64::from(p.warm.dense_multiplier),
            f64::from(p.warm.epsilon),
            self.trees.learning_rate,
        ] {
            ensure!(
                rate.is_finite() && rate > 0.,
                "optimizer parameters must be positive and finite"
            );
        }
        let p = &self.trees;
        ensure!(
            self.trees.train_positions > 0
                && self.rook_minor.train_positions > 0
                && p.split_sample > 0
                && p.split_regularization > 0
                && p.leaf_regularization > 0
                && p.min_bin_samples > 0
                && self.rook_minor.min_cell_samples > 0,
            "sample counts and regularization must be positive"
        );
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test() -> Self {
        Self::parse(include_str!("../../../config/train.toml")).unwrap()
    }
}

#[test]
fn invalid_batch_sizes_fail_before_training() {
    let mut config = TrainingConfig::test();
    config.trees.train_positions = 0;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.cold.batch_size = 0;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.warm.batch_size = 16385;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.cold.target_batches = 0;
    assert!(config.validate().is_err());
}

#[test]
fn invalid_optimizer_settings_fail_before_training() {
    let mut config = TrainingConfig::test();
    config.cold.beta1 = 1.;
    assert!(config.validate().is_err());

    let mut config = TrainingConfig::test();
    config.warm.beta2 = f32::NAN;
    assert!(config.validate().is_err());

    let mut config = TrainingConfig::test();
    config.cold.table_decay = -0.1;
    assert!(config.validate().is_err());
}

#[test]
fn sampling_uses_the_phase_of_each_neural_model() {
    let mut config = TrainingConfig::test();
    config.stride = Stride {
        openings: std::num::NonZeroUsize::new(2).unwrap(),
        middlegame: std::num::NonZeroUsize::new(3).unwrap(),
        endgame: std::num::NonZeroUsize::new(5).unwrap(),
    };
    for id in crate::EvaluatorId::trainable() {
        let expected = if !id.is_activity() {
            None
        } else if id.name().starts_with("openings/") {
            Some(2)
        } else if id.name().starts_with("middlegame/") {
            Some(3)
        } else {
            Some(5)
        };
        assert_eq!(config.stride(id), expected);
    }
}

#[test]
fn cpu_recipes_have_separate_sample_counts() {
    let mut config = TrainingConfig::test();
    config.trees.train_positions = 100;
    config.rook_minor.train_positions = 200;
    let mut state = crate::EvalState::for_training();
    let mut ids = state
        .prepare_training(&crate::EvaluatorId::trainable().collect::<Vec<_>>())
        .cpu
        .into_iter()
        .map(|(id, _)| id)
        .collect::<Vec<_>>();
    for id in crate::EvaluatorId::trainable() {
        let expected = match id {
            crate::EvaluatorId::SinglePawn(_) => Some(100),
            crate::EvaluatorId::KRvKB | crate::EvaluatorId::KRvKN => Some(200),
            _ => None,
        };
        assert_eq!(config.cpu_positions(id), expected);
        if expected.is_some() {
            ids.remove(ids.iter().position(|&x| x == id).unwrap());
        }
    }
    assert!(ids.is_empty());
}
