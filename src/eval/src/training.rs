//! Settings used only while fitting models. Model dimensions belong to the binary format.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub(crate) activity: ActivityConfig,
    pub(crate) pretraining: PretrainingConfig,
    pub(crate) trees: TreeConfig,
    pub(crate) rook_minor: RookMinorConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PretrainingConfig {
    pub cold: Schedule,
    pub warm: Schedule,
    pub groups: Vec<Vec<String>>,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ActivityConfig {
    pub seed: u64,
    pub cold_epochs: usize,
    pub cold_rate: f32,
    pub warm_epochs: usize,
    pub warm_rate: f32,
    pub cold_batches: usize,
    pub warm_batches: usize,
    pub warm_dense_multiplier: f32,
    pub warm_table_epsilon: f32,
    pub warm_min_occurrences: usize,
    pub warm_decay: f32,
    pub min_batch: usize,
    pub max_batch: usize,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TreeConfig {
    pub learning_rate: f64,
    pub split_sample: usize,
    pub split_regularization: u32,
    pub leaf_regularization: u32,
    pub min_bin_samples: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RookMinorConfig {
    pub min_cell_samples: usize,
}

impl ActivityConfig {
    pub(crate) fn schedule(&self, cold: bool, positions: usize) -> (usize, f32, usize) {
        let (epochs, rate, batches) = if cold {
            (self.cold_epochs, self.cold_rate, self.cold_batches)
        } else {
            (self.warm_epochs, self.warm_rate, self.warm_batches)
        };
        (
            epochs,
            rate,
            (positions / batches).clamp(self.min_batch, self.max_batch),
        )
    }
}

impl TrainingConfig {
    #[cfg(feature = "experiment")]
    pub fn finetune(mut self, epochs: usize, rate: f32) -> Result<Self> {
        self.activity.warm_epochs = epochs;
        self.activity.warm_rate = rate;
        self.activity.warm_min_occurrences = 2;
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
        let p = &self.pretraining;
        for schedule in [p.cold, p.warm] {
            ensure!(
                (1..=16384).contains(&schedule.batch_size) && schedule.target_batches > 0,
                "invalid pretraining batch size"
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
        let mut names = std::collections::HashSet::new();
        for group in &p.groups {
            ensure!(
                group.len() > 1 && group.iter().all(|name| names.insert(name)),
                "invalid or duplicate pretraining group member"
            );
        }
        let a = &self.activity;
        ensure!(
            a.min_batch > 0
                && a.max_batch >= a.min_batch
                && a.cold_batches > 0
                && a.warm_batches > 0,
            "invalid activity batch sizes"
        );
        ensure!(
            a.cold_epochs > 0 && a.warm_epochs > 0,
            "epochs must be positive"
        );
        ensure!(
            (0.0..=1.0).contains(&a.warm_decay),
            "warm decay must be between 0 and 1"
        );
        for rate in [
            f64::from(p.cold.rate),
            f64::from(p.cold.dense_multiplier),
            f64::from(p.cold.epsilon),
            f64::from(p.warm.rate),
            f64::from(p.warm.dense_multiplier),
            f64::from(p.warm.epsilon),
            f64::from(a.cold_rate),
            f64::from(a.warm_rate),
            f64::from(a.warm_dense_multiplier),
            f64::from(a.warm_table_epsilon),
            self.trees.learning_rate,
        ] {
            ensure!(
                rate.is_finite() && rate > 0.,
                "optimizer parameters must be positive and finite"
            );
        }
        let p = &self.trees;
        ensure!(
            a.warm_min_occurrences > 0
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
    config.activity.min_batch = 0;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.pretraining.cold.batch_size = 0;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.pretraining.warm.batch_size = 16385;
    assert!(config.validate().is_err());
    let mut config = TrainingConfig::test();
    config.pretraining.cold.target_batches = 0;
    assert!(config.validate().is_err());
}

#[test]
fn invalid_optimizer_settings_fail_before_training() {
    let mut config = TrainingConfig::test();
    config.pretraining.cold.beta1 = 1.;
    assert!(config.validate().is_err());

    let mut config = TrainingConfig::test();
    config.pretraining.warm.beta2 = f32::NAN;
    assert!(config.validate().is_err());

    let mut config = TrainingConfig::test();
    config.pretraining.cold.table_decay = -0.1;
    assert!(config.validate().is_err());
}
