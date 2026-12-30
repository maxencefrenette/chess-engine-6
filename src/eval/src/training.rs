//! Settings used only while fitting models. Model dimensions belong to the binary format.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub(crate) activity: ActivityConfig,
    pub(crate) pawns: PawnConfig,
    pub(crate) rook_minor: RookMinorConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ActivityConfig {
    pub seed: u64,
    pub cold_epochs: usize,
    pub cold_rate: f32,
    pub warm_epochs: usize,
    pub warm_rate: f32,
    pub batches_per_epoch: usize,
    pub min_batch: usize,
    pub max_batch: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PawnConfig {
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

impl TrainingConfig {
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
        let a = &self.activity;
        ensure!(
            a.min_batch > 0 && a.max_batch >= a.min_batch && a.batches_per_epoch > 0,
            "invalid activity batch sizes"
        );
        ensure!(
            a.cold_epochs > 0 && a.warm_epochs > 0,
            "epochs must be positive"
        );
        for rate in [
            f64::from(a.cold_rate),
            f64::from(a.warm_rate),
            self.pawns.learning_rate,
        ] {
            ensure!(
                rate.is_finite() && rate > 0.,
                "learning rates must be positive and finite"
            );
        }
        let p = &self.pawns;
        ensure!(
            p.split_sample > 0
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
}
