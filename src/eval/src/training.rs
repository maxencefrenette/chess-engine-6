//! Batch registration and fitting settings.
use crate::{Evaluator, EvaluatorId, Fit};
use anyhow::{Context, Result, ensure};
use polars_core::prelude::DataFrame;
use rayon::prelude::*;
use serde::Deserialize;
use std::{fs, path::Path};

pub(crate) trait CpuTrainer: Evaluator {
    fn training_parameters(&self, config: &TrainingConfig) -> Result<toml::Table>;
    fn train_cpu(&mut self, samples: &DataFrame, limit: i32, config: &TrainingConfig)
    -> Result<()>;
}

#[derive(Default)]
pub struct TrainingBatch<'a> {
    pub(crate) cpu: Vec<(EvaluatorId, &'a mut dyn CpuTrainer)>,
    pub(crate) routes: Vec<crate::activity::Route<'a>>,
}

impl TrainingBatch<'_> {
    pub fn train_cpu(
        &mut self,
        frame: impl Fn(EvaluatorId) -> Result<DataFrame> + Sync,
        limit: i32,
        config: &TrainingConfig,
        source: &str,
    ) -> Result<Vec<Fit>> {
        self.cpu
            .par_iter_mut()
            .filter_map(|(id, model)| {
                let rows = match frame(*id) {
                    Ok(rows) if rows.height() == 0 => return None,
                    Ok(rows) => rows,
                    Err(error) => return Some(Err(error)),
                };
                Some(Fit::cpu(*id, *model, &rows, source, config, limit))
            })
            .collect()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub(crate) seed: u64,
    stride: Stride,
    pub(crate) cold: Schedule,
    pub(crate) warm: Schedule,
    #[serde(default)]
    recipes: std::collections::BTreeMap<String, Recipe>,
    pub(crate) trees: TreeConfig,
    pub(crate) rook_minor: RookMinorConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    evaluators: Vec<String>,
    stride: Option<std::num::NonZeroUsize>,
    cold: Schedule,
    warm: Schedule,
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
    pub fn cpu_positions(&self, id: EvaluatorId) -> Option<usize> {
        use EvaluatorId::*;
        match id {
            SinglePawn(_) => Some(self.trees.train_positions),
            KRvKB | KRvKN => Some(self.rook_minor.train_positions),
            _ => None,
        }
    }

    fn recipe(&self, id: EvaluatorId) -> Option<(&str, &Recipe)> {
        self.recipes
            .iter()
            .find(|(_, r)| r.evaluators.iter().any(|name| name == id.name()))
            .map(|(name, r)| (name.as_str(), r))
    }

    pub(crate) fn schedule(&self, id: EvaluatorId, cold: bool) -> (&str, Schedule) {
        if let Some((name, r)) = self.recipe(id) {
            (name, if cold { r.cold } else { r.warm })
        } else {
            ("default", if cold { self.cold } else { self.warm })
        }
    }

    pub fn stride(&self, id: EvaluatorId) -> Option<usize> {
        if !id.is_activity() {
            return None;
        }
        if let Some(stride) = self.recipe(id).and_then(|(_, r)| r.stride) {
            return Some(stride.get());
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
        for warm in
            std::iter::once(&mut self.warm).chain(self.recipes.values_mut().map(|r| &mut r.warm))
        {
            warm.rate = rate;
            warm.target_batches = 24;
        }
        self.validate()?;
        Ok(self)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid {}", path.display()))
    }

    fn parse(text: &str) -> Result<Self> {
        let mut table: toml::Table = toml::from_str(text)?;
        // Resolve partial schedules once, before validation and GPU initialization.
        if let Some(mut recipes) = table.remove("recipes") {
            for (name, recipe) in recipes.as_table_mut().context("expected named recipes")? {
                let recipe = recipe.as_table_mut().context("expected a recipe table")?;
                for phase in ["cold", "warm"] {
                    let mut merged = table
                        .get(phase)
                        .and_then(toml::Value::as_table)
                        .context("missing default schedule")?
                        .clone();
                    if let Some(overrides) = recipe.remove(phase) {
                        let toml::Value::Table(overrides) = overrides else {
                            anyhow::bail!("expected recipes.{name}.{phase} table")
                        };
                        merged.extend(overrides);
                    }
                    recipe.insert(phase.into(), toml::Value::Table(merged));
                }
            }
            table.insert("recipes".into(), recipes);
        }
        let config: Self = table.try_into()?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let mut assigned = std::collections::HashSet::new();
        for (name, recipe) in &self.recipes {
            ensure!(
                !name.is_empty() && name != "default" && !recipe.evaluators.is_empty(),
                "invalid recipe {name}"
            );
            for path in &recipe.evaluators {
                ensure!(
                    EvaluatorId::trainable().any(|id| id.is_activity() && id.name() == path),
                    "unknown neural evaluator {path}"
                );
                ensure!(assigned.insert(path), "multiple recipes for {path}");
            }
        }
        for schedule in [self.cold, self.warm]
            .into_iter()
            .chain(self.recipes.values().flat_map(|r| [r.cold, r.warm]))
        {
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
            ensure!(
                [schedule.rate, schedule.dense_multiplier, schedule.epsilon]
                    .into_iter()
                    .all(|x| x.is_finite() && x > 0.),
                "optimizer parameters must be positive and finite"
            );
        }
        ensure!(
            self.trees.learning_rate.is_finite() && self.trees.learning_rate > 0.,
            "tree learning rate must be positive and finite"
        );
        let trees = &self.trees;
        ensure!(
            trees.train_positions > 0
                && self.rook_minor.train_positions > 0
                && trees.split_sample > 0
                && trees.split_regularization > 0
                && trees.leaf_regularization > 0
                && trees.min_bin_samples > 0
                && self.rook_minor.min_cell_samples > 0,
            "sample counts and regularization must be positive"
        );
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test() -> Self {
        Self::test_recipes("").unwrap()
    }

    #[cfg(test)]
    pub(crate) fn test_recipes(recipes: &str) -> Result<Self> {
        let mut defaults: toml::Table = toml::from_str(include_str!("../../../config/train.toml"))?;
        defaults.remove("recipes");
        Self::parse(&format!("{}\n{recipes}", toml::to_string(&defaults)?))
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
    for id in EvaluatorId::trainable() {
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
        .prepare_training(&EvaluatorId::trainable().collect::<Vec<_>>())
        .cpu
        .into_iter()
        .map(|(id, _)| id)
        .collect::<Vec<_>>();
    for id in EvaluatorId::trainable() {
        let expected = match id {
            EvaluatorId::SinglePawn(_) => Some(100),
            EvaluatorId::KRvKB | EvaluatorId::KRvKN => Some(200),
            _ => None,
        };
        assert_eq!(config.cpu_positions(id), expected);
        if expected.is_some() {
            ids.remove(ids.iter().position(|&x| x == id).unwrap());
        }
    }
    assert!(ids.is_empty());
}

#[test]
fn named_recipes_inherit_defaults_and_reject_ambiguous_assignments() {
    let id = EvaluatorId::Activity(crate::ActivityId::Pawns);
    let path = id.name();
    let text = format!(
        r#"
[recipes.quick]
evaluators=["{path}"]
stride=2
cold.batch_size=64
warm.rate=0.001
"#
    );
    let config = TrainingConfig::test_recipes(&text).unwrap();
    assert_eq!(config.stride(id), Some(2));
    assert_eq!(config.schedule(id, true).1.batch_size, 64);
    assert_eq!(config.schedule(id, true).1.rate, config.cold.rate);
    assert_eq!(config.schedule(id, false).1.rate, 0.001);
    assert_eq!(
        config.schedule(id, false).1.batch_size,
        config.warm.batch_size
    );
    for bad in ["cold.rate=-1.0", "warm.typo=1"] {
        assert!(TrainingConfig::test_recipes(&format!("{text}{bad}")).is_err());
    }
    for other in [path, "invalid"] {
        assert!(
            TrainingConfig::test_recipes(&format!("{text}[recipes.other]\nevaluators=[{other:?}]"))
                .is_err()
        );
    }
}
