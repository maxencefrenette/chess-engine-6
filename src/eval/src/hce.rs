//! Each material route has its own fitted weights and score calibration.
use crate::{EvalBoard, Evaluator, calibration::Calibration, features::features, weights::Weights};
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Hce {
    pub weights: Weights,
    #[serde(default)]
    pub calibration: Calibration,
}

impl Evaluator for Hce {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let x = features(b, white);
        self.calibration.apply(&x, x.score(self.weights.as_array()))
    }

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &[crate::Sample],
        limit: i32,
    ) -> anyhow::Result<crate::TrainingLoss> {
        self.fit(samples, limit)
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = toml::from_str(&std::fs::read_to_string(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let temp = path.with_extension("toml.tmp");
        std::fs::write(&temp, toml::to_string(self)?)?;
        std::fs::rename(temp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn development_terms_follow_the_side_to_move() {
        let b = crate::bitboard::board("4k3/8/8/1b6/8/8/5P2/1N2K3 w");
        let mut hce = Hce::default();
        hce.weights.undeveloped = -10;
        // Shelter and pressure are measured around the opponent's king.
        hce.weights.shelter = -20;
        hce.weights.king_pressure = 30;
        assert_eq!(hce.eval(&b, true), -10 + 20 - 2 * 30);
        assert_eq!(hce.eval(&b, false), 10 - 20 + 2 * 30);
    }
}
