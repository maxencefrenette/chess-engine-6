//! Each material route has its own fitted weights and score calibration.
use crate::{
    EvalBoard, Evaluator,
    calibration::Calibration,
    features::{EXPERTS, Features, extract},
    tables::Tables,
    weights::Weights,
};

#[derive(Clone, Default)]
pub(super) struct Hce {
    pub tables: Box<Tables>,
    pub experts: Box<[Expert; EXPERTS]>,
}

#[derive(Clone, Default)]
#[repr(align(32))]
pub(super) struct Expert {
    pub weights: Weights,
    pub calibration: Calibration,
}

impl Hce {
    #[inline(always)]
    pub(super) fn score(&self, x: &Features) -> i32 {
        self.experts[x.expert].score(x)
    }
}

impl Expert {
    #[inline(always)]
    pub(super) fn score(&self, x: &Features) -> i32 {
        self.calibration
            .apply(x.net, x.pawns, x.score(self.weights.as_array()))
    }
}

impl Evaluator for Hce {
    fn eval(&self, b: &EvalBoard, white: bool) -> i32 {
        let (x, pst) = extract(b, white, &self.tables.squares);
        self.score(&x) + pst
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
        *self = Self::decode(&std::fs::read(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let temp = path.with_extension("bin.tmp");
        std::fs::write(&temp, self.encode())?;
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
        for expert in hce.experts.iter_mut() {
            expert.weights.undeveloped = -10;
            // Shelter and pressure are measured around the opponent's king.
            expert.weights.shelter = -20;
            expert.weights.king_pressure = 30;
        }
        assert_eq!(hce.eval(&b, true), -10 + 20 - 2 * 30);
        assert_eq!(hce.eval(&b, false), 10 - 20 + 2 * 30);
    }
}
