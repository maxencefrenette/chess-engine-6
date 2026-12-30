//! A compact nonlinear scorer for handcrafted chess features. Each material
//! route owns its weights. Both colors use the same tables, viewed from their
//! own side of the board. No state needs updating as search makes moves.
mod binary;
mod features;
mod layer;
mod layout;
#[cfg(feature = "training")]
mod train;

use crate::{EvalBoard, Evaluator};
use features::Features;
pub(super) use features::Profile;

const WIDTH: usize = 64;
const HIDDEN: usize = 32;
const INPUT_SCALE: i32 = 512;
const WEIGHT_SCALE: i32 = 4096;
const UNITS: f32 = 300.0;
const CAPTURE: f32 = 0.75;

// Keep the two cache lines of each row aligned, even for random contacts.
#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(64))]
struct Row([i16; WIDTH]);

#[derive(Clone)]
pub(super) struct Activity {
    profile: Profile,
    #[cfg(any(test, feature = "runtime-weights", target_endian = "big"))]
    table: Box<[Row]>,
    #[cfg(not(any(test, feature = "runtime-weights", target_endian = "big")))]
    table: &'static [Row],
    bias: Row,
    cross: Row,
    // Consecutive inputs share a multiply-add instruction. The two views
    // have WIDTH / 2 pairs each, with the moving player's pairs first.
    hidden: [[[i16; 2]; HIDDEN]; WIDTH],
    hidden_bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    offset: f32,
}

impl Activity {
    #[cfg(any(test, feature = "runtime-weights"))]
    pub(crate) fn new(profile: Profile) -> Self {
        Self {
            profile,
            // An empty table represents all zeros until this route is loaded or trained.
            table: Box::default(),
            bias: Row([0; WIDTH]),
            cross: Row([0; WIDTH]),
            hidden: [[[0; 2]; HIDDEN]; WIDTH],
            hidden_bias: [0.0; HIDDEN],
            output: [0.0; HIDDEN],
            offset: 0.0,
        }
    }

    fn score(&self, features: &Features) -> i32 {
        #[cfg(any(test, feature = "runtime-weights"))]
        if self.table.is_empty() {
            return ((features.material as f32 + features.capture as f32 * CAPTURE) * UNITS).round()
                as i32;
        }
        let mut sums = [Row([0; WIDTH]); 2];
        for (sum, side) in sums.iter_mut().zip(&features.sides) {
            for &id in side.as_slice() {
                let weights = &self.table[usize::from(id)].0;
                for (x, &w) in sum.0.iter_mut().zip(weights) {
                    *x = x.saturating_add(w);
                }
            }
        }
        // Each channel sees its own activity and a learned contribution from
        // the other side. Pair opposite halves so the two features can differ.
        let inputs = std::array::from_fn(|side| {
            std::array::from_fn(|i| {
                let own = i32::from(sums[side].0[i]);
                let enemy = i32::from(sums[1 - side].0[i ^ (WIDTH / 2)]);
                let common = i32::from(self.bias.0[i]) + own;
                let cross = enemy * i32::from(self.cross.0[i]);
                let scaled = (cross + WEIGHT_SCALE / 2) >> WEIGHT_SCALE.ilog2();
                (common + scaled).clamp(0, INPUT_SCALE) as i16
            })
        });
        let hidden = layer::apply(&inputs, &self.hidden);
        let scale = (INPUT_SCALE * WEIGHT_SCALE) as f32;
        // Keep eight independent partial sums through the readout.
        let mut terms = [0.0; HIDDEN];
        for i in 0..HIDDEN {
            terms[i] = (hidden[i] as f32 / scale + self.hidden_bias[i]).max(0.0) * self.output[i];
        }
        let mut lanes = [0.0; 8];
        for group in terms.as_chunks::<8>().0 {
            for i in 0..8 {
                lanes[i] += group[i];
            }
        }
        let out = lanes.into_iter().fold(self.offset, |a, b| a + b);
        let pawns = out + features.material as f32 + features.capture as f32 * CAPTURE;
        (pawns * UNITS).round() as i32
    }
}

impl Evaluator for Activity {
    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        self.score(&Features::extract(board, white, self.profile))
    }

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::TrainingConfig,
    ) -> anyhow::Result<crate::TrainingLoss> {
        self.fit(samples, limit, &config.activity)
    }

    #[cfg(any(test, feature = "runtime-weights"))]
    fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        *self = Self::decode(self.profile, &crate::packed::unpack(bytes)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn prepare(&self, path: &std::path::Path) -> anyhow::Result<crate::Checkpoint> {
        crate::Checkpoint::prepare(&self.encode(), path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvalState, bitboard::board};

    // Isolate one input so the test does not depend on learned correlations.
    fn bishop_pair() -> Activity {
        let mut model = Activity::new(Profile::Attack);
        model.table = vec![Row([0; WIDTH]); model.profile.rows()].into_boxed_slice();
        model.table[layout::BISHOPS.row(2)].0[0] = INPUT_SCALE as i16;
        model.hidden[0][0][0] = WEIGHT_SCALE as i16;
        model.hidden[WIDTH / 2][0][0] = -WEIGHT_SCALE as i16;
        model.hidden_bias[0] = 1.0;
        model.output[0] = 1.0;
        model.offset = -1.0;
        model
    }

    #[test]
    fn changing_bishop_pair_weights_only_affects_the_selected_route() {
        let mut state = EvalState::empty();
        let early = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R");
        let late = board("4k3/8/8/8/8/8/8/2B1KB2");
        let unchanged = state.eval(&early, true);
        let crate::EvaluatorId::General(id) = late.evaluator_id() else {
            panic!()
        };
        state.general[id as usize] = bishop_pair();
        assert_eq!(state.eval(&early, true), unchanged);
        assert_eq!(state.eval(&late, true), 7 * UNITS as i32);
        assert_eq!(state.eval(&late, false), -7 * UNITS as i32);
    }

    #[test]
    fn bishop_pairs_cancel() {
        let both = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR");
        assert_eq!(bishop_pair().eval(&both, true), 0);
    }
}
