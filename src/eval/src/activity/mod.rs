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
const HIDDEN: usize = 16;
const INPUT_SCALE: i32 = 128;
const WEIGHT_SCALE: i32 = 4096;
const UNITS: f32 = 300.0;
const INITIAL_BASE: [f32; 2] = [1.0, 0.75];

// One cache line per feature. Sums, biases and dense weights remain i16.
#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(64))]
struct FeatureRow([i8; WIDTH]);

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C, align(64))]
struct Row([i16; WIDTH]);

// Each evaluator owns a zero-filled anonymous mapping. Only pages touched
// while loading weights need physical storage. Row IDs remain direct offsets.
#[derive(Default)]
struct Rows(Option<memmap2::MmapMut>);

impl Rows {
    fn zeroed(len: usize) -> std::io::Result<Self> {
        if len == 0 {
            return Ok(Self::default());
        }
        let bytes = memmap2::MmapMut::map_anon(len * size_of::<FeatureRow>())?;
        Ok(Self(Some(bytes)))
    }

    fn from_rows(rows: impl ExactSizeIterator<Item = FeatureRow>) -> std::io::Result<Self> {
        let mut table = Self::zeroed(rows.len())?;
        for (dst, row) in table.iter_mut().zip(rows) {
            if row.0 != [0; WIDTH] {
                *dst = row;
            }
        }
        Ok(table)
    }
}

impl std::ops::Deref for Rows {
    type Target = [FeatureRow];

    #[inline]
    fn deref(&self) -> &[FeatureRow] {
        self.0.as_deref().map_or(&[], bytemuck::cast_slice)
    }
}

impl std::ops::DerefMut for Rows {
    fn deref_mut(&mut self) -> &mut [FeatureRow] {
        self.0
            .as_deref_mut()
            .map_or(&mut [], bytemuck::cast_slice_mut)
    }
}

impl Clone for Rows {
    fn clone(&self) -> Self {
        Self::from_rows(self.iter().copied()).expect("allocating activity rows")
    }
}

#[derive(Clone)]
#[repr(align(128))]
pub(super) struct Activity {
    profile: Profile,
    table: Rows,
    // Precomputed sums of the fixed material features by pawn count.
    material: Box<[Row]>,
    bias: Row,
    cross: Row,
    // Consecutive inputs share a multiply-add instruction. The two views
    // have WIDTH / 2 pairs each, with the moving player's pairs first.
    hidden: [[[i16; 2]; HIDDEN]; WIDTH],
    hidden_bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    offset: f32,
    // Direct contributions of material balance and the best available capture.
    base: [f32; 2],
}

impl Activity {
    pub(crate) fn new(profile: Profile) -> Self {
        Self {
            profile,
            // An empty table represents all zeros until this route is loaded or trained.
            table: Rows::default(),
            material: Box::default(),
            bias: Row([0; WIDTH]),
            cross: Row([0; WIDTH]),
            hidden: [[[0; 2]; HIDDEN]; WIDTH],
            hidden_bias: [0.0; HIDDEN],
            output: [0.0; HIDDEN],
            offset: 0.0,
            base: INITIAL_BASE,
        }
    }

    fn residual(&self, features: &Features) -> f32 {
        // Validate the mapped slice once, outside the accumulation loop.
        let table: &[FeatureRow] = &self.table;
        #[cfg(any(test, feature = "runtime-weights"))]
        if table.is_empty() {
            return 0.;
        }
        let accumulate = |side: &features::Indices<'_>| {
            let mut sum = self
                .material
                .get(side.material)
                .copied()
                .unwrap_or(Row([0; WIDTH]));
            for &id in side.as_slice() {
                let weights = &table[usize::from(id)].0;
                for (x, &w) in sum.0.iter_mut().zip(weights) {
                    *x += i16::from(w);
                }
            }
            sum
        };
        let [us, them] = &features.sides;
        let sums = [accumulate(us), accumulate(them)];
        let inputs = layer::inputs(&sums, &self.bias, &self.cross);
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
        lanes.into_iter().fold(self.offset, |a, b| a + b)
    }

    fn score(&self, features: &Features, out: f32) -> i32 {
        let pawns =
            out + features.material as f32 * self.base[0] + features.capture as f32 * self.base[1];
        (pawns * UNITS).round() as i32
    }
}

impl Evaluator for Activity {
    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        let mut features = Features::new(&self.table);
        features.fill(board, white, self.profile);
        self.score(&features, self.residual(&features))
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

    fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<crate::TrainingMetadata> {
        let (metadata, payload) = crate::packed::unpack(bytes)?;
        *self = Self::decode(self.profile, &payload)?;
        Ok(metadata)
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
        model.table = Rows::zeroed(model.profile.rows()).unwrap();
        model.table[layout::BISHOPS.row(2)].0[0] = (INPUT_SCALE / 2) as i8;
        model.hidden[0][0][0] = 2 * WEIGHT_SCALE as i16;
        model.hidden[WIDTH / 2][0][0] = -2 * WEIGHT_SCALE as i16;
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
