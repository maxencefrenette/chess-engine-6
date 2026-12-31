//! A compact nonlinear scorer for handcrafted chess features. Each material
//! route owns its weights. Both colors use the same tables, viewed from their
//! own side of the board. No state needs updating as search makes moves.
#[cfg(all(feature = "training", feature = "experiment"))]
pub(crate) mod ablation;
mod binary;
mod features;
mod layer;
mod layout;
#[cfg(feature = "training")]
mod train;
#[cfg(feature = "training")]
pub use train::Pretraining;

use crate::{EvalBoard, Evaluator};
use features::Features;
pub(super) use features::Profile;

const WIDTH: usize = 64;
const NARROW_WIDTH: usize = 32;
pub(super) type Activity = Model<WIDTH>;
pub(super) type Narrow = Model<NARROW_WIDTH>;
const HIDDEN: usize = 16;
const COMPACT: usize = 8;
const INPUT_SCALE: i32 = 128;
const WEIGHT_SCALE: i32 = 4096;
const UNITS: f32 = 300.0;
const INITIAL_BASE: [f32; 2] = [1.0, 0.75];

// At most one cache line per feature. Sums, biases and dense weights remain i16.
#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(transparent)]
struct FeatureRow<const W: usize = WIDTH>([i8; W]);

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row<const W: usize = WIDTH>([i16; W]);

// Each evaluator owns a zero-filled anonymous mapping. Only pages touched
// while loading weights need physical storage. Row IDs remain direct offsets.
#[derive(Default)]
struct Rows<const W: usize = WIDTH>(Option<memmap2::MmapMut>);

impl<const W: usize> Rows<W> {
    fn zeroed(len: usize) -> std::io::Result<Self> {
        if len == 0 {
            return Ok(Self::default());
        }
        let bytes = memmap2::MmapMut::map_anon(len * size_of::<FeatureRow<W>>())?;
        Ok(Self(Some(bytes)))
    }

    fn from_rows(rows: impl ExactSizeIterator<Item = FeatureRow<W>>) -> std::io::Result<Self> {
        let mut table = Self::zeroed(rows.len())?;
        for (dst, row) in table.iter_mut().zip(rows) {
            if row.0 != [0; W] {
                *dst = row;
            }
        }
        Ok(table)
    }
}

impl<const W: usize> std::ops::Deref for Rows<W> {
    type Target = [FeatureRow<W>];

    #[inline]
    fn deref(&self) -> &[FeatureRow<W>] {
        self.0.as_deref().map_or(&[], bytemuck::cast_slice)
    }
}

impl<const W: usize> std::ops::DerefMut for Rows<W> {
    fn deref_mut(&mut self) -> &mut [FeatureRow<W>] {
        self.0
            .as_deref_mut()
            .map_or(&mut [], bytemuck::cast_slice_mut)
    }
}

impl<const W: usize> Clone for Rows<W> {
    fn clone(&self) -> Self {
        Self::from_rows(self.iter().copied()).expect("allocating activity rows")
    }
}

// Consecutive inputs share a multiply-add. The two views have W/2
// pairs each, with the moving player's pairs first.
#[derive(Clone)]
#[repr(align(64))]
struct Head<const W: usize, const H: usize> {
    weights: [[[i16; 2]; H]; W],
    bias: [f32; H],
    output: [f32; H],
}

impl<const W: usize, const H: usize> Head<W, H> {
    fn eval(&self, inputs: &[[i16; W]; 2], offset: f32) -> f32 {
        let hidden = layer::apply(inputs, &self.weights);
        layer::readout(&hidden, &self.bias, &self.output, offset)
    }
}

#[derive(Clone)]
enum Readout<const W: usize> {
    Full(Box<Head<W, HIDDEN>>),
    Compact(Box<Head<W, COMPACT>>),
}

#[derive(Clone)]
#[repr(align(128))]
pub(super) struct Model<const W: usize> {
    profile: Profile,
    table: Rows<W>,
    // Precomputed sums of the fixed material features by pawn count.
    material: Box<[Row<W>]>,
    bias: Row<W>,
    cross: Row<W>,
    head: Readout<W>,
    offset: f32,
    // Direct contributions of material balance and the best available capture.
    base: [f32; 2],
}

impl<const W: usize> Model<W> {
    pub(crate) fn new(profile: Profile) -> Self {
        const { assert!(W == WIDTH || W == NARROW_WIDTH) };
        Self {
            profile,
            // An empty table represents all zeros until this route is loaded or trained.
            table: Rows::default(),
            material: Box::default(),
            bias: Row([0; W]),
            cross: Row([0; W]),
            head: Readout::Full(Box::new(Head {
                weights: [[[0; 2]; HIDDEN]; W],
                bias: [0.; HIDDEN],
                output: [0.; HIDDEN],
            })),
            offset: 0.0,
            base: INITIAL_BASE,
        }
    }

    fn projected(&self, features: &Features) -> [[i16; W]; 2] {
        // Validate the mapped slice once, outside the accumulation loop.
        let table: &[FeatureRow<W>] = &self.table;
        #[cfg(any(test, feature = "runtime-weights"))]
        if table.is_empty() {
            return [[0; W]; 2];
        }
        let accumulate = |side: &features::Indices<'_>| {
            let mut sum = self
                .material
                .get(side.material)
                .copied()
                .unwrap_or(Row([0; W]));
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
        layer::inputs(&sums, &self.bias, &self.cross)
    }

    fn residual(&self, features: &Features) -> f32 {
        let inputs = self.projected(features);
        match &self.head {
            Readout::Full(head) => head.eval(&inputs, self.offset),
            Readout::Compact(head) => head.eval(&inputs, self.offset),
        }
    }

    fn score(&self, features: &Features, out: f32) -> i32 {
        let pawns =
            out + features.material as f32 * self.base[0] + features.capture as f32 * self.base[1];
        (pawns * UNITS).round() as i32
    }
}

impl<const W: usize> Evaluator for Model<W> {
    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        let mut features = Features::new(&self.table);
        features.fill(board, white, self.profile);
        self.score(&features, self.residual(&features))
    }

    #[cfg(feature = "training")]
    fn training_parameters(
        &self,
        config: &crate::TrainingConfig,
        positions: usize,
        distill: bool,
    ) -> anyhow::Result<toml::Table> {
        Ok(self.parameters(&config.activity, positions, distill))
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

    #[cfg(feature = "training")]
    fn distill(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
    ) -> anyhow::Result<crate::TrainingLoss> {
        let before = crate::total_error(self, samples, limit)?;
        self.shrink(samples)?;
        let after = crate::total_error(self, samples, limit)?;
        Ok(crate::TrainingLoss { before, after })
    }

    fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        let payload = crate::packed::unpack(bytes)?;
        *self = Self::decode(self.profile, &payload)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn prepare(
        &self,
        path: &std::path::Path,
        route: Option<crate::EvaluatorId>,
    ) -> anyhow::Result<crate::Checkpoint> {
        crate::Checkpoint::prepare(&self.encode_for(route), path)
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
        let Readout::Full(head) = &mut model.head else {
            unreachable!()
        };
        head.weights[0][0][0] = 2 * WEIGHT_SCALE as i16;
        head.weights[WIDTH / 2][0][0] = -2 * WEIGHT_SCALE as i16;
        head.bias[0] = 1.0;
        head.output[0] = 1.0;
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
