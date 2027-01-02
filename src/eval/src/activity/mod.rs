//! A compact nonlinear scorer for handcrafted chess features. Each material
//! route owns its weights. Both colors use the same tables, viewed from their
//! own side of the board. No state needs updating as search makes moves.
#[derive(Clone)]
#[allow(dead_code)] // Shapes are selected by the registry, including during experiments.
pub(crate) enum Instance {
    W32H4(Model<32, 4>),
    W32H8(Model<32, 8>),
    W64H4(Model<64, 4>),
    W64H8(Model<64, 8>),
    W64H16(Model<64, 16>),
    W128H16(Model<128, 16>),
}

macro_rules! with_model {
    ($instance:expr, $m:ident => $body:expr) => {
        match $instance {
            Instance::W32H4($m) => $body,
            Instance::W32H8($m) => $body,
            Instance::W64H4($m) => $body,
            Instance::W64H8($m) => $body,
            Instance::W64H16($m) => $body,
            Instance::W128H16($m) => $body,
        }
    };
}

#[cfg(all(feature = "training", feature = "experiment"))]
pub(crate) mod ablation;
mod binary;
mod features;
mod layer;
mod layout;
#[cfg(feature = "training")]
mod train;
#[cfg(feature = "training")]
pub(crate) use train::gpu::Route;

use crate::{EvalBoard, Evaluator};
use features::Features;
pub(super) use features::Profile;

const WIDTH: usize = 64;

#[cfg(test)]
pub(super) type Activity = Model<WIDTH, 8>;
#[cfg(all(test, feature = "training"))]
pub(super) type Narrow = Model<32, 8>;
const INPUT_SCALE: i32 = 256;
const WEIGHT_SCALE: i32 = 4096;
const UNITS: f32 = 300.0;
const HIDDEN_SLOPE: f32 = 0.1;
const CENTER_GAIN: f32 = 2.0;
const CENTER_LIMIT: f32 = 0.4;

// Expand small advantages and cap the correction at 0.4 pawns.
fn to_units(pawns: f32) -> i32 {
    let extra = (CENTER_GAIN * pawns).clamp(-CENTER_LIMIT, CENTER_LIMIT);
    ((pawns + extra) * UNITS).round() as i32
}

// Sums, biases and dense weights remain i16.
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

// One contiguous dot product per hidden unit, with the moving side first.
#[derive(Clone)]
#[repr(align(64))]
struct Head<const W: usize, const H: usize> {
    input_bias: Row<W>,
    cross: Row<W>,
    weights: [[[i16; W]; 2]; H],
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
pub(super) struct Model<const W: usize, const H: usize> {
    profile: Profile,
    table: Rows<W>,
    // Precomputed sums of the fixed material features by pawn count.
    material: Box<[Row<W>]>,
    head: Box<Head<W, H>>,
    offset: f32,
    // Direct contributions of material balance and the best available capture.
    base: [f32; 2],
}

impl<const W: usize, const H: usize> Model<W, H> {
    pub(crate) fn new(profile: Profile) -> Self {
        Self {
            profile,
            // An empty table represents all zeros until this route is loaded or trained.
            table: Rows::default(),
            material: Box::default(),
            head: Box::new(Head {
                input_bias: Row([0; W]),
                cross: Row([0; W]),
                weights: [[[0; W]; 2]; H],
                bias: [0.; H],
                output: [0.; H],
            }),
            offset: 0.0,
            base: [1., 0.75],
        }
    }

    fn projected(&self, features: &Features) -> [[i16; W]; 2] {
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
        layer::inputs(&sums, &self.head.input_bias, &self.head.cross)
    }

    fn residual(&self, features: &Features) -> f32 {
        let inputs = self.projected(features);
        self.head.eval(&inputs, self.offset)
    }

    fn score(&self, features: &Features, out: f32) -> i32 {
        let pawns =
            out + features.material as f32 * self.base[0] + features.capture as f32 * self.base[1];
        to_units(pawns)
    }

    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        let mut features = Features::new(&self.table);
        features.fill(board, white, self.profile);
        self.score(&features, self.residual(&features))
    }

    fn load_payload(&mut self, payload: &[u8]) -> anyhow::Result<()> {
        *self = Self::decode(self.profile, payload)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    pub(crate) fn prepare_checkpoint(
        &self,
        path: &std::path::Path,
        route: crate::EvaluatorId,
    ) -> anyhow::Result<crate::Checkpoint> {
        crate::Checkpoint::prepare(&self.encode_for(Some(route)), path)
    }
}

impl Evaluator for Instance {
    #[cfg(feature = "training")]
    fn prepare_training<'a>(
        &'a mut self,
        id: crate::EvaluatorId,
        batch: &mut crate::TrainingBatch<'a>,
    ) {
        batch.add(id, self);
    }

    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        with_model!(self, m => m.eval(board, white))
    }

    fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        let payload = crate::packed::unpack(bytes)?;
        with_model!(self, m => m.load_payload(&payload))
    }

    #[cfg(feature = "training")]
    fn prepare_checkpoint(
        &self,
        path: &std::path::Path,
        route: crate::EvaluatorId,
    ) -> anyhow::Result<crate::Checkpoint> {
        with_model!(self, m => m.prepare_checkpoint(path, route))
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
        for other in 0..4 {
            model.table[layout::BISHOP_COLORS.row(3 * 4 + other)].0[0] = (-INPUT_SCALE / 4) as i8;
        }
        let head = &mut model.head;
        head.weights[0][0][0] = 4 * WEIGHT_SCALE as i16;
        head.weights[0][1][0] = -4 * WEIGHT_SCALE as i16;
        head.bias[0] = 1.0;
        head.output[0] = 4.0;
        model.offset = -4.0;
        model
    }

    #[test]
    fn changing_bishop_pair_weights_only_affects_the_selected_route() {
        let mut state = EvalState::empty();
        let early = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R");
        let late = board("4k3/8/8/8/8/8/8/2B1KB2");
        let unchanged = state.eval(&early, true);
        let crate::EvaluatorId::Activity(id) = late.evaluator_id() else {
            panic!()
        };
        state.activity[id as usize] = Instance::W64H8(bishop_pair());
        assert_eq!(state.eval(&early, true), unchanged);
        assert_eq!(state.eval(&late, true), to_units(7.));
        assert_eq!(state.eval(&late, false), to_units(-7.));
    }

    #[test]
    fn score_is_symmetric_and_linear_past_the_knee() {
        for (pawns, score) in [(0., 0), (0.1, 90), (0.2, 180), (1.0, 420), (2.0, 720)] {
            assert_eq!(to_units(pawns), score);
            assert_eq!(to_units(-pawns), -score);
        }
    }

    #[test]
    fn bishop_pairs_cancel() {
        let both = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR");
        assert_eq!(bishop_pair().eval(&both, true), 0);
    }
}
