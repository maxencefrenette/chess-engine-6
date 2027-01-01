//! Float training parameters and conversion to the engine's integer representation.
mod gpu;
pub use gpu::GpuFit;

use super::*;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

// TOML stores floats as f64. Keep the shortest decimal that round-trips to
// the actual f32 setting (for example, 0.00065).
fn decimal(value: f32) -> f64 {
    value.to_string().parse().unwrap()
}

const INITIAL_BASE: [f32; 2] = [0.2, 0.1];
const INITIAL_TEMPO: f32 = 0.1;
const INITIAL_BIAS: f32 = 0.3;
const CROSS_RANGE: f32 = 0.7;
const INITIAL_HIDDEN_BIAS: f32 = 0.25;

fn initialization() -> toml::Table {
    toml::toml! {
        initialization = "mirrored"
        initial_table = "zero"
        material = (decimal(INITIAL_BASE[0]))
        capture = (decimal(INITIAL_BASE[1]))
        tempo = (decimal(INITIAL_TEMPO))
        input_bias = (decimal(INITIAL_BIAS))
        cross_range = (decimal(CROSS_RANGE))
        hidden_bias = (decimal(INITIAL_HIDDEN_BIAS))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Zeroable, Pod)]
struct Dense {
    bias: [f32; WIDTH],
    cross: [f32; WIDTH],
    hidden: [[[f32; HIDDEN]; WIDTH]; 2],
    hidden_bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    offset: f32,
    base: [f32; 2],
}

struct Network {
    table: Vec<[f32; WIDTH]>,
    dense: Dense,
}

impl Network {
    fn zero(rows: usize) -> Self {
        Self {
            table: vec![[0.; WIDTH]; rows],
            dense: Dense::zeroed(),
        }
    }

    // Narrow models use the first W/2 channels of each half to preserve side pairing.
    // Padded channels have zero activations and therefore zero gradients.
    fn channel<const W: usize>(i: usize) -> usize {
        i / (W / 2) * (WIDTH / 2) + i % (W / 2)
    }

    fn from_model<const W: usize>(model: &Model<W>) -> Self {
        let input = |x: i16| f32::from(x) / INPUT_SCALE as f32;
        let weight = |x: i16| f32::from(x) / WEIGHT_SCALE as f32;
        let mut net = Self::zero(model.profile.rows());
        for (row, fixed) in net.table.iter_mut().zip(model.table.iter()) {
            for (i, x) in fixed.0.into_iter().enumerate() {
                row[Self::channel::<W>(i)] = input(i16::from(x));
            }
        }
        for i in 0..W {
            let lane = Self::channel::<W>(i);
            net.dense.bias[lane] = input(model.bias.0[i]);
            net.dense.cross[lane] = weight(model.cross.0[i]);
        }
        net.load_head(&model.head);
        net.dense.offset = model.offset;
        net.dense.base = model.base;
        net
    }

    fn load_head<const W: usize>(&mut self, head: &Head<W>) {
        for (side, hidden) in self.dense.hidden.iter_mut().enumerate() {
            for i in 0..W {
                let row = head.weights[(side * W + i) / 2]
                    .map(|p| f32::from(p[i % 2]) / WEIGHT_SCALE as f32);
                hidden[Self::channel::<W>(i)] = row;
            }
        }
        self.dense.hidden_bias = head.bias;
        self.dense.output = head.output;
    }

    fn quantized_head<const W: usize>(&self) -> Box<Head<W>> {
        let weight = |x: f32| (x * WEIGHT_SCALE as f32).round() as i16;
        let hidden = self.dense.hidden.as_flattened();
        Box::new(Head {
            weights: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| weight(hidden[Self::channel::<W>(2 * i + k)][j]))
                })
            }),
            bias: self.dense.hidden_bias,
            output: self.dense.output,
        })
    }

    fn quantize<const W: usize>(&self, profile: Profile) -> Result<Model<W>> {
        let input = |x: f32| (x * INPUT_SCALE as f32).round() as i16;
        let weight = |x: f32| (x * WEIGHT_SCALE as f32).round() as i16;
        let lane = Self::channel::<W>;
        Ok(Model {
            profile,
            table: Rows::from_rows(self.table.iter().map(|row| {
                FeatureRow(std::array::from_fn(|i| {
                    (row[lane(i)] * INPUT_SCALE as f32).round() as i8
                }))
            }))?,
            material: Box::default(),
            bias: Row(std::array::from_fn(|i| input(self.dense.bias[lane(i)]))),
            cross: Row(std::array::from_fn(|i| weight(self.dense.cross[lane(i)]))),
            head: self.quantized_head(),
            offset: self.dense.offset,
            base: self.dense.base,
        })
    }

    #[cfg(test)]
    fn initialize<const W: usize>(&mut self, rng: &mut Random) {
        let lane = Self::channel::<W>;
        for row in &mut self.table {
            for i in 0..W {
                row[lane(i)] = rng.uniform(0.06);
            }
        }
        self.initialize_dense::<W>(rng);
    }

    fn new<const W: usize>(profile: Profile, rng: &mut Random) -> Self {
        let mut net = Self::zero(profile.rows());
        net.initialize_dense::<W>(rng);
        net
    }

    fn initialize_dense<const W: usize>(&mut self, rng: &mut Random) {
        self.dense.base = INITIAL_BASE;
        self.dense.offset = INITIAL_TEMPO;
        self.dense.hidden_bias.fill(INITIAL_HIDDEN_BIAS);
        // Paired units start with opposite outputs under a side swap.
        // Training can then learn the asymmetries of having the move.
        let [us, them] = &mut self.dense.hidden;
        for i in (0..W).map(Self::channel::<W>) {
            self.dense.bias[i] = INITIAL_BIAS;
            self.dense.cross[i] = rng.uniform(CROSS_RANGE);
            us[i].fill_with(|| rng.uniform(1. / (2. * W as f32).sqrt()));
            them[i] = us[i];
            them[i].rotate_left(HIDDEN / 2);
        }
        for i in 0..HIDDEN / 2 {
            let weight = rng.uniform(1. / (HIDDEN as f32).sqrt());
            self.dense.output[i] = weight;
            self.dense.output[i + HIDDEN / 2] = -weight;
        }
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }

    fn uniform(&mut self, radius: f32) -> f32 {
        (2.0 * self.next() as f32 / u32::MAX as f32 - 1.0) * radius
    }

    fn shuffle<T>(&mut self, ids: &mut [T]) {
        for n in (2..=ids.len()).rev() {
            let index = (u64::from(self.next()) * n as u64) >> 32;
            ids.swap(n - 1, index as usize);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swapping_the_initial_views_cancels_everything_except_tempo() {
        let profile = Profile::Attack;
        let mut net = Network::zero(profile.rows());
        net.initialize::<WIDTH>(&mut Random(624));
        let model = net.quantize::<WIDTH>(profile).unwrap();
        let board = crate::bitboard::board("4k3/6p1/1p1q4/4p3/1P6/3Q4/7P/2K5");
        let mut features = Features::new(&model.table);
        features.fill(&board, true, profile);
        let score = model.residual(&features);
        features.sides.swap(0, 1);
        assert!((score + model.residual(&features) - 2. * INITIAL_TEMPO).abs() < 1e-6);
    }

    #[test]
    fn warm_start_restores_signed_rows_and_wider_biases() {
        let profile = Profile::Minors;
        let mut net = Network::zero(profile.rows());
        let scale = INPUT_SCALE as f32;
        net.table[0][..4].copy_from_slice(&[-2., -0.25, 0.5, 2.]);
        net.dense.bias[0] = 2.;

        let model = net.quantize::<WIDTH>(profile).unwrap();
        let row = [
            i8::MIN,
            -(INPUT_SCALE / 4) as i8,
            (INPUT_SCALE / 2) as i8,
            i8::MAX,
        ];
        assert_eq!(model.table[0].0[..4], row);
        let warm = Network::from_model(&model);
        assert_eq!(warm.table[0][..4], row.map(|w| f32::from(w) / scale));
        assert_eq!(warm.dense.bias[0], 2.);
    }

    #[test]
    fn unmodified_weights_survive_training_conversion() {
        fn check<const W: usize>(profile: Profile) {
            let mut net = Network::zero(profile.rows());
            net.initialize::<W>(&mut Random(10));
            let model = net.quantize::<W>(profile).unwrap();
            let loaded = Model::<W>::decode(profile, &model.encode()).unwrap();
            let copied = Network::from_model(&loaded).quantize::<W>(profile).unwrap();
            assert_eq!(model.encode(), copied.encode());
        }
        check::<WIDTH>(Profile::Queenless);
        check::<WIDTH>(Profile::Opening);
        check::<NARROW_WIDTH>(Profile::Pawns);
    }
}
