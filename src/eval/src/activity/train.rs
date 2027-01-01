//! Mini-batch training uses floating-point weights. Only accept the rounded
//! candidate after evaluating the same integer path used in search.
mod frame;
mod pretrain;
pub use pretrain::Pretraining;
mod shrink;

use super::*;
use crate::{TrainingLoss, total_error};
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

impl<const W: usize> Model<W> {
    fn cold(&self) -> bool {
        let outputs: &[f32] = match &self.head {
            Readout::Full(h) => &h.output,
            Readout::Compact(h) => &h.output,
        };
        outputs.iter().all(|&x| x == 0.)
    }

    pub(super) fn parameters(
        &self,
        config: &crate::training::ActivityConfig,
        positions: usize,
        distill: bool,
    ) -> toml::Table {
        if distill {
            return shrink::parameters();
        }
        let cold = self.cold();
        let (epochs, rate, batch_size) = config.schedule(cold, positions);
        let warm = (!cold).then_some(config);
        let mut parameters = toml::toml! {
            method = "activity"
            format = "ACT5"
            schedule = (if cold { "cold" } else { "warm" })
            seed = (config.seed)
            width = (W)
            hidden = (match self.head { Readout::Full(_) => HIDDEN, Readout::Compact(_) => COMPACT })
            epochs = (epochs)
            rate = (decimal(rate))
            batch_size = (batch_size)
            target_batches = (if cold { config.cold_batches } else { config.warm_batches })
            min_batch = (config.min_batch)
            max_batch = (config.max_batch)
            decay = (if cold {2.} else {decimal(config.warm_decay)})
            dense_multiplier = (warm.map_or(1., |c| decimal(c.warm_dense_multiplier)))
            table_epsilon = (warm.map_or(1e-8, |c| decimal(c.warm_table_epsilon)))
            min_occurrences = (warm.map_or(1, |c| c.warm_min_occurrences))
            beta1 = 0.9
            beta2 = 0.99
            dense_epsilon = 1e-8
        };
        if cold {
            parameters.extend(initialization());
        }
        parameters
    }

    pub(super) fn fit(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::training::ActivityConfig,
    ) -> Result<TrainingLoss> {
        let (data, before) = frame::prepare(self, samples, limit)?;
        if data.height() == 0 {
            return Ok(TrainingLoss {
                before,
                after: before,
            });
        }
        let mut rng = Random(config.seed);
        let cold = self.cold();
        let mut network = if cold {
            Network::new::<W>(self.profile, &mut rng)
        } else {
            Network::from_model(self)
        };
        frame::optimize(&mut network, &data, limit, cold, &mut rng, config)?;
        let candidate = network.quantize(self.profile, matches!(self.head, Readout::Compact(_)))?;
        let after = total_error(&candidate, samples, limit)?;
        if after < before {
            *self = candidate;
        }
        Ok(TrainingLoss {
            before,
            after: before.min(after),
        })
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

#[derive(Clone)]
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

    // CPU and CUDA share one training layout. Narrow models use the first
    // W/2 channels of each half, preserving the opposite-side pairing.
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
        match &model.head {
            Readout::Full(head) => net.load_head(head),
            Readout::Compact(head) => net.load_head(head),
        }
        net.dense.offset = model.offset;
        net.dense.base = model.base;
        net
    }

    fn load_head<const W: usize, const H: usize>(&mut self, head: &Head<W, H>) {
        for (side, hidden) in self.dense.hidden.iter_mut().enumerate() {
            for i in 0..W {
                let row = head.weights[(side * W + i) / 2]
                    .map(|p| f32::from(p[i % 2]) / WEIGHT_SCALE as f32);
                hidden[Self::channel::<W>(i)][..H].copy_from_slice(&row);
            }
        }
        self.dense.hidden_bias[..H].copy_from_slice(&head.bias);
        self.dense.output[..H].copy_from_slice(&head.output);
    }

    fn quantized_head<const W: usize, const H: usize>(&self) -> Box<Head<W, H>> {
        let weight = |x: f32| (x * WEIGHT_SCALE as f32).round() as i16;
        let hidden = self.dense.hidden.as_flattened();
        Box::new(Head {
            weights: std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    std::array::from_fn(|k| weight(hidden[Self::channel::<W>(2 * i + k)][j]))
                })
            }),
            bias: std::array::from_fn(|j| self.dense.hidden_bias[j]),
            output: std::array::from_fn(|j| self.dense.output[j]),
        })
    }

    fn quantize<const W: usize>(&self, profile: Profile, compact: bool) -> Result<Model<W>> {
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
            head: if compact {
                Readout::Compact(self.quantized_head())
            } else {
                Readout::Full(self.quantized_head())
            },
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

    fn active_rows(&mut self, indices: &[u16], minimum: usize) -> Vec<usize> {
        let mut counts = vec![0usize; self.table.len()];
        for &id in indices {
            counts[id as usize] += 1;
        }
        // A specialized model can inherit thousands of rows from its parent
        // that never occur here. Zero rows compress away. Preserve strong
        // weights for rare patterns that a warm-start sample may have missed.
        let mut active = Vec::new();
        for (i, (row, count)) in self.table.iter_mut().zip(counts).enumerate() {
            if count >= minimum {
                active.push(i);
            } else if count == 0 && row.iter().all(|w| w.abs() <= 0.125) {
                row.fill(0.);
            }
        }
        active
    }

    fn accumulate(&self, row: &frame::Row<'_>, limit: f32, grad: &mut Network) {
        let mut sums = [[0.0; WIDTH]; 2];
        for (sum, ids) in sums.iter_mut().zip(row.sides) {
            for &id in ids {
                for (x, w) in sum.iter_mut().zip(&self.table[id as usize]) {
                    *x += w;
                }
            }
        }
        let h = &self.dense;
        let mut inputs = [[0.0; WIDTH]; 2];
        let mut hidden = h.hidden_bias;
        for (side, terms) in inputs.iter_mut().enumerate() {
            for (i, term) in terms.iter_mut().enumerate() {
                let other = sums[1 - side][i ^ (WIDTH / 2)];
                *term = (sums[side][i] + h.bias[i] + other * h.cross[i]).clamp(0., 1.);
                for (value, &w) in hidden.iter_mut().zip(&h.hidden[side][i]) {
                    *value += *term * w;
                }
            }
        }
        let mut out = h.offset;
        for (x, &w) in hidden.iter_mut().zip(&h.output) {
            *x = x.max(0.);
            out += *x * w;
        }
        let prediction = (out + h.base[0] * row.material + h.base[1] * row.capture) * row.scale;
        // Let wrong saturations recover through the clip boundary.
        let (slope, _) = crate::sample::derivatives(
            row.target.into(),
            prediction.clamp(-limit, limit).into(),
            row.wdl_scale,
        );
        let delta = slope as f32 * (row.scale / 100.);
        if delta == 0. {
            return;
        }
        let g = &mut grad.dense;
        g.offset += delta;
        g.base[0] += delta * row.material;
        g.base[1] += delta * row.capture;
        for (j, value) in hidden.iter_mut().enumerate() {
            g.output[j] += delta * *value;
            *value = if *value > 0. { delta * h.output[j] } else { 0. };
            g.hidden_bias[j] += *value;
        }
        for (side, terms) in inputs.iter_mut().enumerate() {
            for (i, term) in terms.iter_mut().enumerate() {
                // A clipped zero contributes neither weights nor input gradients.
                if *term == 0.0 {
                    continue;
                }
                let mut partial = [0.0; 8];
                for (j, &dh) in hidden.iter().enumerate() {
                    partial[j % 8] += h.hidden[side][i][j] * dh;
                    g.hidden[side][i][j] += *term * dh;
                }
                *term = if *term < 1.0 {
                    partial.iter().sum()
                } else {
                    0.0
                };
                g.bias[i] += *term;
                g.cross[i] += *term * sums[1 - side][i ^ (WIDTH / 2)];
            }
        }
        for (side, ids) in row.sides.iter().enumerate() {
            let derivative: [f32; WIDTH] = std::array::from_fn(|i| {
                let j = i ^ (WIDTH / 2);
                inputs[side][i] + inputs[1 - side][j] * h.cross[j]
            });
            for &id in *ids {
                for (x, dx) in grad.table[id as usize].iter_mut().zip(derivative) {
                    *x += dx;
                }
            }
        }
    }
}

struct Adam {
    active: Vec<usize>,
    first: Network,
    second: Network,
    steps: i32,
    dense_multiplier: f32,
    table_epsilon: f32,
}

impl Adam {
    fn new(active: Vec<usize>, warm: Option<&crate::training::ActivityConfig>) -> Self {
        Self {
            first: Network::zero(active.len()),
            second: Network::zero(active.len()),
            active,
            steps: 0,
            dense_multiplier: warm.map_or(1., |c| c.warm_dense_multiplier),
            // A larger epsilon damps updates for rarely observed feature rows.
            table_epsilon: warm.map_or(1e-8, |c| c.warm_table_epsilon),
        }
    }

    fn step(&mut self, net: &mut Network, grad: &mut Network, lr: f32, batch: usize) {
        self.steps += 1;
        let alpha = lr * (1. - 0.99f32.powi(self.steps)).sqrt() / (1. - 0.9f32.powi(self.steps));
        let update = |alpha: f32,
                      epsilon: f32,
                      w: &mut [f32],
                      g: &mut [f32],
                      m: &mut [f32],
                      v: &mut [f32]| {
            for (((w, g), m), v) in w.iter_mut().zip(g).zip(m).zip(v) {
                let x = *g / batch as f32;
                *g = 0.;
                *m = 0.9 * *m + 0.1 * x;
                *v = 0.99 * *v + 0.01 * x * x;
                *w -= alpha * *m / (v.sqrt() + epsilon);
            }
        };
        for (i, &row) in self.active.iter().enumerate() {
            update(
                alpha,
                self.table_epsilon,
                &mut net.table[row],
                &mut grad.table[row],
                &mut self.first.table[i],
                &mut self.second.table[i],
            );
        }
        fn values(h: &mut Dense) -> &mut [f32] {
            bytemuck::cast_slice_mut(std::slice::from_mut(h))
        }
        update(
            alpha * self.dense_multiplier,
            1e-8,
            values(&mut net.dense),
            values(&mut grad.dense),
            values(&mut self.first.dense),
            values(&mut self.second.dense),
        );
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
        let model = net.quantize::<WIDTH>(profile, false).unwrap();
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

        let model = net.quantize::<WIDTH>(profile, false).unwrap();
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
    fn prune_only_unseen_rows_with_small_weights() {
        let mut net = Network::zero(4);
        net.table.fill([0.1; WIDTH]);
        net.table[3][0] = -0.5;
        let indices = [1, 2, 1];
        assert_eq!(net.active_rows(&indices, 2), [1]);
        assert_eq!(net.table[0], [0.; WIDTH]);
        assert_eq!(net.table[2], [0.1; WIDTH]);
        assert_eq!(net.table[3][0], -0.5);
        assert_eq!(net.active_rows(&indices, 1), [1, 2]);
    }

    #[test]
    fn sparse_adam_matches_dense_updates_across_batches() {
        let mut sparse = Adam::new(vec![1, 4], None);
        let mut dense = Adam::new((0..5).collect(), None);
        let mut a = Network::zero(5);
        let mut b = Network::zero(5);
        let mut gradient = Network::zero(5);
        for row in [4, 1, 1, 4] {
            for (optimizer, net) in [(&mut sparse, &mut a), (&mut dense, &mut b)] {
                gradient.table[row][0] = 1.0;
                optimizer.step(net, &mut gradient, 0.001, 1);
            }
            assert_eq!(a.table, b.table);
        }
    }

    #[test]
    fn cold_start_fits_a_search_target_and_warm_start_preserves_matching_scores() {
        let mut model = Activity::new(Profile::Attack);
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b";
        let samples = crate::sample::test_frame(fen, &[50]);
        let before = total_error(&model, &samples, 300).unwrap();
        let loss = model
            .train(&samples, 300, &crate::TrainingConfig::test())
            .unwrap();
        assert_eq!(loss.before, before);
        assert_eq!(loss.after, total_error(&model, &samples, 300).unwrap());
        assert!(loss.after < loss.before);
        let before = model.encode();
        let board = crate::boards(&samples).unwrap().next().unwrap().0;
        let target = crate::sample::to_cp(model.eval(&board, false), 300.);
        let samples = crate::sample::test_frame(fen, &[target]);
        let loss = model
            .train(&samples, 300, &crate::TrainingConfig::test())
            .unwrap();
        assert_eq!(loss.before, loss.after);
        assert_eq!(before, model.encode());
    }

    #[test]
    fn both_sides_contribute_to_the_gradient() {
        let mut net = Network::zero(3);
        net.dense.bias[0] = 0.5;
        net.dense.cross[0] = 0.25;
        net.dense.hidden[0][0][0] = 2.;
        net.dense.output[0] = 1.;
        let mut grad = Network::zero(3);
        let row = frame::Row {
            sides: [&[0], &[1, 1]],
            material: 2.,
            capture: 1.,
            scale: 100.,
            target: 0.,
            wdl_scale: 4.,
        };
        net.accumulate(&row, 300., &mut grad);
        let expected = 2. * crate::sample::derivatives(0., 100., 4.).0 as f32;
        assert!((grad.table[0][0] - expected).abs() < 1e-6);
        assert!((grad.table[1][WIDTH / 2] - expected * 0.5).abs() < 1e-6);
        assert_eq!(grad.table[2], [0.; WIDTH]);
        assert_eq!(grad.dense.base, [expected, expected * 0.5]);
    }

    #[test]
    fn unmodified_weights_survive_training_conversion() {
        fn check<const W: usize>(profile: Profile, compact: bool) {
            let mut net = Network::zero(profile.rows());
            net.initialize::<W>(&mut Random(10));
            let model = net.quantize::<W>(profile, compact).unwrap();
            let loaded = Model::<W>::decode(profile, &model.encode()).unwrap();
            let copied = Network::from_model(&loaded)
                .quantize::<W>(profile, compact)
                .unwrap();
            assert_eq!(model.encode(), copied.encode());
        }
        check::<WIDTH>(Profile::Queenless, false);
        check::<WIDTH>(Profile::Opening, true);
        check::<NARROW_WIDTH>(Profile::Pawns, false);
    }
}
