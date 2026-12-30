//! Mini-batch training uses floating-point weights. Only accept the rounded
//! candidate after evaluating the same integer path used in search.
mod frame;

use super::*;
use crate::{TrainingLoss, total_error};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

impl Activity {
    pub(super) fn fit(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::training::ActivityConfig,
    ) -> Result<TrainingLoss> {
        let (data, before) = frame::prepare(self, samples, limit)?;
        if before == 0 {
            return Ok(TrainingLoss {
                before,
                after: before,
            });
        }
        let cold = self.output.iter().all(|&x| x == 0.0);
        let mut rng = Random(config.seed);
        let mut network = Network::from_model(self);
        if cold {
            network.initialize(&mut rng);
        }
        frame::optimize(&mut network, &data, limit, cold, &mut rng, config)?;
        let candidate = network.quantize(self.profile);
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

    fn from_model(model: &Activity) -> Self {
        let input = |x: i16| f32::from(x) / INPUT_SCALE as f32;
        let weight = |x: i16| f32::from(x) / WEIGHT_SCALE as f32;
        let mut net = Self::zero(model.profile.rows());
        for (row, fixed) in net.table.iter_mut().zip(&model.table) {
            *row = fixed.0.map(input);
        }
        net.dense.bias = model.bias.0.map(input);
        net.dense.cross = model.cross.0.map(weight);
        for (i, row) in net.dense.hidden.as_flattened_mut().iter_mut().enumerate() {
            *row = model.hidden[i / 2].map(|pair| weight(pair[i % 2]));
        }
        net.dense.hidden_bias = model.hidden_bias;
        net.dense.output = model.output;
        net.dense.offset = model.offset;
        net
    }

    fn quantize(&self, profile: Profile) -> Activity {
        let input = |x: f32| (x * INPUT_SCALE as f32).round() as i16;
        let weight = |x: f32| (x * WEIGHT_SCALE as f32).round() as i16;
        let hidden = self.dense.hidden.as_flattened();
        Activity {
            profile,
            table: self.table.iter().map(|row| Row(row.map(input))).collect(),
            bias: Row(self.dense.bias.map(input)),
            cross: Row(self.dense.cross.map(weight)),
            hidden: std::array::from_fn(|i| {
                std::array::from_fn(|j| [weight(hidden[2 * i][j]), weight(hidden[2 * i + 1][j])])
            }),
            hidden_bias: self.dense.hidden_bias,
            output: self.dense.output,
            offset: self.dense.offset,
        }
    }

    fn initialize(&mut self, rng: &mut Random) {
        self.table
            .as_flattened_mut()
            .fill_with(|| rng.uniform(0.06));
        self.dense.bias.fill(0.3);
        self.dense.cross.fill_with(|| rng.uniform(0.7));
        self.dense
            .hidden
            .as_flattened_mut()
            .as_flattened_mut()
            .fill_with(|| rng.uniform(1. / (2. * WIDTH as f32).sqrt()));
        self.dense
            .output
            .fill_with(|| rng.uniform(1. / (HIDDEN as f32).sqrt()));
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
        let prediction = (out + row.base) * row.scale;
        // Smooth absolute error near zero. A correctly saturated prediction
        // needs no correction. Keep a small gradient for wrong saturations.
        if row.target.abs() == limit && prediction * row.target >= limit * limit {
            return;
        }
        let error = prediction - row.target;
        let slope = if prediction.abs() > limit * 1.2 {
            0.22
        } else {
            1.0
        };
        let delta = slope * (row.scale / 100.) * error / (error * error + 100.).sqrt();

        let g = &mut grad.dense;
        g.offset += delta;
        for (j, value) in hidden.iter_mut().enumerate() {
            g.output[j] += delta * *value;
            *value = if *value > 0. { delta * h.output[j] } else { 0. };
            g.hidden_bias[j] += *value;
        }
        for (side, terms) in inputs.iter_mut().enumerate() {
            for (i, term) in terms.iter_mut().enumerate() {
                let mut partial = [0.0; 8];
                for (j, &dh) in hidden.iter().enumerate() {
                    partial[j % 8] += h.hidden[side][i][j] * dh;
                    g.hidden[side][i][j] += *term * dh;
                }
                *term = if *term > 0.0 && *term < 1.0 {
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
}

impl Adam {
    fn new(rows: usize, indices: &[u16]) -> Self {
        // Only rows used by this training run can develop momentum. Keep
        // updating them even in batches where their gradient is zero.
        let mut used = vec![false; rows];
        for &id in indices {
            used[id as usize] = true;
        }
        let active: Vec<_> = (0..rows).filter(|&i| used[i]).collect();
        Self {
            first: Network::zero(active.len()),
            second: Network::zero(active.len()),
            active,
            steps: 0,
        }
    }

    fn step(&mut self, net: &mut Network, grad: &mut Network, lr: f32, batch: usize) {
        self.steps += 1;
        let alpha = lr * (1. - 0.99f32.powi(self.steps)).sqrt() / (1. - 0.9f32.powi(self.steps));
        let update = |w: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32]| {
            for (((w, g), m), v) in w.iter_mut().zip(g).zip(m).zip(v) {
                let x = *g / batch as f32;
                *g = 0.;
                *m = 0.9 * *m + 0.1 * x;
                *v = 0.99 * *v + 0.01 * x * x;
                *w -= alpha * *m / (v.sqrt() + 1e-8);
            }
        };
        for (i, &row) in self.active.iter().enumerate() {
            update(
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
            values(&mut net.dense),
            values(&mut grad.dense),
            values(&mut self.first.dense),
            values(&mut self.second.dense),
        );
    }
}

// Reproducible initialization and shuffling without global state.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }

    fn uniform(&mut self, radius: f32) -> f32 {
        (2.0 * self.next() as f32 / u32::MAX as f32 - 1.0) * radius
    }

    fn shuffle(&mut self, ids: &mut [usize]) {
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
    fn sparse_adam_matches_dense_updates_across_batches() {
        let mut sparse = Adam::new(5, &[4, 1, 4]);
        let mut dense = Adam::new(5, &[0, 1, 2, 3, 4]);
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
    fn cold_start_fits_a_search_target_and_warm_start_preserves_zero_loss() {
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
        assert_eq!(
            loss,
            TrainingLoss {
                before: 0,
                after: 0
            }
        );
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
            base: 0.,
            scale: 100.,
            target: 0.,
        };
        net.accumulate(&row, 300., &mut grad);
        let expected = 200.0 / 10100.0f32.sqrt();
        assert!((grad.table[0][0] - expected).abs() < 1e-6);
        assert!((grad.table[1][WIDTH / 2] - expected * 0.5).abs() < 1e-6);
        assert_eq!(grad.table[2], [0.; WIDTH]);
    }

    #[test]
    fn unmodified_weights_survive_training_conversion() {
        let mut net = Network::zero(Profile::Queenless.rows());
        net.initialize(&mut Random(10));
        let model = net.quantize(Profile::Queenless);
        let copied = Network::from_model(&model).quantize(model.profile);
        assert_eq!(model.encode(), copied.encode());
    }
}
