//! Fit seven ReLUs and an affine term to the original readout and search labels.
//! The feature table, quantized inputs and material contributions stay fixed.
use super::*;

const AFFINE: usize = COMPACT - 1;
const BIAS: usize = WIDTH * 2;
const INPUTS: usize = BIAS + 1;
const TARGET: usize = INPUTS + HIDDEN;
const COLUMNS: usize = TARGET + 1 + TARGET;
type Equation = [f64; COLUMNS];
type Coefficients = [f32; INPUTS];

const ITERATIONS: usize = 20;
const MOMENTUM: f32 = 0.65;
const RATE: f32 = 0.24;
const RIDGE: f64 = 0.001;
const RIDGE_SCALE: f64 = 30.;
const MIN_WEIGHT: f64 = 0.02;
const LABEL_MIX: f64 = 0.15;
const PRIOR_COUNT: usize = 256;
const DAMPING: f64 = 0.3;
const MAX_STEP: f64 = 0.3;

pub(super) fn parameters() -> toml::Table {
    toml::toml! {
        method = "distill"
        hidden = (COMPACT)
        iterations = (ITERATIONS)
        momentum = (decimal(MOMENTUM))
        rate = (decimal(RATE))
        ridge = (RIDGE)
        ridge_scale = (RIDGE_SCALE)
        min_weight = (MIN_WEIGHT)
        label_mix = (LABEL_MIX)
        prior_count = (PRIOR_COUNT)
        damping = (DAMPING)
        max_step = (MAX_STEP)
    }
}

struct Example {
    x: Coefficients,
    target: f32,
    weight: f32,
}

// The first seven neurons are ReLUs scaled to unit output magnitude.
// The eighth is affine and is shifted above zero only at quantization.
fn refine(
    data: &[Example],
    inverse: &[[f64; INPUTS]],
    mut basis: [Coefficients; COMPACT],
    signs: [f32; COMPACT],
) -> [Coefficients; COMPACT] {
    let dot = |a: &Coefficients, b: &Coefficients| {
        let mut partial = [0f32; COMPACT];
        for i in 0..BIAS {
            partial[i % COMPACT] += a[i] * b[i];
        }
        partial.into_iter().sum::<f32>() + a[BIAS] * b[BIAS]
    };
    // ReLU(x) = (x + |x|) / 2. Move the linear half into the
    // affine unit so a neuron can also learn from its inactive side.
    let (affine, gates) = basis.split_last_mut().unwrap();
    for (gate, sign) in gates.iter_mut().zip(signs) {
        for (v, w) in gate.iter_mut().zip(&mut *affine) {
            *v *= 0.5;
            *w += *v * sign;
        }
    }
    let mut update = [[0.; INPUTS]; COMPACT];
    let mut best = basis;
    let mut best_loss = f64::MAX;
    for _ in 0..ITERATIONS {
        let mut grad = [[0f32; INPUTS]; COMPACT];
        let mut loss = 0.;
        for ex in data {
            let mut direction = signs;
            let mut value = dot(&basis[AFFINE], &ex.x);
            for i in 0..AFFINE {
                let term = dot(&basis[i], &ex.x);
                direction[i] *= 1f32.copysign(term);
                value += term.abs() * signs[i];
            }
            let err = ex.target - value;
            loss += f64::from(ex.weight * err * err);
            for i in 0..COMPACT {
                let d = err * ex.weight * direction[i];
                for (g, &x) in grad[i].iter_mut().zip(&ex.x) {
                    *g += d * x;
                }
            }
        }
        if loss < best_loss {
            best_loss = loss;
            best = basis;
        }
        // Apply the inverse input covariance to each neuron's gradient.
        for i in 0..COMPACT {
            for (j, equation) in inverse.iter().enumerate() {
                let d: f64 = equation
                    .iter()
                    .zip(grad[i])
                    .map(|(&a, b)| a * f64::from(b))
                    .sum();
                update[i][j] = update[i][j] * MOMENTUM + RATE * d as f32;
                basis[i][j] += update[i][j];
            }
        }
    }
    // Undo the change of basis before quantization.
    let (affine, gates) = best.split_last_mut().unwrap();
    for (gate, sign) in gates.iter_mut().zip(signs) {
        for (v, w) in gate.iter_mut().zip(&mut *affine) {
            *w -= *v * sign;
            *v *= 2.;
        }
    }
    best
}

// Ridge regression on the projected inputs, intercept and selected ReLUs.
// The right-hand side at TARGET holds the teacher's response.
fn solve(gram: &mut [Equation], samples: usize) -> ([usize; AFFINE], Vec<[f64; INPUTS]>) {
    for i in 0..gram.len() {
        let (above, rows) = gram.split_at_mut(i);
        let row = &mut rows[0];
        row[i] += RIDGE * (1.0 + samples as f64 / RIDGE_SCALE);
        for (value, other) in row.iter_mut().zip(above) {
            *value = other[i];
        }
    }
    // Augment the equations with an identity matrix to recover the
    // inverse covariance when the affine columns have been eliminated.
    for i in 0..TARGET {
        gram[i][TARGET + 1 + i] = 1.;
    }
    let mut inverse = Vec::new();
    for i in 0..TARGET {
        let pivot = gram[i].map(|x| x / gram[i][i]);
        for (j, r) in gram.iter_mut().enumerate().take(TARGET) {
            if j != i {
                let x = r[i];
                for (v, &y) in r.iter_mut().zip(&pivot) {
                    *v -= x * y;
                }
            }
        }
        gram[i] = pivot;
        if i + 1 == INPUTS {
            inverse = gram[..INPUTS]
                .iter()
                .map(|row| std::array::from_fn(|j| row[TARGET + 1 + j]))
                .collect();
        }
    }
    // Removing one hidden unit increases the squared error by its
    // coefficient squared divided by its diagonal in the inverse Gram
    // matrix. Eliminate the cheapest one and refit the others in place.
    let mut live = [true; TARGET];
    for _ in AFFINE..HIDDEN {
        let cost = |j: usize| gram[j][TARGET].powi(2) / gram[j][TARGET + 1 + j];
        let j = (INPUTS..TARGET)
            .filter(|&i| live[i])
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap();
        live[j] = false;
        let pivot = gram[j];
        for (row, keep) in gram.iter_mut().zip(live) {
            if keep {
                let ratio = row[TARGET + 1 + j] / pivot[TARGET + 1 + j];
                for (x, y) in row[TARGET..].iter_mut().zip(&pivot[TARGET..]) {
                    *x -= ratio * y;
                }
            }
        }
    }
    let mut keep = (0..HIDDEN).filter(|&j| live[INPUTS + j]);
    (std::array::from_fn(|_| keep.next().unwrap()), inverse)
}

impl<const W: usize> Model<W> {
    pub(in crate::activity) fn shrink(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
    ) -> Result<()> {
        let Readout::Full(source) = &self.head else {
            anyhow::bail!("this evaluator already has a compact readout")
        };
        anyhow::ensure!(
            !self.table.is_empty() && samples.height() > 0,
            "distillation requires weights and training positions"
        );
        // Trust the original model more when a route has few training examples.
        let mix = LABEL_MIX * samples.height() as f64 / (samples.height() + PRIOR_COUNT) as f64;
        let mut gram = vec![[0.0f64; COLUMNS]; TARGET];
        let mut examples = Vec::with_capacity(samples.height());
        let mut features = Features::new(&self.table);
        for s in crate::samples(samples)? {
            features.fill(&s.board, s.white_to_move, self.profile);
            let inputs = self.projected(&features);
            let h = layer::apply(&inputs, &source.weights);
            let mut row = [0.0f64; TARGET + 1];
            for (v, &x) in row.iter_mut().zip(inputs.as_flattened()) {
                *v = f64::from(x) / INPUT_SCALE as f64;
            }
            row[BIAS] = 1.;
            for i in 0..HIDDEN {
                row[INPUTS + i] = (f64::from(h[i]) / (WEIGHT_SCALE * INPUT_SCALE) as f64
                    + source.bias[i] as f64)
                    .max(0.);
                row[TARGET] += row[INPUTS + i] * source.output[i] as f64;
            }
            let prediction = self.score(&features, row[TARGET] as f32 + self.offset);
            let cp = 100. * f64::from(prediction) / s.units_per_pawn;
            // One damped Newton step on the mixture of teacher and search WDL.
            // Convert the step from pawns back to the network's output scale.
            let scale = s.wdl_scale();
            let teacher = crate::sample::derivatives(cp, cp, scale).1.max(MIN_WEIGHT);
            let target = f64::from(s.search_cp.clamp(-limit, limit));
            let clipped = cp.clamp(-f64::from(limit), f64::from(limit));
            let (grad, curvature) = crate::sample::derivatives(target, clipped, scale);
            let weight = (1. - mix) * teacher + mix * (curvature + DAMPING);
            let step = mix * grad / weight * s.units_per_pawn / f64::from(UNITS);
            row[TARGET] -= step.clamp(-MAX_STEP, MAX_STEP);
            examples.push(Example {
                x: std::array::from_fn(|i| row[i] as f32),
                target: row[TARGET] as f32,
                weight: weight as f32,
            });
            for (i, r) in gram.iter_mut().take(TARGET).enumerate() {
                let x = row[i] * weight;
                if x != 0.0 {
                    for (v, &y) in r[i..=TARGET].iter_mut().zip(&row[i..=TARGET]) {
                        *v += x * y;
                    }
                }
            }
        }
        let (keep, inverse) = solve(&mut gram, examples.len());
        let mut basis = [[0f32; INPUTS]; COMPACT];
        let mut signs = [1.; COMPACT];
        for (j, &i) in keep.iter().enumerate() {
            let out = gram[INPUTS + i][TARGET] as f32;
            signs[j] = out.signum();
            for (k, weight) in basis[j][..2 * W].iter_mut().enumerate() {
                *weight =
                    f32::from(source.weights[k / 2][i][k % 2]) / WEIGHT_SCALE as f32 * out.abs();
            }
            basis[j][BIAS] = source.bias[i] * out.abs();
        }
        basis[AFFINE] = std::array::from_fn(|i| gram[i][TARGET] as f32);
        let terms = refine(&examples, &inverse, basis, signs);
        self.set_compact(&terms, signs);
        Ok(())
    }

    fn set_compact(&mut self, terms: &[Coefficients; COMPACT], signs: [f32; COMPACT]) {
        let mut head = Box::new(Head {
            weights: [[[0; 2]; COMPACT]; W],
            bias: [0.; COMPACT],
            output: [0.; COMPACT],
        });
        for (j, row) in terms.iter().enumerate() {
            // Use the signed 16-bit range with some room for future updates.
            let scale = row[..2 * W]
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.001, f32::max)
                / 7.8;
            head.output[j] = signs[j] * scale;
            head.bias[j] = row[BIAS] / scale;
            if j == AFFINE {
                head.bias[j] = 0.;
                self.offset += row[BIAS];
            }
            for (i, &v) in row[..2 * W].iter().enumerate() {
                let w = (v / scale * WEIGHT_SCALE as f32).round() as i16;
                head.weights[i / 2][j][i % 2] = w;
                if j == AFFINE {
                    // Inputs are in [0,1]. Offset every negative contribution
                    // so the last ReLU stays linear, then undo the shift below.
                    head.bias[j] -= f32::from(w.min(0)) / WEIGHT_SCALE as f32;
                }
            }
        }
        self.offset -= head.bias[AFFINE] * head.output[AFFINE];
        self.head = Readout::Compact(head);
    }
}

#[test]
fn search_labels_adjust_a_neutral_teacher_within_the_step_limit() {
    let profile = Profile::Pawns;
    let net = Network::zero(profile.rows());
    let fit = |score| {
        let mut model = net.quantize::<NARROW_WIDTH>(profile, false).unwrap();
        let samples = crate::sample::test_frame("3k4/7p/P7/8/8/8/8/K7 w", &[score; 512]);
        let (board, white) = crate::boards(&samples).unwrap().next().unwrap();
        model.distill(&samples, 300).unwrap();
        model.eval(&board, white)
    };
    let bound = (MAX_STEP * f64::from(UNITS)).round() as i32;
    assert!((1..=bound).contains(&fit(300)));
    assert!((-bound..0).contains(&fit(-300)));
    assert_eq!(fit(0), 0);
}

#[test]
fn distilled_readout_survives_reloading_and_additional_training() {
    let profile = Profile::Pawns;
    let mut net = Network::zero(profile.rows());
    net.initialize::<NARROW_WIDTH>(&mut Random(233));
    let mut model = net.quantize::<NARROW_WIDTH>(profile, false).unwrap();
    let samples = crate::sample::test_frame("3k4/7p/P7/8/8/8/8/K7 w", &[12, 16, 20]);
    let (board, white) = crate::boards(&samples).unwrap().next().unwrap();
    let before = model.eval(&board, white);
    let size = model.encode().len();
    model.distill(&samples, 300).unwrap();
    let bytes = model.encode();
    assert!(bytes.len() < size);
    let mut compact = Model::<NARROW_WIDTH>::decode(profile, &bytes).unwrap();
    assert!(compact.eval(&board, white).abs_diff(before) <= 1);
    assert!(compact.distill(&samples, 300).is_err());
    compact
        .train(&samples, 300, &crate::TrainingConfig::test())
        .unwrap();
    assert!(matches!(compact.head, Readout::Compact(_)));
}
