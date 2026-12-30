//! Before updating individual features, fit a scale for the previous network,
//! material and capture coefficients, and an offset on the training rows.
//! Fold the scale into the output weights so search needs no extra layer.
use super::{Dense, frame::Row};
use crate::sample::derivatives;

const RIDGE: f64 = 100.;
const SAMPLE: usize = 12_000;

pub(super) fn fit<'a>(dense: &mut Dense, residual: &[f32], row: impl Fn(usize) -> Row<'a>) {
    let [material, capture] = dense.base.map(f64::from);
    let initial = [1., material, capture, 0.];
    let mut weights = initial;
    let stride = residual.len().div_ceil(SAMPLE).max(1);
    for _ in 0..6 {
        // Augmented Hessian and gradient of WDL cross-entropy.
        let mut system = [[0.; 5]; 4];
        for i in (0..residual.len()).step_by(stride) {
            let r = row(i);
            let x = [residual[i], r.material, r.capture, 1.].map(f64::from);
            let score = x.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>();
            let scale = f64::from(r.scale);
            let (g, h) = derivatives(f64::from(r.target), score * scale, r.wdl_scale);
            let units = scale / 100.;
            for (eq, xi) in system.iter_mut().zip(x) {
                for (coefficient, xj) in eq.iter_mut().zip(x) {
                    *coefficient += xi * xj * h * units * units;
                }
                eq[4] += xi * g * units;
            }
        }
        // Anchor rare routes and absent terms to their incoming coefficients.
        for (i, eq) in system.iter_mut().enumerate() {
            eq[i] += RIDGE;
            eq[4] += RIDGE * (weights[i] - initial[i]);
        }
        let step = solve(system);
        // Limit Newton steps when saturated predictions have little curvature.
        let largest = step.iter().map(|x| x.abs()).fold(0., f64::max);
        let damping = 0.8 / (largest / 0.25).max(1.);
        for (w, change) in weights.iter_mut().zip(step) {
            *w -= damping * change;
        }
    }
    let [factor, material, capture, shift] = weights.map(|w| w as f32);
    for output in &mut dense.output {
        *output *= factor;
    }
    dense.offset = dense.offset * factor + shift;
    dense.base = [material, capture];
}

// The ridge makes the system positive definite even for a single material class.
fn solve(mut system: [[f64; 5]; 4]) -> [f64; 4] {
    for i in 0..4 {
        let pivot = system[i].map(|v| v / system[i][i]);
        for (j, row) in system.iter_mut().enumerate() {
            if i != j {
                let factor = row[i];
                for (v, p) in row.iter_mut().zip(pivot) {
                    *v -= factor * p;
                }
            }
        }
        system[i] = pivot;
    }
    system.map(|eq| eq[4])
}

#[test]
fn calibration_preserves_terms_absent_from_a_route() {
    let mut net = super::Network::zero(0);
    net.dense.base = super::INITIAL_BASE;
    fit(&mut net.dense, &[0.; 500], |_| Row {
        sides: [&[], &[]],
        material: 1.,
        capture: 0.,
        scale: 100.,
        target: 50.,
        wdl_scale: 4.,
    });
    let [material, capture] = net.dense.base;
    assert_eq!(capture, super::INITIAL_BASE[1]);
    assert!((material + net.dense.offset - 0.5).abs() < 0.1);
}
