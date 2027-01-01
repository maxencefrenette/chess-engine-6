//! Latency regression on paired game scores. The independent sampling unit
//! is an opening, shared across both colors and all delays that used it.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Arm {
    pub offset: usize,
    pub requested_ns: u32,
    pub extra_ns: f64,
    /// Mean points across both colors, in opening book order.
    pub scores: Vec<f64>,
}

const ELO_SCALE: f64 = 400. / std::f64::consts::LN_10;

pub fn elo(score: f64) -> f64 {
    400. * (score / (1. - score)).log10()
}

pub struct Fit {
    pub intercept: f64,
    pub slope: f64,
    pub openings: usize,
    // Jackknife covariance of the intercept and slope.
    covariance: Option<[f64; 3]>,
}

impl Fit {
    pub fn slope_se(&self) -> Option<f64> {
        self.covariance.map(|[_, _, v]| v.sqrt())
    }

    pub fn predict(&self, ns: f64) -> f64 {
        self.intercept + self.slope * ns
    }

    pub fn prediction_se(&self, ns: f64) -> Option<f64> {
        self.covariance
            .map(|[a, b, c]| (a + 2. * b * ns + c * ns * ns).max(0.).sqrt())
    }
}

// A line in Elo is logistic in expected score. Fit the two coefficients
// directly on points, so a sparse level with zero wins needn't have finite Elo.
fn regression(arms: &[Arm], omit: Option<usize>) -> Option<(f64, f64)> {
    let rows: Vec<_> = arms
        .iter()
        .map(|arm| {
            let mut count = arm.scores.len() as f64;
            let mut sum = arm.scores.iter().sum::<f64>();
            if let Some(i) = omit.and_then(|i| i.checked_sub(arm.offset))
                && let Some(score) = arm.scores.get(i)
            {
                count -= 1.;
                sum -= score;
            }
            (arm.extra_ns, count, sum)
        })
        .collect();

    let (mut a, mut b) = (0., 0.);
    for _ in 0..40 {
        let (mut ga, mut gb) = (0., 0.);
        let (mut aa, mut ab, mut bb) = (0., 0., 0.);
        for &(x, n, points) in &rows {
            let p = 1. / (1. + f64::exp(-a - b * x));
            let residual = points - n * p;
            let w = n * p * (1. - p);
            ga += residual;
            gb += residual * x;
            aa += w;
            ab += w * x;
            bb += w * x * x;
        }
        let det = aa * bb - ab * ab;
        if det <= 0. {
            return None;
        }
        let da = (bb * ga - ab * gb) / det;
        let db = (aa * gb - ab * ga) / det;
        a += da;
        b += db;
        if da.abs() + db.abs() * 1000. < 1e-10 {
            return Some((a * ELO_SCALE, b * ELO_SCALE));
        }
    }
    None
}

pub fn fit(arms: &[Arm]) -> Result<Fit> {
    let mut controls = BTreeSet::new();
    let mut delayed = BTreeSet::new();
    for arm in arms {
        ensure!(
            arm.extra_ns.is_finite()
                && arm.extra_ns >= f64::from(arm.requested_ns)
                && (arm.requested_ns == 0) == (arm.extra_ns == 0.),
            "invalid measured delay"
        );
        ensure!(
            !arm.scores.is_empty() && arm.scores.iter().all(|p| (0.0..=1.0).contains(p)),
            "invalid game scores"
        );
        let end = arm
            .offset
            .checked_add(arm.scores.len())
            .context("invalid opening offset")?;
        let openings = if arm.requested_ns == 0 {
            &mut controls
        } else {
            &mut delayed
        };
        openings.extend(arm.offset..end);
    }
    ensure!(
        controls.len() >= 2 && controls == delayed,
        "every opening needs a control and a delayed pair"
    );
    let (intercept, slope) =
        regression(arms, None).context("cannot fit a finite Elo line to these scores")?;
    let estimates: Option<Vec<_>> = controls
        .iter()
        .map(|&id| regression(arms, Some(id)))
        .collect();
    let covariance = estimates.map(|values| {
        let n = values.len() as f64;
        let a = values.iter().map(|v| v.0).sum::<f64>() / n;
        let b = values.iter().map(|v| v.1).sum::<f64>() / n;
        let mut cov = [0.; 3];
        for (x, y) in values {
            cov[0] += (x - a).powi(2);
            cov[1] += (x - a) * (y - b);
            cov[2] += (y - b).powi(2);
        }
        cov.map(|v| v * (n - 1.) / n)
    });
    Ok(Fit {
        intercept,
        slope,
        openings: controls.len(),
        covariance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm(offset: usize, ns: u32, scores: &[f64]) -> Arm {
        Arm {
            offset,
            requested_ns: ns,
            extra_ns: f64::from(ns),
            scores: scores.to_vec(),
        }
    }

    #[test]
    fn recovers_line_with_intermediate_delays_on_subsets() {
        let score = |ns: f64| 1. / (1. + 10f64.powf((150. + 0.06 * ns) / 400.));
        let arms = [
            arm(10, 0, &[score(0.); 4]),
            arm(10, 800, &[score(800.); 2]),
            arm(10, 2000, &[score(2000.); 4]),
        ];
        let result = fit(&arms).unwrap();
        assert!((result.intercept + 150.).abs() < 1e-8);
        assert!((result.slope + 0.06).abs() < 1e-10);
        assert!(result.slope_se().unwrap() < 1e-10);
        assert!(fit(&arms[..2]).is_err());
    }

    #[test]
    fn matching_openings_in_different_batches_cancel_shared_variation() {
        let a = arm(3, 0, &[0., 0.25, 0.5, 0.75]);
        let result = fit(&[a, arm(5, 800, &[0.5, 0.75]), arm(3, 800, &[0., 0.25])]).unwrap();
        assert_eq!(result.openings, 4);
        assert!(result.slope_se().unwrap() < 1e-10);
        assert!(result.prediction_se(0.).unwrap() > 0.);
    }

    #[test]
    fn two_levels_use_measured_time_and_recover_observed_elo() {
        let control = arm(0, 0, &[0.25, 0.5, 0.25, 0.5]);
        let mut delayed = arm(0, 800, &[0., 0.25, 0.5, 0.25]);
        delayed.extra_ns = 854.;
        let result = fit(&[control, delayed]).unwrap();
        assert!((result.intercept - elo(0.375)).abs() < 1e-8);
        assert!((result.predict(854.) - elo(0.25)).abs() < 1e-8);
        assert!(result.slope_se().unwrap() > 0.);
    }

    #[test]
    fn rejects_separated_scores() {
        assert!(fit(&[arm(0, 0, &[0.5; 4]), arm(0, 800, &[0.; 4])]).is_err());
    }
}
