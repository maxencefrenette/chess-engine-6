use anyhow::{Result, ensure};

/// One perturbation level, with paired scores in the same opening order as the control.
pub struct Arm {
    pub delta: f64,
    pub scores: Vec<f64>,
}

pub fn elo(score: f64) -> f64 {
    400. * (score / (1. - score)).log10()
}

fn mean(scores: &[f64], omit: Option<usize>) -> f64 {
    let sum: f64 = scores.iter().sum();
    match omit {
        Some(i) => (sum - scores[i]) / (scores.len() - 1) as f64,
        None => sum / scores.len() as f64,
    }
}

// Fit the change in Elo through the origin. Only one input varies per
// match, so the two columns of the linear fit can be solved separately.
fn slope(control: &[f64], arms: &[Arm], omit: Option<usize>) -> f64 {
    let base = elo(mean(control, omit));
    let mut xy = 0.;
    let mut xx = 0.;
    for arm in arms {
        xy += arm.delta * (elo(mean(&arm.scores, omit)) - base);
        xx += arm.delta * arm.delta;
    }
    xy / xx
}

pub struct Fit {
    pub slope: f64,
    pub standard_error: Option<f64>,
}

/// Fit one independent variable, leaving out whole opening pairs for the standard error.
pub fn fit(control: &[f64], arms: &[Arm]) -> Result<Fit> {
    ensure!(
        control.len() >= 2 && !arms.is_empty(),
        "need at least two opening pairs and a perturbation"
    );
    ensure!(
        arms.iter().all(|arm| arm.scores.len() == control.len()),
        "unmatched opening counts"
    );
    let value = slope(control, arms, None);
    ensure!(
        value.is_finite(),
        "cannot estimate Elo slope from a score of 0% or 100% or a zero input change"
    );
    // Leave out both colors of the same opening across all arms at once.
    let estimates: Vec<_> = (0..control.len())
        .map(|i| slope(control, arms, Some(i)))
        .collect();
    let center = mean(&estimates, None);
    let n = estimates.len() as f64;
    let se = ((n - 1.) / n * estimates.iter().map(|v| (v - center).powi(2)).sum::<f64>()).sqrt();
    Ok(Fit {
        slope: value,
        standard_error: se.is_finite().then_some(se),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slopes_are_relative_to_the_same_control() {
        let control = [0.25, 0.75, 0.5, 0.5];
        let arms = [Arm {
            delta: 2.,
            scores: vec![0.25, 0.25, 0.25, 0.25],
        }];
        assert!((slope(&control, &arms, None) + 95.42425).abs() < 0.0001);
        assert!(slope(&control, &arms, Some(0)) < slope(&control, &arms, Some(1)));
    }

    #[test]
    fn two_levels_recover_a_known_elo_cost() {
        let score = |elo: f64| 1. / (1. + 10f64.powf(-elo / 400.));
        let control = [score(25.); 3];
        let arms = [800., 2000.].map(|delta| Arm {
            delta,
            scores: vec![score(25. - 0.06 * delta); 3],
        });
        let result = fit(&control, &arms).unwrap();
        assert!((result.slope + 0.06).abs() < 1e-10);
        assert!(result.standard_error.unwrap() < 1e-10);
        assert!(fit(&control[..2], &arms).is_err());
        assert!(fit(&[1.; 3], &arms).is_err());
    }
}
