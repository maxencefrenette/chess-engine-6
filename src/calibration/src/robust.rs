//! Theil–Sen fits for validation metrics and datasets.
use crate::elo;

// One additional draw keeps even a sweep of wins or losses finite.
pub fn rating(sum: f64, pairs: usize) -> f64 {
    elo((2. * sum + 0.5) / (2 * pairs + 1) as f64)
}

#[derive(Debug)]
pub struct Line {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
}

impl Line {
    pub fn robust(points: &[(f64, f64)]) -> Self {
        fn median(mut xs: Vec<f64>) -> f64 {
            if xs.is_empty() {
                return 0.;
            }
            xs.sort_unstable_by(f64::total_cmp);
            (xs[(xs.len() - 1) / 2] + xs[xs.len() / 2]) / 2.
        }
        let mut slopes = Vec::with_capacity(points.len() * points.len() / 2);
        for (i, &(x, y)) in points.iter().enumerate() {
            for &(a, b) in &points[..i] {
                if x != a {
                    slopes.push((y - b) / (x - a));
                }
            }
        }
        let slope = median(slopes);
        let intercept = median(points.iter().map(|&(x, y)| y - slope * x).collect());
        let mean = points.iter().map(|p| p.1).sum::<f64>() / points.len() as f64;
        let total = points.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>();
        let residual = points
            .iter()
            .map(|&(x, y)| (y - slope * x - intercept).powi(2))
            .sum::<f64>();
        let r2 = if total > 0. {
            1. - residual / total
        } else {
            0.
        };
        Self {
            slope,
            intercept,
            r2,
        }
    }

    pub fn predict(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }
}
