//! Resample opening pairs jointly across the control and all perturbations.
use super::{Line, MODELS, Trial, held_out_error, rating};

const DRAWS: usize = 10_000;

pub(super) struct Stats {
    pub lines: [Line; MODELS],
    pub error: [f64; MODELS],
    pub baseline: f64,
}
impl Stats {
    pub fn ranking(&self) -> [usize; MODELS] {
        let mut indices = std::array::from_fn(|i| i);
        indices.sort_by(|&a, &b| self.error[a].total_cmp(&self.error[b]));
        indices
    }
    pub fn compute(trials: &[Trial], ratings: &[f64]) -> Self {
        let lines = std::array::from_fn(|i| {
            let points = trials
                .iter()
                .zip(ratings)
                .map(|(t, &y)| (t.metric(i), y))
                .collect::<Vec<_>>();
            Line::robust(&points)
        });
        let error = std::array::from_fn(|i| held_out_error(trials, ratings, Some(i)));
        let baseline = held_out_error(trials, ratings, None);
        Self {
            lines,
            error,
            baseline,
        }
    }
}

fn resample(trials: &[Trial], rng: &mut fastrand::Rng) -> Vec<f64> {
    let n = trials[0].scores.len();
    let openings: Vec<_> = (0..n).map(|_| rng.usize(0..n)).collect();
    trials
        .iter()
        .map(|t| rating(openings.iter().map(|&i| t.scores[i]).sum(), n))
        .collect()
}

pub(super) struct Bootstrap(Vec<Stats>);

impl Bootstrap {
    pub fn new(trials: &[Trial]) -> Self {
        let mut rng = fastrand::Rng::with_seed(42);
        Self(
            (0..DRAWS)
                .map(|_| {
                    let ratings = resample(trials, &mut rng);
                    Stats::compute(trials, &ratings)
                })
                .collect(),
        )
    }

    pub fn interval(&self, statistic: impl Fn(&Stats) -> f64) -> (f64, f64) {
        let mut draws: Vec<_> = self.0.iter().map(statistic).collect();
        draws.sort_unstable_by(f64::total_cmp);
        (draws[DRAWS / 40], draws[DRAWS - 1 - DRAWS / 40])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resampling_preserves_pairing_across_conditions() {
        let arm = |scores| Trial {
            kind: String::new(),
            level: 0,
            metrics: [0.; 7],
            extra: vec![],
            scores,
        };
        let trials = [arm(vec![0., 0.25, 0.75, 1.]), arm(vec![1., 0.75, 0.25, 0.])];
        let mut rng = fastrand::Rng::with_seed(42);
        let mut varied = false;
        for _ in 0..100 {
            let ratings = resample(&trials, &mut rng);
            varied |= ratings[0] != 0.;
            assert!((ratings[0] + ratings[1]).abs() < 1e-9);
        }
        assert!(varied);
    }
}
