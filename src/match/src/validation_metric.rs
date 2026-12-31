//! Which test-set errors predict playing strength across different perturbations?
use crate::{
    Experiment,
    experiment::{SWEEP, TestSample},
    fit,
};
use anyhow::{Context, Result, ensure};
use chess_calibration::elo;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs};

mod bootstrap;
mod plot;

const DATA: &str = "charts/validation-metric.toml";
const SVG: &str = "charts/validation-metric.svg";
pub(super) const WDL: usize = 4;
pub(super) const METRICS: [(&str, &str); 7] = [
    ("Clipped MAE", "cp"),
    ("Clipped RMSE", "cp"),
    ("Huber loss", "cp"),
    ("Sigmoid MAE", "%"),
    ("WDL cross-entropy", "nats"),
    ("Sign disagreement", "%"),
    ("Pairwise ordering error", "%"),
];

// Equal weight to the two strongest pilot predictors in Elo units.
// The pilot slopes were -8.48 Elo/cp and -641 Elo/nat.
pub(super) fn fixed_score(metrics: &[f64; 7]) -> f64 {
    metrics[1] + 75. * metrics[WDL]
}

const FIXED: usize = METRICS.len();
const MODELS: usize = FIXED + 1;

fn metric(i: usize) -> (&'static str, &'static str) {
    match i {
        FIXED => ("Fixed blend", "RMSE + 75 × WDL"),
        _ => METRICS[i],
    }
}

pub(super) fn scale(i: usize) -> f64 {
    if i < METRICS.len() && METRICS[i].1 == "%" {
        100.
    } else {
        1.
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Setup {
    pairs: usize,
    offset: usize,
    #[serde(flatten)]
    sample: TestSample,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    kind: String,
    level: u32,
    metrics: [f64; 7],
    scores: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    extra: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
struct ValidationMetricExperiment {
    book: String,
    conditions: String,
    #[serde(flatten)]
    setup: Setup,
    trials: Vec<Trial>,
}

fn label(id: Experiment) -> &'static str {
    if id == Experiment::Control {
        "control"
    } else {
        id.kind()
    }
}

impl ValidationMetricExperiment {
    fn collect(dirs: &[String]) -> Result<Self> {
        let prefix = std::env::var("PAIRS")
            .ok()
            .map(|s| s.parse())
            .transpose()
            .context("invalid PAIRS")?;
        let (conditions, batches) = fit::read(dirs)?;
        let levels = Experiment::levels("validation-metric", &[])?;
        let mut groups: BTreeMap<_, _> = batches.into_iter().map(|b| (b.experiment, b)).collect();
        ensure!(
            groups.len() == dirs.len() && groups.len() == levels.len(),
            "expected one match per experiment condition"
        );
        let control = groups
            .get(&Experiment::Control)
            .context("missing control")?;
        for group in groups.values() {
            let n = prefix.unwrap_or(group.run.pairs);
            ensure!(
                n <= group.run.pairs
                    && (group.run.pairs == n || group.run.pairs == control.run.pairs),
                "invalid opening prefix or unmatched extra openings"
            );
        }
        let mut setup = None;
        let mut trials = Vec::new();
        for id in levels {
            let group = groups
                .remove(&id)
                .with_context(|| format!("missing {id:?}"))?;
            let run = group.run;
            let current = Setup {
                offset: run.offset,
                pairs: prefix.unwrap_or(run.pairs),
                sample: run.measurement.sample.context("missing test sample")?,
            };
            ensure!(
                setup.as_ref().is_none_or(|s| *s == current),
                "different test sample or settings for {id:?}"
            );
            let mut games = group.fens.into_iter().zip(group.scores);
            let scores: BTreeMap<_, _> = games.by_ref().take(current.pairs).collect();
            let extra: BTreeMap<_, _> = games.collect();
            ensure!(
                scores.len() + extra.len() == run.pairs
                    && extra.keys().all(|f| !scores.contains_key(f)),
                "duplicate opening"
            );
            setup = Some(current);
            trials.push(Trial {
                kind: label(id).into(),
                level: run.noise,
                metrics: run
                    .measurement
                    .metrics
                    .context("missing validation metrics")?,
                extra: extra.into_values().collect(),
                scores: scores.into_values().collect(),
            });
        }
        let setup = setup.context("empty validation metric experiment")?;
        Ok(Self {
            book: crate::BOOK.into(),
            conditions,
            setup,
            trials,
        })
    }

    fn validate(&self) -> Result<()> {
        let expected = Experiment::levels("validation-metric", &[])?;
        ensure!(
            self.trials.len() == expected.len(),
            "expected the full validation metric experiment"
        );
        ensure!(
            self.setup.sample.test_positions > 0
                && self.setup.sample.ranking_pairs > 0
                && self.setup.pairs >= 2,
            "empty validation metric experiment"
        );
        let extra = self
            .trials
            .iter()
            .find(|t| t.kind == "control")
            .context("missing control")?
            .extra
            .len();
        for id in expected {
            let kind = label(id);
            let trial = self
                .trials
                .iter()
                .find(|t| t.kind == kind && t.level == id.values().0)
                .with_context(|| format!("missing {id:?}"))?;
            ensure!(
                trial.metrics.iter().all(|v| v.is_finite() && *v >= 0.),
                "invalid metrics for {id:?}"
            );
            ensure!(
                trial.scores.len() == self.setup.pairs
                    && (trial.extra.is_empty() || trial.extra.len() == extra)
                    && trial
                        .scores
                        .iter()
                        .chain(&trial.extra)
                        .all(|s| [0., 0.25, 0.5, 0.75, 1.].contains(s)),
                "invalid paired scores for {id:?}"
            );
        }
        Ok(())
    }
}

impl Trial {
    fn metric(&self, i: usize) -> f64 {
        if i == FIXED {
            fixed_score(&self.metrics)
        } else {
            self.metrics[i]
        }
    }

    fn rating(&self) -> f64 {
        rating(self.scores.iter().sum(), self.scores.len())
    }
}

// One additional draw keeps even a sweep of wins or losses finite.
fn rating(sum: f64, pairs: usize) -> f64 {
    elo((2. * sum + 0.5) / (2 * pairs + 1) as f64)
}

#[derive(Debug)]
struct Line {
    slope: f64,
    intercept: f64,
    r2: f64,
}

impl Line {
    fn robust(points: &[(f64, f64)]) -> Self {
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

    fn predict(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }
}

// Leave both levels out together. The unperturbed engine is always available.
fn held_out_error(trials: &[Trial], ratings: &[f64], metric: Option<usize>) -> f64 {
    let x = |t: &Trial| metric.map_or(0., |m| t.metric(m));
    let mut error = 0.;
    let mut train = Vec::with_capacity(trials.len());
    for (kind, _) in SWEEP {
        train.clear();
        for (t, &y) in trials.iter().zip(ratings) {
            if t.kind != kind {
                train.push((x(t), y));
            }
        }
        let line = Line::robust(&train);
        for (t, &y) in trials.iter().zip(ratings) {
            if t.kind == kind {
                error += (line.predict(x(t)) - y).powi(2);
            }
        }
    }
    (error / (trials.len() - 1) as f64).sqrt()
}

#[cfg(feature = "calibration")]
pub fn report_estimate(sample: &TestSample, wdl_nats: f64) -> Result<()> {
    if !std::path::Path::new(DATA).is_file() {
        return Ok(());
    }
    let experiment: ValidationMetricExperiment = toml::from_str(&fs::read_to_string(DATA)?)?;
    experiment.validate()?;
    if experiment.setup.sample != *sample {
        println!(
            "Skipping the Elo estimate because the test sample differs from the validation metric experiment."
        );
        return Ok(());
    }
    let control = experiment
        .trials
        .iter()
        .find(|t| t.kind == "control")
        .context("missing control")?;
    let change = wdl_nats - control.metric(WDL);
    let (delta, _) = chess_calibration::Calibration::load()?.contributions(change, 0.);
    let delta = if delta.abs() < 0.005 { 0. } else { delta };
    println!("WDL accuracy estimate: {delta:+.2} Elo vs experiment control");
    Ok(())
}

pub fn report(dirs: &[String]) -> Result<()> {
    let experiment: ValidationMetricExperiment = if dirs.is_empty() {
        toml::from_str(&fs::read_to_string(DATA)?)?
    } else {
        ValidationMetricExperiment::collect(dirs)?
    };
    experiment.validate()?;
    let chart = plot::render(&experiment, &fit::recorded_clock(&experiment.conditions)?);
    fs::create_dir_all("charts")?;
    if !dirs.is_empty() {
        let header = format!(
            "# Metrics in order: {}\n# Scores by opening (sorted FEN), averaged across both colors.\n",
            METRICS.map(|(name, _)| name).join(", ")
        );
        fs::write(DATA, header + &toml::to_string(&experiment)?)?;
    }
    fs::write(SVG, chart)?;
    println!("Saved {SVG}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_fit_has_a_free_intercept_and_handles_constant_inputs() {
        let line = Line::robust(&[(10., 5.), (20., -15.), (30., -35.)]);
        assert_eq!(line.r2, 1.);
        assert_eq!(line.predict(0.), 25.);
        assert_eq!(line.slope, -2.);
        let mean = Line::robust(&[(0., 3.), (0., 7.)]);
        assert_eq!(mean.r2, 0.);
        assert_eq!(mean.predict(100.), 5.);
    }

    #[test]
    fn theil_sen_handles_extreme_responses_and_tied_inputs() {
        let line = Line::robust(&[(0., 2.), (1., 1.), (2., 0.), (3., -1.), (3., 500.)]);
        assert_eq!(line.slope, -1.);
        assert_eq!(line.intercept, 2.);
        assert_eq!(
            Line::robust(&[(0., 3.), (0., 1.), (0., 100.)]).intercept,
            3.
        );
    }

    #[test]
    fn both_levels_of_a_family_are_held_out() {
        let trials = Experiment::levels("validation-metric", &[])
            .unwrap()
            .into_iter()
            .map(|id| {
                let rare = id.kind() == "rare";
                Trial {
                    kind: label(id).into(),
                    level: id.values().0,
                    metrics: [f64::from(rare); 7],
                    extra: vec![],
                    scores: vec![if rare { 1. } else { 0.5 }; 2],
                }
            })
            .collect::<Vec<_>>();
        // Only rare noise changes this metric. Its fold must fall back to
        // the median of the remaining conditions, all at 0 Elo.
        let expected = elo(0.9) / 7_f64.sqrt();
        let ratings = trials.iter().map(Trial::rating).collect::<Vec<_>>();
        assert!((held_out_error(&trials, &ratings, Some(0)) - expected).abs() < 1e-9);
        assert!((held_out_error(&trials, &ratings, None) - expected).abs() < 1e-9);
    }
}
