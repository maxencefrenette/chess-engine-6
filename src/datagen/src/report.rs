//! WDL predicts *changes* in strength. Estimate a robust slope on other
//! model families, then use the matched control as zero in each game block.
use crate::experiment::{ResultRow, Study};
use anyhow::Result;
use chess_calibration::{Line, rating};
use std::fs;

mod plot;

const DATA: &str = "charts/validation-dataset.toml";

fn ratings(rows: &[ResultRow], openings: &[usize]) -> Vec<f64> {
    let elo = |r: &ResultRow| {
        let total = r
            .scores
            .chunks_exact(openings.len())
            .map(|block| openings.iter().map(|&i| block[i]).sum::<f64>())
            .sum();
        rating(total, r.scores.len())
    };
    let control = elo(&rows[0]);
    rows.iter().map(|r| elo(r) - control).collect()
}

fn deltas(rows: &[ResultRow], column: usize, small: bool) -> Vec<f64> {
    let value = |t: &ResultRow| {
        if small {
            t.small[column]
        } else {
            t.loss[column]
        }
    };
    rows.iter().map(|r| value(r) - value(&rows[0])).collect()
}

fn slope(x: &[f64], y: &[f64]) -> f64 {
    Line::robust(&x.iter().copied().zip(y.iter().copied()).collect::<Vec<_>>())
        .slope
        .min(0.)
}

fn cross_validate(rows: &[ResultRow], x: &[f64], y: &[f64]) -> Vec<f64> {
    let mut predictions = vec![0.; rows.len()];
    for i in 1..rows.len() {
        let family = &rows[i].family;
        if rows[..i].iter().any(|r| &r.family == family) {
            continue;
        }
        let points: Vec<_> = (0..rows.len())
            .filter(|&j| &rows[j].family != family)
            .map(|j| (x[j], y[j]))
            .collect();
        let rate = Line::robust(&points).slope.min(0.);
        for j in i..rows.len() {
            if &rows[j].family == family {
                predictions[j] = rate * x[j];
            }
        }
    }
    predictions
}

fn rmse(predicted: &[f64], observed: &[f64]) -> f64 {
    error_on(predicted, observed, 1..observed.len())
}

fn error_on(predicted: &[f64], observed: &[f64], rows: impl Iterator<Item = usize>) -> f64 {
    let mut total = 0.;
    let mut n = 0;
    for i in rows {
        total += (predicted[i] - observed[i]).powi(2);
        n += 1;
    }
    (total / f64::from(n)).sqrt()
}

pub fn select(study: &Study) -> usize {
    let idx: Vec<_> = (0..study.settings.opening_pairs).collect();
    let rows = &study.development;
    let y = ratings(rows, &idx);
    let changes: Vec<_> = (0..study.sources.len())
        .map(|i| deltas(rows, i, false))
        .collect();
    best(rows, &changes, &y)
}

fn best(rows: &[ResultRow], changes: &[Vec<f64>], y: &[f64]) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, x) in changes.iter().enumerate() {
        let error = rmse(&cross_validate(rows, x, y), y);
        if error < best.1 {
            best = (i, error);
        }
    }
    best.0
}

struct Stats {
    slope: f64,
    cv: f64,
    predictions: Vec<f64>,
    error: f64,
}

fn stats(study: &Study, i: usize, small: bool, development: &[f64], confirmation: &[f64]) -> Stats {
    let x = deltas(&study.development, i, small);
    let rate = slope(&x, development);
    let cv = rmse(
        &cross_validate(&study.development, &x, development),
        development,
    );
    let predictions: Vec<_> = deltas(&study.confirmation, i, small)
        .iter()
        .map(|v| v * rate)
        .collect();
    let error = rmse(&predictions, confirmation);
    Stats {
        slope: rate,
        cv,
        predictions,
        error,
    }
}

fn bootstrap(study: &Study, i: usize, holdout: &[ResultRow], check_selection: bool) -> [f64; 2] {
    let mut rng = fastrand::Rng::with_seed(74);
    let x: Vec<_> = (0..study.sources.len())
        .map(|j| deltas(&study.development, j, false))
        .collect();
    let z = [i, 0].map(|j| deltas(holdout, j, false));
    let mut diffs = Vec::new();
    let mut slopes = Vec::new();
    let mut repeated = 0;
    // New opening indices in each stage, always the same indices for all
    // engines within that stage. Keep the development choice fixed.
    for b in 0..10000 {
        let mut sample = |rows: &[ResultRow]| {
            let n = rows[1].scores.len();
            let indices: Vec<_> = (0..n).map(|_| rng.usize(..n)).collect();
            ratings(rows, &indices)
        };
        let d = sample(&study.development);
        let h = sample(holdout);
        // Separately check the sensitivity of selection to development
        // openings. Confirmation never influences this diagnostic.
        if check_selection && b < 1000 && best(&study.development, &x, &d) == i {
            repeated += 1;
        }
        let error = |j: usize, rate: f64| {
            let predicted: Vec<_> = z[j].iter().map(|v| v * rate).collect();
            rmse(&predicted, &h)
        };
        let rate = slope(&x[i], &d);
        slopes.push(rate);
        diffs.push(error(0, rate) - error(1, slope(&x[0], &d)));
    }
    if check_selection {
        slopes.sort_unstable_by(f64::total_cmp);
        println!(
            "{} selected in {repeated}/1000 development resamples. 95% slope interval [{:.1}, {:.1}] Elo/nat.",
            study.sources[i].name, slopes[250], slopes[9749]
        );
    }
    diffs.sort_unstable_by(f64::total_cmp);
    [diffs[250], diffs[9749]]
}

pub fn confirmation_pick(study: &Study) -> usize {
    let idx: Vec<_> = (0..study.settings.opening_pairs).collect();
    let d = ratings(&study.development, &idx);
    let h = ratings(&study.confirmation, &idx);
    (0..study.sources.len())
        .map(|i| (i, stats(study, i, false, &d, &h).error))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0
}

pub fn write(study: &Study) -> Result<()> {
    study.validate()?;
    fs::create_dir_all("charts")?;
    fs::write(DATA, toml::to_string(study)?)?;
    display(study)
}

pub fn redraw() -> Result<()> {
    let study: Study = toml::from_str(&fs::read_to_string(DATA)?)?;
    study.validate()?;
    display(&study)
}

struct FollowUp {
    index: usize,
    error: f64,
    baseline: f64,
    sensitivity: String,
}

fn display(study: &Study) -> Result<()> {
    let selected = select(study);
    let indices: Vec<_> = (0..study.settings.opening_pairs).collect();
    let d = ratings(&study.development, &indices);
    let h = ratings(&study.confirmation, &indices);
    let [measures, short] = [false, true].map(|small| {
        (0..study.sources.len())
            .map(|i| stats(study, i, small, &d, &h))
            .collect::<Vec<_>>()
    });
    println!(
        "Dataset             Rows  Elo/nat    CV  Confirm  {}-row Elo/nat    CV  Confirm",
        study.short_sample
    );
    for (i, (s, stat)) in study.sources.iter().zip(&measures).enumerate() {
        let small = &short[i];
        println!(
            "{:16} {:>7}  {:>7.1} {:5.1} {:7.1}  {:16.1} {:5.1} {:7.1}",
            s.name, s.rows, stat.slope, stat.cv, stat.error, small.slope, small.cv, small.error
        );
    }
    let quick = (0..short.len())
        .min_by(|&a, &b| short[a].cv.total_cmp(&short[b].cv))
        .unwrap();
    println!(
        "Lowest development error at {} positions: {} ({:.1} Elo RMSE)",
        study.short_sample, study.sources[quick].name, short[quick].cv
    );
    let interval = bootstrap(study, selected, &study.confirmation, true);
    confirmation(study, &measures, selected, &h, interval);
    let check = follow_up(study, &measures, selected);
    fs::write(
        "charts/validation-dataset.svg",
        plot::render(study, &measures, &short, selected, &h, interval, &check),
    )?;
    Ok(())
}

fn confirmation(study: &Study, measures: &[Stats], selected: usize, h: &[f64], [lo, hi]: [f64; 2]) {
    let zero = vec![0.; h.len()];
    println!(
        "Always predicting zero change: {:.1} Elo RMSE",
        rmse(&zero, h)
    );
    println!(
        "{} vs binpack: {:+.1} Elo RMSE, 95% [{lo:+.1}, {hi:+.1}]",
        study.sources[selected].name,
        measures[selected].error - measures[0].error
    );
    println!("Confirmation model        actual  selected  binpack");
    for (i, trial) in study.confirmation.iter().enumerate().skip(1) {
        println!(
            "{:24} {:+6.1} {:+8.1} {:+8.1}",
            trial.name, h[i], measures[selected].predictions[i], measures[0].predictions[i]
        );
    }
    let tune = |predicted: &[f64]| {
        error_on(
            predicted,
            h,
            (1..h.len()).filter(|&i| study.confirmation[i].name.starts_with("tune-")),
        )
    };
    println!(
        "Fine-tunes only: {:.1} Elo RMSE selected, {:.1} binpack, {:.1} predict zero",
        tune(&measures[selected].predictions),
        tune(&measures[0].predictions),
        tune(&zero)
    );
    sensitivity(
        &study.confirmation,
        h,
        &measures[selected].predictions,
        &measures[0].predictions,
    );
}

fn follow_up(study: &Study, measures: &[Stats], selected: usize) -> FollowUp {
    let follow = confirmation_pick(study);
    let probes = ratings(
        &study.probes,
        &(0..study.settings.probe_pairs()).collect::<Vec<_>>(),
    );
    let forecast = |i: usize| {
        deltas(&study.probes, i, false)
            .into_iter()
            .map(|v| v * measures[i].slope)
            .collect::<Vec<_>>()
    };
    let [base, choice, other] = [0, selected, follow].map(forecast);
    println!(
        "Follow-up model         actual   binpack  {}  {}",
        study.sources[selected].name, study.sources[follow].name
    );
    for (i, t) in study.probes.iter().enumerate().skip(1) {
        println!(
            "{:23} {:+6.1} {:+8.1} {:+8.1} {:+8.1}",
            t.name, probes[i], base[i], choice[i], other[i]
        );
    }
    // Resampling an all-loss or all-win result always returns the same score.
    // Retain these trials in the primary result, but don't claim precision
    // from an interval that cannot measure their uncertainty.
    let ordinary: Vec<_> = (1..study.probes.len())
        .filter(|&i| !sweep(&study.probes[i].scores))
        .collect();
    let sensitivity_note = if ordinary.len() == study.probes.len() - 1 {
        let [lo, hi] = bootstrap(study, follow, &study.probes, false);
        format!("95% interval for the difference [{lo:+.1}, {hi:+.1}] Elo across opening pairs.")
    } else if ordinary.is_empty() {
        "Every change produced a sweep. The Elo estimates depend on smoothing.".to_owned()
    } else {
        let error = |v: &[f64]| error_on(v, &probes, ordinary.iter().copied());
        format!(
            "Sweeps make Elo sensitive to smoothing. Excluding sweeps ({} changes left), RMSE was {:.1} vs {:.1} for binpack.",
            ordinary.len(),
            error(&other),
            error(&base)
        )
    };
    let check = FollowUp {
        index: follow,
        error: rmse(&other, &probes),
        baseline: rmse(&base, &probes),
        sensitivity: sensitivity_note,
    };
    println!(
        "Follow-up RMSE binpack {:.1}, {} {:.1}, {} {:.1}",
        check.baseline,
        study.sources[selected].name,
        rmse(&choice, &probes),
        study.sources[follow].name,
        check.error
    );
    println!(
        "Follow-up vs binpack: {:+.1} Elo RMSE. {}",
        check.error - check.baseline,
        check.sensitivity
    );
    sensitivity(&study.probes, &probes, &other, &base);
    check
}

fn sweep(scores: &[f64]) -> bool {
    scores.iter().all(|&s| s == 0.) || scores.iter().all(|&s| s == 1.)
}

// Resampling openings alone can hide dependence on one type of edit.
fn sensitivity(rows: &[ResultRow], observed: &[f64], chosen: &[f64], baseline: &[f64]) {
    let mut range = [f64::INFINITY, f64::NEG_INFINITY];
    for omit in &rows[1..] {
        let error = |predicted: &[f64]| {
            error_on(
                predicted,
                observed,
                (1..rows.len()).filter(|&i| rows[i].family != omit.family),
            )
        };
        let gap = error(chosen) - error(baseline);
        range = [range[0].min(gap), range[1].max(gap)];
    }
    println!(
        "RMSE difference omitting one family at a time: [{:+.1}, {:+.1}] Elo",
        range[0], range[1]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_unanimous_wins_or_losses_are_sweeps() {
        assert!(sweep(&[0., 0.]));
        assert!(sweep(&[1., 1.]));
        assert!(!sweep(&[0., 1.]));
        assert!(!sweep(&[0., 0.25]));
    }

    fn row(family: &str) -> ResultRow {
        ResultRow {
            name: family.into(),
            family: family.into(),
            weights: String::new(),
            loss: vec![],
            small: vec![],
            scores: vec![],
        }
    }

    #[test]
    fn withheld_elo_never_enters_its_own_fit() {
        let rows = ["control", "a", "a", "b", "b"].map(row);
        let x = [0., 1., 2., 3., 4.];
        let y = [0., -1., -2., -3., -4.];
        assert_eq!(cross_validate(&rows, &x, &y), y);
        let altered = [0., -50., 800., -3., -4.];
        assert_eq!(&cross_validate(&rows, &x, &altered)[1..3], &y[1..3]);
        assert_eq!(rmse(&[0., -2., 3.], &[0., 1., 7.]), 12.5f64.sqrt());
    }

    #[test]
    fn resampled_elo_uses_the_same_openings_and_control() {
        let mut rows = ["control", "a", "b"].map(row);
        rows[0].scores = vec![0., 1.];
        rows[1].scores = vec![0., 0.];
        rows[2].scores = vec![1., 0.];
        let d = ratings(&rows, &[0, 0]);
        assert_eq!(d[0], 0.);
        assert_eq!(d[1], 0.);
        assert!(d[2] > 0. && d[2].is_finite());
        assert_eq!(ratings(&rows, &[0, 1])[2], 0.);
    }

    #[test]
    fn repeated_control_is_paired_by_opening_even_in_resamples() {
        let mut rows = ["control", "a"].map(row);
        rows[0].scores = vec![0., 1., 0.5, 1.];
        rows[1].scores = vec![0.75, 0.5];
        assert_eq!(ratings(&rows, &[0, 0])[1], rating(1.5, 2) - rating(1., 4));
        assert_eq!(ratings(&rows, &[0, 1])[1], rating(1.25, 2) - rating(2.5, 4));
    }

    #[test]
    fn selection_prefers_accurate_deltas_and_retains_the_baseline_on_ties() {
        let rows = ["control", "a", "b", "c"].map(row);
        let y = [0., 3., -6., -9.];
        let good = vec![0., -1., 2., 3.];
        assert_eq!(best(&rows, &[vec![0.; 4], good.clone()], &y), 1);
        assert_eq!(best(&rows, &[good.clone(), good], &y), 0);
        assert_eq!(slope(&y, &y), 0.);
    }
}
