//! Compare each perturbation with the control on the same opening pairs.
use crate::{Experiment, OPPONENT, experiment::Run, results};
use anyhow::{Context, Result, ensure};
use chess_calibration::{Arm, elo, fit};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

pub(super) struct Group {
    pub(super) run: Run,
    pub(super) extra: BTreeMap<String, f64>,
    pub(super) scores: BTreeMap<String, (f64, usize)>,
    total_delay: f64,
    pairs: usize,
}

// Compare the same engine binaries and CPU assignment while allowing the
// book slice and the working tree's git status to change between blocks.
pub(super) fn conditions(dir: &Path) -> Result<String> {
    let manifest = fs::read_to_string(dir.join("manifest.txt"))?;
    let lines: Vec<_> = manifest.lines().collect();
    let [.., settings, _book, engine, opponent, _openings] = lines.as_slice() else {
        anyhow::bail!("incomplete match manifest in {}", dir.display());
    };
    let digest = |line: &str| -> Result<String> {
        let hash = line
            .split_whitespace()
            .next()
            .context("missing engine hash")?;
        ensure!(
            hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid engine hash"
        );
        Ok(hash.to_owned())
    };
    ensure!(settings.starts_with("CPUs "), "missing match settings");
    Ok(format!(
        "{settings} {} {}",
        digest(engine)?,
        digest(opponent)?
    ))
}

// Use the recorded clock even when the local configuration has changed.
pub(super) fn recorded_clock(conditions: &str) -> Result<String> {
    let (_, rest) = conditions
        .split_once(", TC ")
        .context("missing match clock")?;
    let (clock, opponent) = rest
        .split_once(", opponent ")
        .context("invalid match conditions")?;
    ensure!(
        opponent.split_whitespace().next() == Some(OPPONENT),
        "expected full-strength Stockfish 19"
    );
    crate::canonical_clock(clock)
}

// Retain the opening as the sampling unit. Repeated controls for an opening
// are averaged before computing Elo, never counted as independent openings.
pub(super) fn read(dirs: &[String], prefix: Option<usize>) -> Result<BTreeMap<Experiment, Group>> {
    let mut groups = BTreeMap::<Experiment, Group>::new();
    let mut seen = HashSet::new();
    let mut reference = None;
    let mut sample = None;
    for name in dirs {
        let dir = Path::new(name);
        ensure!(
            seen.insert(dir.canonicalize()?),
            "duplicate match directory {name}"
        );
        ensure!(
            dir.join("summary.txt").is_file(),
            "unfinished match in {name}"
        );
        let run: Run = toml::from_str(
            &fs::read_to_string(dir.join("experiment.toml"))
                .with_context(|| format!("reading experiment in {name}"))?,
        )?;
        let experiment = Experiment::named(
            run.kind.as_deref().unwrap_or("uniform"),
            run.noise,
            run.delay_ns,
        )?;
        let identity = conditions(dir)?;
        ensure!(
            reference.get_or_insert_with(|| identity.clone()) == &identity,
            "different engines or match settings in {name}"
        );
        let fens: Vec<_> = fs::read_to_string(dir.join("openings.epd"))?
            .lines()
            .map(str::to_owned)
            .collect();
        ensure!(fens.len() == run.pairs, "incomplete opening list in {name}");
        let points = results::verify(
            &fs::read_to_string(dir.join("games.pgn"))?,
            &fens,
            &recorded_clock(&identity)?,
        )?;
        if let Some(current) = &run.measurement.sample {
            ensure!(
                sample.get_or_insert_with(|| current.clone()) == current,
                "different test samples in {name}"
            );
        }
        let delay = match experiment {
            Experiment::Control | Experiment::Noise(..) => 0.,
            Experiment::Latency(ns) => {
                let measured = run.measurement.extra_ns.context("missing measured delay")?;
                ensure!(measured >= ns as f64, "invalid measured latency in {name}");
                measured
            }
        };
        ensure!(delay.is_finite(), "invalid input change in {name}");
        let pairs = prefix.unwrap_or(run.pairs);
        ensure!(pairs <= run.pairs, "too few opening pairs in {name}");
        let group = groups.entry(experiment).or_insert_with(|| Group {
            run,
            scores: BTreeMap::new(),
            extra: BTreeMap::new(),
            total_delay: 0.,
            pairs: 0,
        });
        group.total_delay += delay * pairs as f64;
        group.pairs += pairs;
        let mut games = fens.into_iter().zip(points);
        for (fen, score) in games.by_ref().take(pairs) {
            let (sum, n) = group.scores.entry(fen).or_default();
            *sum += score;
            *n += 1;
        }
        group.extra.extend(games);
    }
    let baseline = groups
        .get(&Experiment::Control)
        .context("include a zero-noise or zero-delay control")?;
    ensure!(
        baseline.scores.len() >= 2 && groups.len() >= 2,
        "need at least two opening pairs and a perturbation"
    );
    for (trial, group) in &groups {
        ensure!(
            group.scores.keys().eq(baseline.scores.keys()),
            "unmatched openings for {trial:?}"
        );
    }
    Ok(groups)
}

fn coefficient(control: &[f64], arms: &[Arm], unit: &str) -> Result<()> {
    if arms.is_empty() {
        return Ok(());
    }
    let result = fit(control, arms)?;
    let value = result.slope;
    if let Some(se) = result.standard_error {
        println!("Elo per +1 {unit}: {value:.5} (paired SE {se:.5})");
    } else {
        println!("Elo per +1 {unit}: {value:.5} (too few results to estimate uncertainty)");
    }
    Ok(())
}

pub fn report(dirs: &[String]) -> Result<()> {
    ensure!(
        !dirs.is_empty(),
        "usage: chess-match fit <experiment directories ...>"
    );
    let groups = read(dirs, None)?;
    let baseline = &groups[&Experiment::Control];
    let control_metrics = baseline.run.measurement.metrics;
    let mut control = Vec::new();
    let mut noise = Vec::new();
    let mut latency = Vec::new();
    println!("Matched openings: {}", baseline.scores.len());
    for (trial, group) in groups {
        let delta = match trial {
            Experiment::Noise(..) => {
                let base = control_metrics.context("missing control metrics")?;
                let noisy = group
                    .run
                    .measurement
                    .metrics
                    .context("missing noise metrics")?;
                noisy[crate::study::WDL] - base[crate::study::WDL]
            }
            _ => group.total_delay / group.pairs as f64,
        };
        let scores = group
            .scores
            .values()
            .map(|(sum, n)| sum / (*n as f64))
            .collect::<Vec<_>>();
        let p = scores.iter().sum::<f64>() / scores.len() as f64;
        let metric = match trial {
            Experiment::Control => String::new(),
            Experiment::Noise(..) => format!("{delta:+.4} nats WDL, "),
            Experiment::Latency(_) => format!("{delta:+.1} ns/eval, "),
        };
        println!(
            "{trial:?}: {} games, {metric}{:.2}% score, {:+.2} Elo",
            2 * group.pairs,
            p * 100.,
            elo(p)
        );
        match trial {
            Experiment::Control => control = scores,
            Experiment::Noise(..) => noise.push(Arm { delta, scores }),
            Experiment::Latency(_) => latency.push(Arm { delta, scores }),
        }
    }
    coefficient(&control, &noise, "nat of WDL cross-entropy")?;
    coefficient(&control, &latency, "ns latency")
}

#[test]
fn only_full_strength_matches_can_be_fitted() {
    assert_eq!(
        recorded_clock("CPUs 1, TC 3+0.03, opponent SF19 abc def").unwrap(),
        "3+0.03"
    );
    assert!(recorded_clock("CPUs 1, TC 3+0.03, opponent SF19-Elo3000 abc def").is_err());
}
