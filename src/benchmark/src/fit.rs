//! Compare each perturbation with the control on the same opening pairs.
use crate::{Experiment, Stockfish, results};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

#[derive(serde::Deserialize)]
struct Run {
    noise: u32,
    delay_ns: u32,
    uci_elo: u16,
    pairs: usize,
    control_mae_cp: Option<f64>,
    mae_cp: Option<f64>,
    extra_ns: Option<f64>,
}

#[derive(Default)]
struct Group {
    scores: BTreeMap<String, (f64, usize)>,
    total_delta: f64,
    pairs: usize,
}

// Compare the same engine binaries and CPU assignment while allowing the
// book slice and the working tree's git status to change between blocks.
fn conditions(dir: &Path) -> Result<String> {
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

// Retain the opening as the sampling unit. Repeated controls for an opening
// are averaged before computing Elo, never counted as independent openings.
fn read(dirs: &[String]) -> Result<BTreeMap<Experiment, Group>> {
    let mut groups = BTreeMap::<Experiment, Group>::new();
    let mut seen = HashSet::new();
    let mut reference = None;
    let mut baseline = None;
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
        let experiment = Experiment::new(run.noise, run.delay_ns)?;
        let identity = (run.uci_elo, conditions(dir)?);
        ensure!(
            reference.get_or_insert_with(|| identity.clone()) == &identity,
            "different engines or match settings in {name}"
        );
        let fens: Vec<_> = fs::read_to_string(dir.join("openings.epd"))?
            .lines()
            .map(str::to_owned)
            .collect();
        ensure!(fens.len() == run.pairs, "incomplete opening list in {name}");
        let opponent = Stockfish {
            uci_elo: run.uci_elo,
        };
        let points = results::verify(
            &fs::read_to_string(dir.join("games.pgn"))?,
            &fens,
            &opponent.name(),
        )?;
        let delta = match experiment {
            Experiment::Control => 0.,
            Experiment::Noise(_) => {
                let base = run.control_mae_cp.context("missing control MAE")?;
                ensure!(
                    *baseline.get_or_insert(base) == base,
                    "different validation samples in {name}"
                );
                run.mae_cp.context("missing noisy MAE")? - base
            }
            Experiment::Latency(ns) => {
                let measured = run.extra_ns.context("missing measured delay")?;
                ensure!(measured >= ns as f64, "invalid measured latency in {name}");
                measured
            }
        };
        ensure!(delta.is_finite(), "invalid input change in {name}");
        let group = groups.entry(experiment).or_default();
        group.total_delta += delta * run.pairs as f64;
        group.pairs += run.pairs;
        for (fen, score) in fens.into_iter().zip(points) {
            let (sum, n) = group.scores.entry(fen).or_default();
            *sum += score;
            *n += 1;
        }
    }
    Ok(groups)
}

struct Arm {
    delta: f64,
    scores: Vec<f64>,
}

fn elo(score: f64) -> f64 {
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

fn coefficient(control: &[f64], arms: &[Arm], unit: &str) -> Result<()> {
    if arms.is_empty() {
        return Ok(());
    }
    let value = slope(control, arms, None);
    ensure!(
        value.is_finite(),
        "cannot estimate Elo per {unit} from a score of 0% or 100% or a zero input change"
    );
    // Leave out both colors of the same opening across all arms at once.
    let estimates: Vec<_> = (0..control.len())
        .map(|i| slope(control, arms, Some(i)))
        .collect();
    let center = mean(&estimates, None);
    let n = estimates.len() as f64;
    let se = ((n - 1.) / n * estimates.iter().map(|v| (v - center).powi(2)).sum::<f64>()).sqrt();
    if se.is_finite() {
        println!("Elo per +1 {unit}: {value:.5} (paired SE {se:.5})");
    } else {
        println!("Elo per +1 {unit}: {value:.5} (too few results to estimate uncertainty)");
    }
    Ok(())
}

pub fn report(dirs: &[String]) -> Result<()> {
    ensure!(
        !dirs.is_empty(),
        "usage: chess-benchmark fit <experiment directories ...>"
    );
    let groups = read(dirs)?;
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
    let mut control = Vec::new();
    let mut noise = Vec::new();
    let mut latency = Vec::new();
    println!("Matched openings: {}", baseline.scores.len());
    for (trial, group) in groups {
        let delta = group.total_delta / group.pairs as f64;
        let scores = group
            .scores
            .values()
            .map(|(sum, n)| sum / (*n as f64))
            .collect::<Vec<_>>();
        let p = mean(&scores, None);
        let metric = match trial {
            Experiment::Control => String::new(),
            Experiment::Noise(_) => format!("{delta:+.4} cp MAE, "),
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
            Experiment::Noise(_) => noise.push(Arm { delta, scores }),
            Experiment::Latency(_) => latency.push(Arm { delta, scores }),
        }
    }
    coefficient(&control, &noise, "cp MAE")?;
    coefficient(&control, &latency, "ns latency")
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
        assert!((slope(&control, &arms, None) + 0.06).abs() < 1e-10);
        assert!(coefficient(&[1.; 3], &arms, "ns").is_err());
    }
}
