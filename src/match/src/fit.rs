//! Compare each perturbation with the control on the same opening pairs.
use crate::{Experiment, Stockfish, results};
use anyhow::{Context, Result, ensure};
use chess_calibration::{Arm, elo, fit};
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
        let p = scores.iter().sum::<f64>() / scores.len() as f64;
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
