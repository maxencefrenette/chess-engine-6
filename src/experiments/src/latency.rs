//! Compare each perturbation with the control on the same opening pairs.
use crate::fit::{Arm, elo, fit};
use crate::{Experiment, OPPONENT, experiment::Run, results};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

mod plot;

const DATA: &str = "charts/latency.toml";
const SVG: &str = "charts/latency.svg";

pub(super) struct Batch {
    pub experiment: Experiment,
    pub run: Run,
    pub fens: Vec<String>,
    pub scores: Vec<f64>,
}

pub(super) fn read(dirs: &[String]) -> Result<(chess_match::Conditions, Vec<Batch>)> {
    let mut batches = Vec::new();
    let mut openings = BTreeMap::new();
    let mut seen = HashSet::new();
    let mut reference = None;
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
        let experiment = Experiment::named(&run.kind, run.noise, run.delay_ns)?;
        let chess_match::Manifest {
            pairs,
            player,
            conditions: identity,
        } = toml::from_str(&fs::read_to_string(dir.join("manifest.toml"))?)?;
        ensure!(
            player == "Rust" && identity.opponent == OPPONENT && identity.book == openings::BOOK,
            "unexpected match in {name}"
        );
        ensure!(
            reference.get_or_insert_with(|| identity.clone()) == &identity,
            "different engines or match settings in {name}"
        );
        let (fens, points) = results::verify(
            &fs::read_to_string(dir.join("games.pgn"))?,
            pairs,
            &identity.clock,
        )?;
        for (round, fen) in fens.iter().enumerate() {
            ensure!(
                openings.entry(round).or_insert_with(|| fen.clone()) == fen,
                "different opening in round {} in {name}",
                round + 1
            );
        }
        batches.push(Batch {
            experiment,
            run,
            fens,
            scores: points,
        });
    }
    Ok((reference.context("missing match directories")?, batches))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Latency {
    #[serde(flatten)]
    conditions: chess_match::Conditions,
    runs: Vec<Arm>,
}

impl Latency {
    fn collect(dirs: &[String]) -> Result<Self> {
        let (conditions, batches) = read(dirs)?;
        let mut runs = Vec::new();
        for batch in batches {
            let run = batch.run;
            let extra_ns = match batch.experiment {
                Experiment::Control => 0.,
                Experiment::Latency(_) => {
                    run.measurement.extra_ns.context("missing measured delay")?
                }
                Experiment::ValidationMetric(..) => {
                    anyhow::bail!("use charts for the validation metric experiment")
                }
            };
            runs.push(Arm {
                batch: 0,
                requested_ns: run.delay_ns,
                extra_ns,
                scores: batch.scores,
            });
        }
        Ok(Self { conditions, runs })
    }
}

// One dot per requested delay. The regression uses each batch's measured delay.
struct Point {
    ns: f64,
    elo: f64,
    games: usize,
}

fn points(runs: &[Arm]) -> Vec<Point> {
    let mut levels = BTreeMap::new();
    for run in runs {
        let (delay, score, n) = levels.entry(run.requested_ns).or_insert((0., 0., 0));
        *delay += run.extra_ns * run.scores.len() as f64;
        *score += run.scores.iter().sum::<f64>();
        *n += run.scores.len();
    }
    levels
        .into_values()
        .map(|(delay, score, n)| {
            let p = score / n as f64;
            // Only bound a perfect sweep for plotting. Fit the original scores.
            let displayed = if p == 0. || p == 1. {
                (score * 2. + 0.5) / (2 * n + 1) as f64
            } else {
                p
            };
            Point {
                ns: delay / n as f64,
                elo: elo(displayed),
                games: 2 * n,
            }
        })
        .collect()
}

pub fn report(dirs: &[String], save_chart: bool) -> Result<()> {
    let study: Latency = if dirs.is_empty() {
        toml::from_str(&fs::read_to_string(DATA)?)?
    } else {
        Latency::collect(dirs)?
    };
    ensure!(
        study
            .runs
            .iter()
            .flat_map(|run| &run.scores)
            .all(|s| [0., 0.25, 0.5, 0.75, 1.].contains(s)),
        "invalid color-pair score"
    );
    ensure!(
        study.conditions.opponent == OPPONENT,
        "expected full-strength Stockfish 19"
    );
    let clock = &study.conditions.clock;
    let result = fit(&study.runs)?;
    let points = points(&study.runs);
    println!("Matched openings: {}", result.openings);
    for p in &points {
        println!("{:.1} ns/eval: {} games, {:+.2} Elo", p.ns, p.games, p.elo);
    }
    println!(
        "Elo vs Stockfish 19 = {:+.2} {:+.8} × extra ns/eval",
        result.intercept, result.slope
    );
    if let Some(se) = result.slope_se() {
        println!(
            "Paired SE {se:.8}, 95% interval [{:+.8}, {:+.8}] Elo/ns",
            result.slope - 1.96 * se,
            result.slope + 1.96 * se
        );
    } else {
        println!("Too few results to estimate uncertainty");
    }
    if save_chart {
        fs::create_dir_all("charts")?;
        if !dirs.is_empty() {
            fs::write(DATA, toml::to_string(&study)?)?;
        }
        fs::write(SVG, plot::render(&points, &result, clock))?;
        println!("Saved {SVG}");
    }
    Ok(())
}
