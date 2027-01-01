//! Compare each perturbation with the control on the same opening pairs.
use crate::{Experiment, OPPONENT, experiment::Run, results};
use anyhow::{Context, Result, ensure};
use chess_calibration::{Arm, elo, fit};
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

// Compare the same engine binaries and CPU assignment while allowing the
// book slice and the working tree's git status to change between blocks.
fn conditions(dir: &Path, run: &Run) -> Result<String> {
    let manifest = fs::read_to_string(dir.join("manifest.txt"))?;
    let lines: Vec<_> = manifest.lines().collect();
    let [.., settings, book, engine, opponent, _openings] = lines.as_slice() else {
        anyhow::bail!("incomplete match manifest in {}", dir.display());
    };
    ensure!(
        *book
            == format!(
                "Book: {}, {} positions at offset {}",
                crate::BOOK,
                run.pairs,
                run.offset
            ),
        "opening book or slice mismatch in {}",
        dir.display()
    );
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

// Verify the raw games before either experiment uses them. Keep book order so
// offset + row identifies the same opening across different match slices.
pub(super) fn read(dirs: &[String]) -> Result<(String, Vec<Batch>)> {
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
        let identity = conditions(dir, &run)?;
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
        for (i, fen) in fens.iter().enumerate() {
            let id = run
                .offset
                .checked_add(i)
                .context("invalid opening offset")?;
            ensure!(
                openings.entry(id).or_insert_with(|| fen.clone()) == fen,
                "different opening at offset {id} in {name}"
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
    book: String,
    conditions: String,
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
                offset: run.offset,
                requested_ns: run.delay_ns,
                extra_ns,
                scores: batch.scores,
            });
        }
        Ok(Self {
            book: crate::BOOK.into(),
            conditions,
            runs,
        })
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
    let clock = recorded_clock(&study.conditions)?;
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
            fs::write(
                DATA,
                format!(
                    "# Scores average both colors in book order, starting at offset.\n{}",
                    toml::to_string(&study)?
                ),
            )?;
        }
        fs::write(SVG, plot::render(&points, &result, &clock))?;
        println!("Saved {SVG}");
    }
    Ok(())
}

#[test]
fn only_full_strength_matches_can_be_fitted() {
    assert_eq!(
        recorded_clock("CPUs 1, TC 3+0.03, opponent SF19 abc def").unwrap(),
        "3+0.03"
    );
    assert!(recorded_clock("CPUs 1, TC 3+0.03, opponent SF19-Elo3000 abc def").is_err());
}
