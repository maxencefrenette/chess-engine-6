mod datasets;
mod models;
pub(super) mod report;
mod sources;
mod tree;

use anyhow::{Result, ensure};
use chess_datagen::weights_hash;
use chess_eval::{EvalState, Sample};
use chess_match::{Challenger, Engines, digest};
use datasets::{Candidate, Settings};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

const ROOT: &str = "results/validation-dataset";

#[derive(Serialize, Deserialize)]
pub struct Source {
    pub name: String,
    pub rows: usize,
    pub training: usize,
    pub hash: String,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ResultRow {
    pub name: String,
    pub family: String,
    pub weights: String,
    pub loss: Vec<f64>,
    pub small: Vec<f64>,
    pub scores: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
pub struct Study {
    pub book: String,
    pub baseline: String,
    pub stockfish: String,
    pub rust: String,
    pub limit_cp: i32,
    pub short_sample: usize,
    pub settings: Settings,
    pub sources: Vec<Source>,
    pub development: Vec<ResultRow>,
    pub confirmation: Vec<ResultRow>,
    pub probes: Vec<ResultRow>,
}

pub fn run(resume: Option<&str>) -> Result<()> {
    let _lock = chess_match::lock()?;
    let dir = match resume {
        Some(path) => PathBuf::from(path),
        None => {
            fs::create_dir_all(ROOT)?;
            tempfile::Builder::new()
                .prefix("run-")
                .tempdir_in(ROOT)?
                .keep()
        }
    };
    println!("Experiment directory: {}", dir.display());
    let engines = Engines::frozen(&dir, resume.is_some())?;
    let path = dir.join("plan.toml");
    let mut study = if resume.is_some() {
        let plan: Study = toml::from_str(&fs::read_to_string(&path)?)?;
        ensure!(
            plan.rust == engines.rust_hash && plan.stockfish == engines.sf_hash,
            "engine changed since preparation"
        );
        for s in &plan.sources {
            let data = dir.join("sets").join(format!("{}.parquet", s.name));
            ensure!(
                digest(&data)? == s.hash,
                "changed sample {}",
                data.display()
            );
        }
        plan
    } else {
        let study = Study::prepare(&dir, &engines)?;
        fs::write(path, toml::to_string(&study)?)?;
        study
    };
    let n = study.settings.opening_pairs;
    let clock = &study.settings.time_control;
    play(
        &engines,
        &dir,
        clock,
        n,
        "development",
        &mut study.development,
    )?;
    // Freeze the choice before playing any confirmation games.
    let selection = report::select(&study);
    let source = &study.sources[selection];
    let choice = &source.name;
    println!("Development selected {choice}. Confirming on new changes and openings.");
    freeze(&dir.join("selection.txt"), choice)?;
    fs::write(dir.join("development.toml"), toml::to_string(&study)?)?;
    play(
        &engines,
        &dir,
        clock,
        n,
        "confirmation",
        &mut study.confirmation,
    )?;
    let follow = report::confirmation_pick(&study);
    println!(
        "Checking {} from confirmation on four new changes",
        study.sources[follow].name
    );
    freeze(&dir.join("followup.txt"), &study.sources[follow].name)?;
    play(
        &engines,
        &dir,
        clock,
        study.settings.probe_pairs(),
        "probes",
        &mut study.probes,
    )?;
    study.validate()?;
    fs::write(dir.join("results.toml"), toml::to_string(&study)?)?;
    report::write(&study)?;
    export(&dir, source, "Development")?;
    if follow != selection {
        export(&dir, &study.sources[follow], "Confirmation")?;
    }
    Ok(())
}

fn freeze(path: &Path, choice: &str) -> Result<()> {
    if path.try_exists()? {
        ensure!(
            fs::read_to_string(path)? == choice,
            "frozen choice changed in {}",
            path.display()
        );
    } else {
        fs::write(path, choice)?;
    }
    Ok(())
}

#[test]
fn resuming_cannot_change_a_frozen_choice() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("choice.txt");
    freeze(&path, "first").unwrap();
    freeze(&path, "first").unwrap();
    assert!(freeze(&path, "another").is_err());
    assert_eq!(fs::read_to_string(path).unwrap(), "first");
}

fn export(dir: &Path, source: &Source, label: &str) -> Result<()> {
    let choice = &source.name;
    // Keep the validation file usable after deleting the tournament results.
    let data = Path::new("data/validation");
    fs::create_dir_all(data)?;
    let target = data.join(format!("{choice}-{:.16}.parquet", source.hash));
    if !target.try_exists()? {
        let temp = tempfile::NamedTempFile::new_in(data)?;
        fs::copy(
            dir.join("sets").join(format!("{choice}.parquet")),
            temp.path(),
        )?;
        ensure!(
            digest(temp.path())? == source.hash,
            "changed validation data"
        );
        temp.persist_noclobber(&target)?;
    }
    ensure!(
        digest(&target)? == source.hash,
        "corrupt {}",
        target.display()
    );
    println!(
        "{label} pick: mise run benchmark -- --validation {}",
        target.display()
    );
    Ok(())
}

// Reverse the shuffled order in block two to balance machine drift.
fn play(
    engines: &Engines,
    dir: &Path,
    clock: &str,
    n: usize,
    stage: &str,
    rows: &mut [ResultRow],
) -> Result<()> {
    // Every prediction shares the same control. Measure it twice,
    // at opposite points in the schedule, and keep both sets of scores.
    let mut order: Vec<_> = (0..rows.len()).collect();
    fastrand::Rng::with_seed(42).shuffle(&mut order);
    let control = order.iter().position(|&i| i == 0).unwrap();
    order.insert((control + rows.len() / 2) % rows.len(), rows.len());
    let mut repeated = Vec::new();
    for (batch, len) in [n / 2, n - n / 2].into_iter().enumerate() {
        let path = dir.join(format!("{stage}-{batch}.seed"));
        let draw = if path.try_exists()? {
            chess_match::fastchess::Draw {
                pairs: len,
                seed: fs::read_to_string(path)?.parse()?,
            }
        } else {
            let draw = chess_match::fastchess::Draw::random(len);
            fs::write(path, draw.seed.to_string())?;
            draw
        };
        let mut reference = None;
        for &i in &order {
            let repeat = i == rows.len();
            let trial = &mut rows[if repeat { 0 } else { i }];
            let model = dir.join("models").join(&trial.name);
            let hash = weights_hash(&model)?;
            ensure!(hash == trial.weights, "changed weights for {}", trial.name);
            let name = if repeat {
                "control-repeat"
            } else {
                &trial.name
            };
            let out = dir.join(stage).join(name).join(batch.to_string());
            let chess_match::MatchResult { fens, scores, .. } = engines.play(
                &out,
                clock,
                draw,
                Challenger::Runtime {
                    weights: &model,
                    hash,
                },
            )?;
            ensure!(
                reference.get_or_insert_with(|| fens.clone()) == &fens,
                "different openings for {name}"
            );
            if repeat {
                repeated.extend(scores);
            } else {
                trial.scores.extend(scores);
            }
        }
        order.reverse();
    }
    rows[0].scores.extend(repeated);
    Ok(())
}

impl Study {
    fn prepare(dir: &Path, engines: &Engines) -> Result<Self> {
        for config in ["eval.toml", "train.toml", "datagen.toml"] {
            fs::copy(Path::new("config").join(config), dir.join(config))?;
        }
        let settings = Settings::load()?;
        let limit_cp = chess_dataset::Config::load()?.wdl.limit_cp;
        let model_dir = dir.join("models");
        let initial = model_dir.join("control");
        models::snapshot(Path::new("weights"), &initial)?;
        let baseline = weights_hash(&initial)?;
        let data = datasets::collect(engines, &settings, &initial)?;
        ensure!(
            weights_hash(Path::new("weights"))? == baseline,
            "weights changed while generating data"
        );
        let short_sample = data.iter().map(|s| s.test.len()).min().unwrap().min(8192);
        let mut sources = Vec::new();
        let sets = dir.join("sets");
        fs::create_dir(&sets)?;
        for s in &data {
            let path = sets.join(format!("{}.parquet", s.name));
            chess_dataset::parquet::save(
                &path,
                &mut chess_dataset::parquet::frame(s.test.iter().copied())?,
            )?;
            sources.push(Source {
                name: s.name.to_owned(),
                hash: digest(&path)?,
                rows: s.test.len(),
                training: s.train.len(),
            });
        }
        let mut development = Vec::new();
        let mut confirmation = Vec::new();
        let mut probes = Vec::new();
        for trial in models::trials() {
            let model = model_dir.join(&trial.name);
            trial.make(&initial, &model, &data, limit_cp)?;
            let state = models::load(&model)?;
            let (loss, small) = measure(&state, &data, limit_cp, short_sample);
            println!("{}: {:.7} binpack WDL", trial.name, loss[0]);
            let result = ResultRow {
                name: trial.name,
                family: trial.family.into(),
                weights: weights_hash(&model)?,
                loss,
                small,
                scores: Vec::new(),
            };
            if result.name == "control" {
                confirmation.push(result.clone());
                probes.push(result.clone());
            }
            match trial.stage {
                models::Stage::Development => development.push(result),
                models::Stage::Confirmation => confirmation.push(result),
                models::Stage::Probe => probes.push(result),
            }
        }
        Ok(Self {
            book: openings::BOOK.into(),
            stockfish: engines.sf_hash.clone(),
            rust: engines.rust_hash.clone(),
            baseline,
            limit_cp,
            short_sample,
            settings,
            sources,
            development,
            confirmation,
            probes,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let n = self.settings.opening_pairs;
        ensure!(
            n >= 2 && self.sources.first().is_some_and(|s| s.name == "binpack"),
            "missing binpack control"
        );
        for (stage, n) in [
            (&self.development, n),
            (&self.confirmation, n),
            (&self.probes, self.settings.probe_pairs()),
        ] {
            ensure!(
                stage.len() >= 3
                    && stage[0].name == "control"
                    && stage[0].weights == self.baseline
                    && stage[1..].iter().any(|r| r.family != stage[1].family),
                "expected the control and at least two families"
            );
            for row in stage {
                ensure!(
                    [&row.loss, &row.small]
                        .iter()
                        .all(|values| values.len() == self.sources.len()
                            && values.iter().all(|v| v.is_finite() && *v >= 0.)),
                    "invalid WDL measurements"
                );
                ensure!(
                    row.scores.len() == if row.name == "control" { 2 * n } else { n }
                        && row
                            .scores
                            .iter()
                            .all(|s| [0., 0.25, 0.5, 0.75, 1.].contains(s)),
                    "invalid scores for {}",
                    row.name
                );
            }
        }
        let stages = [&self.development, &self.confirmation, &self.probes];
        for (i, stage) in stages.iter().enumerate().skip(1) {
            ensure!(
                self.development[0].loss == stage[0].loss
                    && self.development[0].small == stage[0].small,
                "mismatched controls"
            );
            for row in &stage[1..] {
                ensure!(
                    stages[..i]
                        .iter()
                        .all(|prior| prior.iter().all(|r| r.family != row.family)),
                    "overlapping trial families"
                );
            }
        }
        Ok(())
    }
}

fn measure(
    state: &EvalState,
    data: &[Candidate],
    limit: i32,
    sample: usize,
) -> (Vec<f64>, Vec<f64>) {
    let sum = |rows: &[Sample]| {
        rows.iter()
            .map(|s| s.cross_entropy(state, limit))
            .sum::<f64>()
    };
    data.iter()
        .map(|s| {
            let rows = &s.test;
            let totals: Vec<_> = rows.par_chunks(8192).map(sum).collect();
            let loss = totals.iter().sum::<f64>() / rows.len() as f64;
            let small = chess_dataset::parquet::evenly_spaced(rows.len(), sample)
                .map(|i| rows[i].cross_entropy(state, limit))
                .sum::<f64>()
                / sample as f64;
            (loss, small)
        })
        .unzip()
}
