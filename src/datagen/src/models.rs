//! Every condition is a recipe relative to the same current model.
use crate::datasets::Candidate;
use anyhow::{Context, Result, ensure};
use chess_dataset::parquet::frame;
use chess_eval::{
    Artifact, EvalState, EvaluatorId, TrainingConfig, TrainingStep, experiment::Ablation,
};
use rayon::prelude::*;
use std::{fs, path::Path, time::Instant};

pub struct Trial {
    pub name: String,
    pub family: &'static str,
    pub stage: Stage,
    change: Change,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Development,
    Confirmation,
    Probe,
}

enum Change {
    Control,
    Ablate(Ablation, i32, &'static str),
    Tune(&'static str, usize, f32),
}

pub fn trials() -> Vec<Trial> {
    use Ablation::*;
    use Stage::*;
    let mut trials = vec![Trial {
        name: "control".into(),
        family: "control",
        stage: Development,
        change: Change::Control,
    }];
    let mut ablate = |family, component, level, phase: &'static str, stage| {
        let name = if family == "scale" {
            format!("scale-{}", 100 - level)
        } else if phase.is_empty() {
            format!("{family}-{level}")
        } else {
            format!("{family}-{phase}")
        };
        trials.push(Trial {
            name,
            family,
            stage,
            change: Change::Ablate(component, level, phase),
        });
    };
    for phase in ["openings", "middlegame", "endgame"] {
        ablate("pawns", Pawns, 100, phase, Confirmation);
        ablate("mobility", Mobility, 90, phase, Development);
    }
    ablate("squares", Squares, 100, "", Development);
    ablate("king", King, 100, "", Confirmation);
    ablate("contacts", Contacts, 100, "", Development);
    ablate("capture", Capture, 100, "", Development);
    ablate("quantize", Quantize, 8, "", Confirmation);
    ablate("quantize", Quantize, 14, "", Confirmation);
    ablate("scale", Scale, 25, "", Development);
    ablate("scale", Scale, -25, "", Development);
    ablate("attacked", Attacked, 75, "", Probe);
    ablate("material", Material, 75, "", Probe);
    ablate("counts", Counts, 75, "", Probe);
    ablate("king-squares", KingSquares, 75, "", Probe);
    for source in [
        "binpack", "fishnet", "analysis", "t91", "fast", "slow", "mixed", "tree", "static",
    ] {
        let family = match source {
            "static" => "tree",
            "slow" => "fast",
            name => name,
        };
        for (epochs, rate) in [(1, 0.0015), (12, 0.004)] {
            trials.push(Trial {
                name: format!("tune-{source}-{epochs}"),
                family,
                stage: match source {
                    "fishnet" | "mixed" | "t91" => Confirmation,
                    _ => Development,
                },
                change: Change::Tune(source, epochs, rate),
            });
        }
    }
    trials
}

pub fn load(dir: &Path) -> Result<EvalState> {
    let mut state = EvalState::empty();
    state
        .instances()
        .collect::<Vec<_>>()
        .into_par_iter()
        .try_for_each(|(id, m)| Artifact::load(m, &id.weight_path(dir)).map(|_| ()))?;
    Ok(state)
}

fn copy_artifact(src: &Path, dest: &Path) -> Result<()> {
    let bytes = fs::read(src)?;
    let artifact = Artifact::read(src, &bytes)?;
    fs::create_dir_all(dest.parent().unwrap())?;
    fs::write(dest.with_extension("toml"), toml::to_string(&artifact)?)?;
    fs::write(dest, bytes)?;
    Ok(())
}

pub fn snapshot(source: &Path, dest: &Path) -> Result<()> {
    for id in EvaluatorId::trainable() {
        let path = id.weight_path(dest);
        copy_artifact(&id.weight_path(source), &path)?;
    }
    Ok(())
}

impl Trial {
    pub fn make(&self, base: &Path, dest: &Path, data: &[Candidate], limit: i32) -> Result<()> {
        if matches!(self.change, Change::Control) {
            ensure!(base == dest, "control must use the frozen weights");
            return Ok(());
        }
        ensure!(!dest.try_exists()?, "trial {} already exists", self.name);
        let tmp = tempfile::tempdir_in(dest.parent().unwrap())?;
        match self.change {
            Change::Control => unreachable!(),
            Change::Ablate(how, level, phase) => {
                let mut state = load(base)?;
                for id in EvaluatorId::trainable().filter(|id| id.name().starts_with(phase)) {
                    state.ablate(id, how, level);
                }
                state
                    .instances()
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .try_for_each(|(id, m)| -> Result<()> {
                        let src = id.weight_path(base);
                        let path = id.weight_path(tmp.path());
                        if !id.name().starts_with(phase)
                            || !matches!(id, EvaluatorId::General(_) | EvaluatorId::Queenless(_))
                        {
                            return copy_artifact(&src, &path);
                        }
                        let old = Artifact::read(&src, &fs::read(&src)?)?;
                        m.prepare(&path, Some(id))?.publish(old.ablate(
                            id,
                            format!("{how:?}"),
                            level,
                        ))?;
                        Ok(())
                    })?;
            }
            Change::Tune(source, epochs, rate) => {
                let set = data
                    .iter()
                    .find(|d| d.name == source)
                    .context("missing fine-tuning data")?;
                let cfg =
                    TrainingConfig::load(Path::new("config/train.toml"))?.finetune(epochs, rate)?;
                tune(base, tmp.path(), set, limit, &cfg)?;
            }
        }
        fs::rename(tmp.path(), dest)?;
        Ok(())
    }
}

fn tune(base: &Path, dest: &Path, set: &Candidate, limit: i32, cfg: &TrainingConfig) -> Result<()> {
    let started = Instant::now();
    let mut groups: Vec<_> = EvaluatorId::all().map(|_| Vec::new()).collect();
    for &row in &set.train {
        groups[row.board.evaluator_id().index()].push(row);
    }
    let mut state = EvalState::empty();
    let fitted = state
        .instances()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(id, model)| {
            let src = id.weight_path(base);
            let path = id.weight_path(dest);
            let rows = &groups[id.index()];
            if rows.len() >= 32 {
                let old = Artifact::load(model, &src)?;
                let samples = frame(rows.iter().copied())?;
                let mut step = TrainingStep::cpu(model, &samples, set.name, cfg, limit, false)?;
                step.data.selection = toml::toml! { split = "train" experiment = "validation_dataset" train_positions = (set.train.len()) };
                let loss = model.train(&samples, limit, cfg)?;
                if loss.after < loss.before {
                    let checkpoint = model.prepare(&path, Some(id))?;
                    return Ok(Some((checkpoint, old, rows.len() as u64, id, step)));
                }
            }
            copy_artifact(&src, &path)?;
            Ok(None)
        })
        .collect::<Result<Vec<_>>>()?;
    let positions = fitted.iter().flatten().map(|x| x.2).sum::<u64>();
    ensure!(positions > 0, "no updated weights for {}", set.name);
    let elapsed = started.elapsed().as_nanos();
    for (checkpoint, old, n, id, step) in fitted.into_iter().flatten() {
        let share = (elapsed * u128::from(n) / u128::from(positions)) as u64;
        checkpoint.publish(Artifact::fit(Some(old), id, step, n, share))?;
    }
    println!(
        "{} trained on {positions} rows in {:.1}s",
        set.name,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[test]
fn changes_have_distinct_paths_and_disjoint_families() {
    let trials = trials();
    let names: std::collections::HashSet<_> = trials.iter().map(|t| &t.name).collect();
    assert_eq!(names.len(), trials.len());
    assert_eq!(trials[0].name, "control");
    for held in &trials {
        assert!(
            trials
                .iter()
                .all(|t| t.stage == held.stage || t.family != held.family)
        );
    }
}
