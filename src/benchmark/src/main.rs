mod baseline;
mod cost;
mod selection;
mod timing;
use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task};
use chess_eval::{EvalBoard, EvalState, EvaluatorId, samples};
use clap::Parser;
use cost::{Costs, Training};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};
use timing::latency;

#[derive(Serialize, Deserialize)]
struct Score {
    parquet: PathBuf,
    test_positions: usize,
    trace_blake3: String,
    limit_cp: i32,
    validation_positions: usize,
    validation_blake3: String,
    wdl_nats: f64,
    costs: Costs,
}

impl Score {
    fn change(&self, old: &Self, full: bool) -> Result<f64> {
        ensure!(
            self.parquet == old.parquet
                && self.test_positions == old.test_positions
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions
                && (!full || self.validation_blake3 == old.validation_blake3),
            "baseline uses a different validation sample or WDL limit"
        );
        Ok(self.wdl_nats - old.wdl_nats)
    }
}

#[derive(Default, Clone, Copy)]
struct Total {
    count: usize,
    error: f64,
}

impl Total {
    fn add(&mut self, error: f64) {
        self.count += 1;
        self.error += error;
    }

    fn report(self) -> Option<(usize, f64)> {
        if self.count == 0 {
            println!("Validation (0 positions): n/a");
            return None;
        }
        let wdl = self.error / self.count as f64;
        println!("Validation ({} positions): {wdl:.7} nats", self.count);
        Some((self.count, wdl))
    }
}

#[derive(Default)]
struct Summary {
    validation: Total,
    indices: Vec<usize>,
}

fn total(rows: &[Summary]) -> Total {
    rows.iter()
        .map(|r| r.validation)
        .fold(Total::default(), |a, b| Total {
            count: a.count + b.count,
            error: a.error + b.error,
        })
}

fn weighted_mib(rows: &[Summary], sizes: &[usize], n: usize) -> f64 {
    let bytes = rows
        .iter()
        .zip(sizes)
        .map(|(row, &size)| row.validation.count as f64 * size as f64)
        .sum::<f64>();
    bytes / n as f64 / 1048576.
}

struct Measurements {
    rows: Vec<Summary>,
    selected: selection::Models,
    validation_blake3: String,
}

fn score(
    config: &Config,
    targets: &Targets,
    state: &EvalState,
    fast: bool,
    hash_samples: bool,
) -> Result<Measurements> {
    let models: Vec<_> = EvaluatorId::all().map(|id| state.evaluator(id)).collect();
    let mut validation_hash = blake3::Hasher::new();
    let mut hashes = hash_samples.then(|| vec![blake3::Hasher::new(); models.len()]);
    let mut rows: Vec<_> = EvaluatorId::all().map(|_| Summary::default()).collect();
    config.for_each_validation_batch(targets, |batch| {
        let ids = batch.column("evaluator")?.u32()?;
        for (id, sample) in ids.no_null_iter().zip(samples(&batch)?) {
            let i = id as usize;
            let row = &mut rows[i];
            let error = sample.cross_entropy(models[i], config.wdl.limit_cp);
            row.validation.add(error);
            if !fast {
                let update = |h: &mut blake3::Hasher| {
                    h.update(bytemuck::bytes_of(&sample.board))
                        .update(&[sample.white_to_move as u8])
                        .update(&sample.search_cp.to_le_bytes())
                        .update(&sample.units_per_pawn.to_le_bytes());
                };
                update(&mut validation_hash);
                if let Some(hashes) = &mut hashes {
                    update(&mut hashes[i]);
                }
            }
        }
        Ok(())
    })?;
    let selected = hashes
        .map(|hashes| selection::summary(targets, &rows, hashes))
        .unwrap_or_default();
    Ok(Measurements {
        rows,
        selected,
        validation_blake3: validation_hash.finalize().to_string(),
    })
}

fn breakdown_rows(rows: &[Summary]) -> Vec<(EvaluatorId, &Summary)> {
    let mut groups: Vec<_> = EvaluatorId::all()
        .zip(rows)
        .filter(|(_, row)| row.validation.count > 0 || !row.indices.is_empty())
        .collect();
    groups.sort_unstable_by(|(a, x), (b, y)| {
        y.validation
            .error
            .total_cmp(&x.validation.error)
            .then_with(|| a.name().cmp(b.name()))
    });
    groups
}

fn report_breakdown(state: &EvalState, rows: &[Summary], boards: &[(EvalBoard, bool)], n: usize) {
    let fast = boards.is_empty();
    let groups = breakdown_rows(rows);
    let width = groups
        .iter()
        .map(|(id, _)| id.name().len())
        .max()
        .unwrap_or(0)
        .max(9);
    println!("\nValidation by evaluator");
    let timing = if fast { "" } else { "   ns/eval      Timed" };
    println!(
        "{:<width$} {:>9} {:>8} {:>10} {:>15}{timing}",
        "Evaluator", "Positions", "Share", "WDL (nats)", "Contribution"
    );
    for (id, row) in groups {
        let name = id.name();
        let Total { count, error } = row.validation;
        let share = count as f64 * 100. / n as f64;
        let wdl = if count == 0 {
            "n/a".to_owned()
        } else {
            format!("{:.7}", error / count as f64)
        };
        let contribution = error / n as f64;
        print!("{name:<width$} {count:>9} {share:>7.3}% {wdl:>10} {contribution:>15.9}");
        if !fast {
            let group: Vec<_> = row.indices.iter().map(|&j| boards[j]).collect();
            let ns = if group.is_empty() {
                "n/a".to_owned()
            } else {
                format!("{:.1}", latency(state, &group).median)
            };
            print!(" {ns:>9} {:>10}", group.len());
        }
        println!();
    }
}

#[derive(Parser)]
#[command(about = "Measure WDL cross-entropy and evaluation latency")]
struct Args {
    /// Test positions to sample before evaluator selection.
    #[arg(long)]
    test_positions: Option<usize>,
    /// Score validation WDL only.
    #[arg(long, conflicts_with = "save_baseline")]
    fast: bool,
    /// Override selected models here, falling back to weights/ for missing files.
    #[arg(long, default_value = "weights", value_name = "DIR")]
    weights: PathBuf,
    /// Show error contributions and latency per evaluator.
    #[arg(long)]
    breakdown: bool,
    /// Select checkpoints that differ from the saved baseline. For code edits, name evaluators.
    #[arg(long,conflicts_with_all=["evaluators","list","save_baseline"])]
    changed: bool,
    /// Replace the local baseline using all evaluators.
    #[arg(long, conflicts_with_all = ["evaluators", "list"])]
    save_baseline: bool,
    /// Print available evaluator names and exit.
    #[arg(long, conflicts_with = "evaluators")]
    list: bool,
    /// Exact evaluators, families (/* or -*), phases or recipes (activity, trees, rook-minor). Defaults to all.
    evaluators: Vec<String>,
}

struct Models {
    state: EvalState,
    sizes: Vec<usize>,
    uncompressed_bytes: u64,
    training: Option<Training>,
}

fn weight_path(id: EvaluatorId, weights: &Path) -> Result<PathBuf> {
    let path = id.weight_path(weights);
    if weights != Path::new("weights") && !chess_eval::Artifact::any_file_exists(&path)? {
        return Ok(id.weight_path(Path::new("weights")));
    }
    Ok(path)
}

fn load_models(
    targets: &Targets,
    weights: &Path,
    mut snapshot: Option<&mut baseline::Snapshot>,
) -> Result<Models> {
    let defaults = Path::new("weights");
    ensure!(
        weights == defaults || weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    let mut overrides = 0;
    let mut state = EvalState::empty();
    let mut uncompressed_bytes = 0;
    let mut sizes = vec![0; EvaluatorId::all().count()];
    let mut training = Training::default();
    for (id, model) in state.instances().filter(|(id, _)| targets.matches(*id)) {
        let path = weight_path(id, weights)?;
        if weights != defaults && path == id.weight_path(weights) {
            overrides += 1;
        }
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let metadata = chess_eval::Artifact::read(&path, &bytes)?;
        model
            .load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        sizes[id.index()] = bytes.len();
        uncompressed_bytes += chess_eval::uncompressed_weight_bytes(&bytes)?;
        training.add(metadata.training()?);
        if let Some(snapshot) = &mut snapshot {
            snapshot.add(id, &bytes, &metadata)?;
        }
    }
    if weights != defaults {
        println!(
            "Models overridden from {1}: {0}. Remaining models use weights/",
            overrides,
            weights.display()
        );
    }
    Ok(Models {
        state,
        sizes,
        uncompressed_bytes,
        training: training.nonempty(),
    })
}

fn main() -> Result<()> {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--timing-worker-v1")
    {
        return timing::worker();
    }
    let mut args = Args::parse();
    let full = args.evaluators.is_empty() && !args.changed;
    let selection = if args.changed {
        selection::changed(&args.weights)?
    } else {
        Targets::select(
            Task::Benchmark,
            std::mem::take(&mut args.evaluators),
            args.list,
        )?
    };
    if let Some(targets) = selection {
        run(args, targets, full)?;
    }
    Ok(())
}

fn run(args: Args, targets: Targets, full: bool) -> Result<()> {
    let Args {
        weights,
        save_baseline: save,
        fast,
        breakdown,
        test_positions,
        ..
    } = args;
    let mut snapshot = save.then(baseline::Snapshot::new).transpose()?;
    let Models {
        state,
        sizes,
        uncompressed_bytes,
        training,
    } = load_models(&targets, &weights, snapshot.as_mut())?;
    let config = Config::sample(None, test_positions)?;
    let limit = config.wdl.limit_cp;
    let comparing = !save && !fast && fs::exists(baseline::FILE)?;
    let Measurements {
        mut rows,
        selected,
        validation_blake3,
    } = score(
        &config,
        &targets,
        &state,
        fast,
        save || (comparing && !full),
    )?;
    println!("WDL cross-entropy (±{limit} cp)");
    let Some((validation_positions, wdl_nats)) = total(&rows).report() else {
        ensure!(!save && !full, "no validation positions to compare");
        return Ok(());
    };
    if fast {
        if breakdown {
            report_breakdown(&state, &rows, &[], validation_positions);
        }
        return Ok(());
    }
    let (timed, trace_blake3, trace_count) = load_trace(&targets)?;
    let costs = Costs {
        weighted_mib: weighted_mib(&rows, &sizes, validation_positions),
        uncompressed_bytes,
        training,
    };
    costs.report();
    let current = Score {
        costs,
        parquet: config.dataset.parquet,
        limit_cp: limit,
        test_positions: config.dataset.test_positions,
        trace_blake3,
        validation_blake3,
        validation_positions,
        wdl_nats,
    };
    if !comparing || !baseline::compare(&current, &weights, &timed, &selected, trace_count)? {
        let t = latency(&state, &timed);
        println!(
            "Evaluation latency: {:.2} ns/eval (search order, {} positions, median of 5 passes, MAD {:.2} ns)",
            t.median,
            timed.len(),
            t.mad
        );
    }
    if let Some(snapshot) = snapshot {
        snapshot.save(&weights, current, selected)?;
    }
    if breakdown {
        for (i, (board, _)) in timed.iter().enumerate() {
            rows[board.evaluator_id().index()].indices.push(i);
        }
        report_breakdown(&state, &rows, &timed, validation_positions);
    }
    Ok(())
}

type Trace = (Vec<(EvalBoard, bool)>, String, usize);
fn load_trace(targets: &Targets) -> Result<Trace> {
    let data = chess_benchmark::load()?;
    let records = chess_benchmark::records(&data)?;
    let count = records.len();
    let positions: Vec<_> = records
        .filter(|(board, _)| targets.matches(board.evaluator_id()))
        .collect();
    ensure!(
        !positions.is_empty(),
        "no matching evaluations in the search trace"
    );
    Ok((positions, blake3::hash(&data).to_hex().to_string(), count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_mode_cannot_save_a_baseline() {
        assert!(Args::try_parse_from(["benchmark", "--fast", "--save-baseline"]).is_err());
    }

    #[test]
    fn baseline_requires_all_evaluators() {
        for flag in ["--save-baseline", "KRvKN", "--list"] {
            assert!(Args::try_parse_from(["benchmark", "--changed", flag]).is_err());
        }
        assert!(Args::try_parse_from(["benchmark", "endgame", "--save-baseline"]).is_err());
        assert!(Args::try_parse_from(["benchmark", "--save-baseline", "--breakdown"]).is_ok());
    }

    #[test]
    fn breakdown_includes_evaluators_seen_only_in_the_replay() {
        let mut rows = [Summary::default(), Summary::default()];
        rows[0].indices.push(3);
        let groups = breakdown_rows(&rows);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].1.indices, [3]);
    }

    #[test]
    fn contributions_sum_to_selected_wdl() {
        let mut rows = [Summary::default(), Summary::default()];
        rows[0].validation.add(40.);
        for error in [10., 25., 25.] {
            rows[1].validation.add(error);
        }
        let valid = total(&rows);
        assert_eq!(valid.report(), Some((4, 25.)));
        assert_eq!(weighted_mib(&rows, &[1 << 20, 3 << 20], valid.count), 2.5);
        let groups = breakdown_rows(&rows);
        assert_eq!(
            groups
                .iter()
                .map(|(_, r)| r.validation.error / valid.count as f64)
                .collect::<Vec<_>>(),
            [15., 10.]
        );
    }

    #[test]
    fn compare_matching_samples_new_minus_old() {
        let old = Score {
            parquet: "data/positions".into(),
            test_positions: 0,
            trace_blake3: "original".into(),
            limit_cp: 300,
            validation_positions: 42,
            validation_blake3: "original".into(),
            wdl_nats: 0.75,
            costs: Costs {
                weighted_mib: 1.,
                uncompressed_bytes: 1234,
                training: None,
            },
        };
        let stored = toml::to_string(&old).unwrap();
        assert!(toml::from_str::<baseline::Baseline>(&stored).is_err());
        let mut new: Score = toml::from_str(&stored).unwrap();
        new.wdl_nats -= 0.125;
        assert_eq!(new.change(&old, true).unwrap(), -0.125);
        new.validation_blake3 = "different".into();
        assert!(new.change(&old, true).is_err());
        assert!(new.change(&old, false).is_ok());
        new.validation_blake3.clone_from(&old.validation_blake3);
        new.test_positions = 1;
        assert!(new.change(&old, true).is_err());
        new.test_positions = 0;
        new.trace_blake3 = "trace".into();
        assert_eq!(new.change(&old, true).unwrap(), -0.125);
        new.limit_cp -= 1;
        assert!(new.change(&old, true).is_err());
    }
}
