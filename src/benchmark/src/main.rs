mod baseline;
mod cost;
mod selection;
mod timing;
use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task};
use chess_eval::{EvalState, EvaluatorId, Sample, samples};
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
    fn change(&self, old: &Self) -> Result<f64> {
        ensure!(
            self.parquet == old.parquet
                && self.test_positions == old.test_positions
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions
                && self.validation_blake3 == old.validation_blake3,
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
    timing: timing::Group,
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

struct Validation {
    samples: Vec<Sample>,
    routes: Vec<u16>,
    hash: String,
}

impl Validation {
    fn load(config: &Config, targets: &Targets) -> Result<Self> {
        let mut hash = blake3::Hasher::new();
        let mut rows = Vec::new();
        let mut routes = Vec::new();
        config.for_each_validation_batch(targets, |batch| {
            let ids = batch.column("evaluator")?.u32()?;
            for (id, sample) in ids.no_null_iter().zip(samples(&batch)?) {
                hash.update(bytemuck::bytes_of(&sample.board))
                    .update(&[sample.white_to_move as u8])
                    .update(&sample.search_cp.to_le_bytes())
                    .update(&sample.units_per_pawn.to_le_bytes());
                routes.push(id.try_into()?);
                rows.push(sample);
            }
            Ok(())
        })?;
        Ok(Self {
            samples: rows,
            routes,
            hash: hash.finalize().to_string(),
        })
    }
}

fn breakdown_rows(rows: &[Summary]) -> Vec<(EvaluatorId, &Summary)> {
    let mut groups: Vec<_> = EvaluatorId::all()
        .zip(rows)
        .filter(|(_, row)| row.validation.count > 0 || !row.timing.positions.is_empty())
        .collect();
    groups.sort_unstable_by(|(a, x), (b, y)| {
        y.validation
            .error
            .total_cmp(&x.validation.error)
            .then_with(|| a.name().cmp(b.name()))
    });
    groups
}

fn report_breakdown(state: &EvalState, rows: &[Summary], fast: bool, n: usize) {
    let groups = breakdown_rows(rows);
    let width = groups
        .iter()
        .map(|(id, _)| id.name().len())
        .max()
        .unwrap_or(0)
        .max(9);
    println!("\nValidation by evaluator");
    let timing = if fast {
        ""
    } else {
        "   ns/eval      Timed  Match calls"
    };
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
            let group = &row.timing.positions;
            let ns = if group.is_empty() {
                "n/a".to_owned()
            } else {
                format!("{:.1}", latency(state, group).median)
            };
            print!(" {ns:>9} {:>10} {:>12}", group.len(), row.timing.calls);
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
    /// Select changed checkpoints and routes. For code edits, name evaluators.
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
        .is_some_and(|arg| arg == "--timing-worker-v2")
    {
        return timing::worker();
    }
    let mut args = Args::parse();
    if let Some(targets) = Targets::select(
        Task::Benchmark,
        std::mem::take(&mut args.evaluators),
        args.list,
    )? {
        run(args, targets)?;
    }
    Ok(())
}

struct Traces {
    timing: Vec<u8>,
    frequency: Vec<u8>,
    hash: String,
}

impl Traces {
    fn load(routes: &mut Vec<u16>) -> Result<Self> {
        let timing = chess_benchmark::load()?;
        let frequency =
            fs::read(chess_benchmark::FREQUENCY).context("run mise run capture-trace")?;
        let mut hash = blake3::Hasher::new();
        for bytes in [&timing, &frequency] {
            hash.update(blake3::hash(bytes).as_bytes());
            for (board, _) in chess_benchmark::records(bytes)? {
                routes.push(board.evaluator_id().index().try_into()?);
            }
        }
        Ok(Self {
            timing,
            frequency,
            hash: hash.finalize().to_string(),
        })
    }

    fn group(&self, routes: &[u16], selected: &[bool], rows: &mut [Summary]) -> Result<f64> {
        let timing = chess_benchmark::records(&self.timing)?;
        let (ids, freq) = routes.split_at(timing.len());
        for (&i, board) in ids.iter().zip(timing) {
            if selected[i as usize] {
                rows[i as usize].timing.positions.push(board);
            }
        }
        // Rare routes missed by stratification can still be timed on their match calls.
        let missing: Vec<_> = rows.iter().map(|r| r.timing.positions.is_empty()).collect();
        let mut count = 0;
        for (&i, board) in freq.iter().zip(chess_benchmark::records(&self.frequency)?) {
            let i = i as usize;
            if selected[i] {
                let group = &mut rows[i].timing;
                group.calls += 1;
                count += 1;
                if missing[i] {
                    group.positions.push(board);
                }
            }
        }
        Ok(count as f64 / freq.len() as f64)
    }
}

struct Plan {
    old: Option<baseline::Baseline>,
    samples: Vec<Sample>,
    hash: String,
    positions: selection::Positions,
    traces: Option<Traces>,
    selected: selection::Names,
    mask: Vec<bool>,
    targets: Targets,
}

fn plan(args: &Args, targets: Targets, config: &Config) -> Result<Option<Plan>> {
    let mut old =
        if args.changed || (!args.save_baseline && !args.fast && fs::exists(baseline::FILE)?) {
            Some(baseline::load()?)
        } else {
            None
        };
    let all = Targets::default();
    let validation = Validation::load(config, if old.is_some() { &all } else { &targets })?;
    let n = validation.samples.len();
    let mut positions = selection::Positions {
        routes: validation.routes,
        losses: Vec::new(),
    };
    let traces = (!args.fast || args.changed)
        .then(|| Traces::load(&mut positions.routes))
        .transpose()?;
    let names: Vec<_> = EvaluatorId::all().map(|id| id.name()).collect();
    let mut selected: selection::Names = if args.changed {
        old.as_ref().unwrap().changed(&args.weights)?
    } else {
        EvaluatorId::all()
            .filter(|&id| targets.matches(id))
            .map(|id| id.name().to_owned())
            .collect()
    };
    if let Some(saved) = &old
        && (saved.score.validation_blake3 != validation.hash
            || saved.score.validation_positions != n
            || saved.score.trace_blake3 != traces.as_ref().unwrap().hash
            || saved.score.limit_cp != config.wdl.limit_cp
            || saved.score.parquet != config.dataset.parquet
            || saved.score.test_positions != config.dataset.test_positions)
    {
        ensure!(
            !args.changed,
            "validation or trace changed, refresh with --save-baseline"
        );
        println!("Skipping Elo estimate because the validation sample or traces changed");
        old = None;
    }
    if let Some(old) = &mut old {
        let previous = selection::Positions::load(old, positions.routes.len())?;
        if !args.changed && selected.len() == names.len() {
            selected.extend(old.models.iter().map(|m| m.name.clone()));
        }
        let before = selected.len();
        selection::expand(
            &mut selected,
            args.changed,
            &old.models,
            &names,
            &previous.routes,
            &positions.routes,
        )?;
        if selected.is_empty() {
            println!("No checkpoints or sampled routes changed since the baseline.");
            return Ok(None);
        }
        if args.changed || selected.len() != before {
            println!(
                "Affected evaluators: {}",
                selected.iter().cloned().collect::<Vec<_>>().join(", ")
            );
        }
        if !args.fast {
            old.restrict(&selected, &previous)?;
        }
    }
    let mask: Vec<_> = names.iter().map(|name| selected.contains(*name)).collect();
    let ids: Vec<_> = EvaluatorId::all().filter(|id| mask[id.index()]).collect();
    ensure!(!ids.is_empty(), "no current evaluators selected");
    let targets = if ids.len() == names.len() {
        Targets::default()
    } else {
        Targets::exact(ids)
    };
    Ok(Some(Plan {
        old,
        samples: validation.samples,
        hash: validation.hash,
        positions,
        traces,
        selected,
        mask,
        targets,
    }))
}

fn run(args: Args, targets: Targets) -> Result<()> {
    let config = Config::sample(None, args.test_positions)?;
    let limit = config.wdl.limit_cp;
    let Some(Plan {
        old,
        samples,
        hash,
        mut positions,
        traces,
        selected,
        mask,
        targets,
    }) = plan(&args, targets, &config)?
    else {
        return Ok(());
    };
    let n = samples.len();
    let Args {
        weights,
        save_baseline: save,
        fast,
        breakdown,
        ..
    } = args;
    let mut snapshot = save.then(baseline::Snapshot::new).transpose()?;
    let Models {
        state,
        sizes,
        uncompressed_bytes,
        training,
    } = load_models(&targets, &weights, snapshot.as_mut())?;
    let models: Vec<_> = EvaluatorId::all().map(|id| state.evaluator(id)).collect();
    let mut rows: Vec<_> = EvaluatorId::all().map(|_| Summary::default()).collect();
    for (&id, sample) in positions.routes.iter().zip(samples) {
        let i = id as usize;
        if mask[i] {
            let loss = sample.cross_entropy(models[i], limit);
            rows[i].validation.add(loss);
            if save {
                positions.losses.push(loss);
            }
        }
    }
    println!("WDL cross-entropy (±{limit} cp)");
    let result = total(&rows).report();
    if fast {
        if breakdown {
            report_breakdown(&state, &rows, true, total(&rows).count.max(1));
        }
        return Ok(());
    }
    let (validation_positions, wdl_nats) = result.unwrap_or_default();
    ensure!(!save || validation_positions > 0, "empty validation sample");
    let traces = traces.unwrap();
    let time_share = traces.group(&positions.routes[n..], &mask, &mut rows)?;
    let costs = Costs {
        weighted_mib: weighted_mib(&rows, &sizes, validation_positions.max(1)),
        uncompressed_bytes,
        training,
    };
    costs.report();
    let current = Score {
        costs,
        parquet: config.dataset.parquet,
        limit_cp: limit,
        test_positions: config.dataset.test_positions,
        trace_blake3: traces.hash,
        validation_blake3: hash,
        validation_positions,
        wdl_nats,
    };
    if breakdown {
        report_breakdown(&state, &rows, false, validation_positions.max(1));
    }
    let mut groups: Vec<_> = rows.into_iter().map(|row| row.timing).collect();
    if time_share == 0. {
        println!("No sampled match calls. Reporting local trace latency with zero overall weight.");
        for group in &mut groups {
            group.calls = group.positions.len();
        }
    }
    if let Some(old) = old {
        baseline::compare(
            &old,
            &current,
            &weights,
            &groups,
            &selected,
            validation_positions as f64 / n as f64,
            time_share,
        )?;
    } else if groups.iter().any(|g| g.calls > 0) {
        println!(
            "Evaluation latency: {:.2} ns/eval",
            timing::weighted(&state, &groups)
        );
    }
    if let Some(snapshot) = snapshot {
        snapshot.save(&weights, current, &positions)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_is_independent_of_stratification_and_covers_missing_routes() {
        fn trace(boards: &[u64]) -> Vec<u8> {
            let mut data = chess_benchmark::HEADER.to_vec();
            for &white in boards {
                let board = chess_eval::EvalBoard {
                    white,
                    ..bytemuck::Zeroable::zeroed()
                };
                data.extend_from_slice(bytemuck::bytes_of(&board));
                data.push(1);
            }
            data
        }
        let traces = Traces {
            timing: trace(&[1, 2, 3]),
            frequency: trace(&[4, 5, 6, 7]),
            hash: String::new(),
        };
        let mut rows = [Summary::default(), Summary::default(), Summary::default()];
        let share = traces
            .group(&[0, 0, 0, 1, 0, 1, 2], &[true, true, false], &mut rows)
            .unwrap();
        assert_eq!(share, 0.75);
        assert_eq!(rows[0].timing.calls, 1);
        assert_eq!(rows[0].timing.positions.len(), 3);
        assert_eq!(rows[1].timing.calls, 2);
        assert_eq!(rows[1].timing.positions[1].0.white, 6);
        assert_eq!(rows[2].timing.calls, 0);
    }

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
        rows[0]
            .timing
            .positions
            .push((bytemuck::Zeroable::zeroed(), true));
        let groups = breakdown_rows(&rows);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].1.timing.positions.len(), 1);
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
        assert_eq!(new.change(&old).unwrap(), -0.125);
        new.validation_blake3 = "different".into();
        assert!(new.change(&old).is_err());

        new.validation_blake3.clone_from(&old.validation_blake3);
        new.test_positions = 1;
        assert!(new.change(&old).is_err());
        new.test_positions = 0;
        new.trace_blake3 = "trace".into();
        assert_eq!(new.change(&old).unwrap(), -0.125);
        new.limit_cp -= 1;
        assert!(new.change(&old).is_err());
    }
}
