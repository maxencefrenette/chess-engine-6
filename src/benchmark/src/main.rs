mod cost;
mod selection;
mod timing;
use anyhow::{Context, Result, ensure};
use chess_dataset::{Config, Targets, Task};
use chess_eval::{EvalBoard, EvalState, EvaluatorId, samples};
use clap::Parser;
use cost::Costs;
use cost::Training;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use timing::latency;

const REPLAY: &str = "results/benchmark/replay";
const BASELINE: &str = "results/benchmark/baseline.toml";

#[derive(Serialize, Deserialize)]
struct Baseline {
    #[serde(flatten)]
    score: Score,
    provenance: Provenance,
    models: selection::Models,
}

#[derive(Serialize, Deserialize)]
struct Score {
    parquet: PathBuf,
    train_positions: usize,
    test_positions: usize,
    trace_blake3: Option<String>,
    limit_cp: i32,
    validation_positions: usize,
    wdl_nats: f64,
    costs: Costs,
}

#[derive(Serialize, Deserialize)]
struct Provenance {
    commit: Option<String>,
    created_utc: String,
    weights: PathBuf,
    weights_blake3: String,
    executable_blake3: String,
}

fn fingerprint(files: BTreeMap<&str, blake3::Hash>) -> blake3::Hash {
    // Stable across paths and registry reorderings.
    let mut hash = blake3::Hasher::new();
    for (name, digest) in files {
        hash.update(name.as_bytes());
        hash.update(&[0]);
        hash.update(digest.as_bytes());
    }
    hash.finalize()
}

impl Provenance {
    fn capture(
        weights: PathBuf,
        files: BTreeMap<&str, blake3::Hash>,
        executable_blake3: String,
    ) -> Self {
        let commit = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
        Self {
            commit,
            created_utc: chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now())
                .to_rfc3339(),
            weights,
            weights_blake3: fingerprint(files).to_hex().to_string(),
            executable_blake3,
        }
    }
}

impl Score {
    fn change(&self, old: &Self) -> Result<f64> {
        ensure!(
            self.parquet == old.parquet
                && self.test_positions == old.test_positions
                && self.train_positions == old.train_positions
                && self.limit_cp == old.limit_cp
                && self.validation_positions == old.validation_positions,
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

    fn report(self, label: &str) -> Option<(usize, f64)> {
        if self.count == 0 {
            println!("{label} (0 positions): n/a");
            return None;
        }
        let wdl = self.error / self.count as f64;
        println!("{label} ({} positions): {wdl:.7} nats", self.count);
        Some((self.count, wdl))
    }
}

#[derive(Default)]
struct Summary {
    training: Total,
    validation: Total,
    indices: Vec<usize>,
}

fn total(rows: &[Summary], split: impl Fn(&Summary) -> Total) -> Total {
    rows.iter().map(split).fold(Total::default(), |a, b| Total {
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
    // Preserve validation order when a replay is not available.
    boards: Vec<(EvalBoard, bool)>,
    selected: selection::Models,
}

fn score(
    config: &Config,
    targets: &Targets,
    state: &EvalState,
    trace: bool,
    hash_samples: bool,
    validation_file: Option<(&Path, Option<usize>)>,
) -> Result<Measurements> {
    let models: Vec<_> = EvaluatorId::all().map(|id| state.evaluator(id)).collect();
    let mut hashes = hash_samples.then(|| vec![blake3::Hasher::new(); models.len()]);
    let mut boards = Vec::new();
    let mut rows: Vec<_> = EvaluatorId::all().map(|_| Summary::default()).collect();
    let mut score_batch = |batch| -> Result<()> {
        let samples = samples(&batch)?;
        let validation = batch.column("validation")?.bool()?;
        let ids = batch.column("evaluator")?.u32()?;
        for ((id, valid), sample) in ids
            .no_null_iter()
            .zip(validation.no_null_iter())
            .zip(samples)
        {
            let i = id as usize;
            let row = &mut rows[i];
            let error = sample.cross_entropy(models[i], config.wdl.limit_cp);
            if !valid {
                row.training.add(error);
                continue;
            }
            row.validation.add(error);
            if let Some(hashes) = &mut hashes {
                hashes[i]
                    .update(bytemuck::bytes_of(&sample.board))
                    .update(&[sample.white_to_move as u8])
                    .update(&sample.search_cp.to_le_bytes());
            }
            if !trace {
                boards.push((sample.board, sample.white_to_move));
            }
        }
        Ok(())
    };
    if let Some((path, count)) = validation_file {
        score_batch(chess_dataset::parquet::validation_file(
            path, targets, count,
        )?)?;
    } else {
        config.for_each_batch(targets, score_batch)?;
    }
    let selected = hashes
        .map(|hashes| selection::summary(targets, &rows, hashes))
        .unwrap_or_default();
    Ok(Measurements {
        rows,
        boards,
        selected,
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

fn report_breakdown(
    state: &EvalState,
    rows: &[Summary],
    boards: &[(EvalBoard, bool)],
    n: usize,
    fast: bool,
) {
    let groups = breakdown_rows(rows);
    let width = groups
        .iter()
        .map(|(id, _)| id.name().len())
        .max()
        .unwrap_or(0)
        .max(9);
    println!(
        "\nValidation by evaluator (contribution to selected WDL, latency measured separately)"
    );
    println!(
        "{:<width$} {:>9} {:>8} {:>10} {:>9} {:>15} {:>10}",
        "Evaluator", "Positions", "Share", "WDL (nats)", "ns/eval", "Contribution", "Timed"
    );
    for (id, row) in groups {
        let name = id.name();
        let group: Vec<_> = row.indices.iter().map(|&j| boards[j]).collect();
        let Total { count, error } = row.validation;
        let share = count as f64 * 100. / n as f64;
        let wdl = if count == 0 {
            "n/a".to_owned()
        } else {
            format!("{:.7}", error / count as f64)
        };
        let contribution = error / n as f64;
        let calls = group.len();
        let ns = if calls == 0 {
            "n/a".to_owned()
        } else {
            format!("{:.1}", latency(state, &group, fast).median)
        };
        println!(
            "{name:<width$} {count:>9} {share:>7.3}% {wdl:>10} {ns:>9} {contribution:>15.9} {calls:>10}"
        );
    }
}

#[derive(Parser)]
#[command(about = "Measure WDL cross-entropy and evaluation latency")]
struct Args {
    /// Training positions to sample before evaluator selection.
    #[arg(long)]
    train_positions: Option<usize>,
    /// Test positions to sample before evaluator selection.
    #[arg(long)]
    test_positions: Option<usize>,
    /// Score a standalone datagen Parquet file in fast mode.
    #[arg(long, value_name="FILE", conflicts_with_all = ["save_baseline","trace_only","train_positions"])]
    validation: Option<PathBuf>,
    /// Score validation only and time one pass.
    #[arg(long, conflicts_with = "save_baseline")]
    fast: bool,
    /// Measure latency in captured Stockfish search order.
    #[arg(long)]
    trace: bool,
    /// Replay the trace without opening Parquet.
    #[arg(long, conflicts_with_all = ["save_baseline", "breakdown", "train_positions", "test_positions"])]
    trace_only: bool,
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
    /// Evaluators, families, phases or training recipes (activity, trees, rook-minor). Defaults to all.
    evaluators: Vec<String>,
}

struct Models {
    state: EvalState,
    sizes: Vec<usize>,
    uncompressed_bytes: u64,
    training: Option<Training>,
    provenance: Option<Provenance>,
    files: BTreeMap<&'static str, blake3::Hash>,
}

fn weight_path(id: EvaluatorId, weights: &Path) -> Result<PathBuf> {
    let path = id.weight_path(weights);
    if weights != Path::new("weights")
        && !path.try_exists()?
        && !path.is_symlink()
        && !path.with_extension("toml").try_exists()?
    {
        return Ok(id.weight_path(Path::new("weights")));
    }
    Ok(path)
}

fn load_models(targets: &Targets, weights: &Path, snapshot: Option<&Path>) -> Result<Models> {
    let defaults = std::path::Path::new("weights");
    ensure!(
        weights == defaults || weights.is_dir(),
        "missing weights directory {}",
        weights.display()
    );
    let mut overrides = 0;
    let mut state = EvalState::empty();
    let mut uncompressed_bytes = 0;
    let mut sizes = vec![0; EvaluatorId::all().count()];
    let mut files = BTreeMap::new();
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
        if let Some(dir) = snapshot {
            let output = id.weight_path(&dir.join("weights"));
            fs::create_dir_all(output.parent().unwrap())?;
            fs::write(output.with_extension("toml"), toml::to_string(&metadata)?)?;
            fs::write(output, &bytes)?;
            files.insert(id.name(), blake3::Hash::from_hex(&metadata.hash)?);
        }
    }
    if weights != defaults {
        println!(
            "Models overridden from {1}: {0}. Remaining models use weights/",
            overrides,
            weights.display()
        );
    }
    let provenance = if let Some(dir) = snapshot {
        let exe = dir.join("benchmark");
        fs::copy(std::env::current_exe()?, &exe)?;
        let digest = blake3::hash(&fs::read(&exe)?).to_hex().to_string();
        Some(Provenance::capture(
            weights.to_owned(),
            files.clone(),
            digest,
        ))
    } else {
        None
    };
    Ok(Models {
        state,
        sizes,
        uncompressed_bytes,
        training: training.nonempty(),
        provenance,
        files,
    })
}

fn measure(state: &EvalState, positions: &[(EvalBoard, bool)], trace: bool, fast: bool) {
    let t = latency(state, positions, fast);
    let source = if trace { "search order" } else { "validation" };
    let info = if fast {
        "1 pass".to_string()
    } else {
        format!("median of 5 passes, MAD {:.2} ns", t.mad)
    };
    println!(
        "Evaluation latency: {:.2} ns/eval ({source}, {} positions, {info})",
        t.median,
        positions.len()
    );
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
        trace,
        trace_only,
        fast,
        breakdown,
        train_positions,
        test_positions,
        validation,
        ..
    } = args;
    let fast = fast || validation.is_some();
    let snapshot = if save {
        fs::create_dir_all("results/benchmark")?;
        Some(tempfile::tempdir_in("results/benchmark")?)
    } else {
        None
    };
    let Models {
        state,
        sizes,
        uncompressed_bytes,
        training,
        provenance,
        files,
    } = load_models(&targets, &weights, snapshot.as_ref().map(|d| d.path()))?;
    let (positions, trace_blake3, trace_count) = if trace || trace_only {
        load_trace(&targets)?
    } else {
        (vec![], None, 0)
    };
    if trace_only {
        measure(&state, &positions, true, fast);
        return Ok(());
    }
    let mut config = Config::sample(train_positions, test_positions)?;
    config.dataset.validation_only = fast;
    let limit = config.wdl.limit_cp;
    let comparing = !save && !fast && fs::exists(BASELINE)?;
    let started = std::time::Instant::now();
    let Measurements {
        mut rows,
        boards,
        selected,
    } = score(
        &config,
        &targets,
        &state,
        trace,
        save || (comparing && !full),
        validation.as_deref().map(|file| (file, test_positions)),
    )?;
    if fast {
        println!(
            "Validation read and score: {:.1} ms",
            started.elapsed().as_secs_f64() * 1000.
        );
    }
    println!("WDL cross-entropy (±{limit} cp)");
    if !fast {
        total(&rows, |r| r.training).report("Training");
    }
    let Some((validation_positions, wdl_nats)) =
        total(&rows, |r| r.validation).report("Validation")
    else {
        ensure!(!save && !full, "no validation positions to compare");
        println!("Evaluation latency: n/a");
        return Ok(());
    };
    let timed = if trace { &positions } else { &boards };
    let costs = Costs {
        weighted_mib: weighted_mib(&rows, &sizes, validation_positions),
        uncompressed_bytes,
        training,
    };
    costs.report();
    let current = Score {
        costs,
        parquet: config.dataset.parquet,
        train_positions: config.dataset.train_positions,
        limit_cp: limit,
        test_positions: config.dataset.test_positions,
        trace_blake3,
        validation_positions,
        wdl_nats,
    };
    if !comparing || !compare(&current, &weights, timed, &selected, trace_count)? {
        measure(&state, timed, trace, fast);
    }
    if let (Some(dir), Some(provenance)) = (snapshot, provenance) {
        save_baseline(current, provenance, selected, files, dir)?;
    }
    if breakdown {
        for (i, (board, _)) in timed.iter().enumerate() {
            rows[board.evaluator_id().index()].indices.push(i);
        }
        report_breakdown(&state, &rows, timed, validation_positions, fast);
    }
    Ok(())
}

fn save_baseline(
    score: Score,
    provenance: Provenance,
    mut models: selection::Models,
    files: BTreeMap<&str, blake3::Hash>,
    dir: tempfile::TempDir,
) -> Result<()> {
    for (name, digest) in files {
        models.get_mut(name).unwrap().weights = Some(digest.to_hex().to_string());
    }
    let baseline = Baseline {
        score,
        provenance,
        models,
    };
    let text = toml::to_string(&baseline)?;
    let previous = tempfile::tempdir_in("results/benchmark")?;
    if fs::exists(REPLAY)? {
        fs::rename(REPLAY, previous.path().join("replay"))?;
    }
    fs::rename(dir.path(), REPLAY)?;
    fs::write(BASELINE, text)?;
    println!("Saved {BASELINE} and replay files");
    Ok(())
}

type Trace = (Vec<(EvalBoard, bool)>, Option<String>, usize);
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
    Ok((
        positions,
        Some(blake3::hash(&data).to_hex().to_string()),
        count,
    ))
}

fn compare(
    current: &Score,
    weights: &Path,
    timed: &[(EvalBoard, bool)],
    selected: &selection::Models,
    trace_count: usize,
) -> Result<bool> {
    let Ok(mut old) = toml::from_str::<Baseline>(&fs::read_to_string(BASELINE)?) else {
        println!("Skipping Elo estimate: incompatible baseline, use --save-baseline to refresh");
        return Ok(false);
    };
    let mut share = 1.;
    if !selected.is_empty() {
        share = current.validation_positions as f64 / old.score.validation_positions as f64;
        if let Err(reason) = old.restrict(selected) {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    }
    let nats = match current.change(&old.score) {
        Ok(value) => value,
        Err(reason) => {
            println!("Skipping Elo estimate: {reason}");
            return Ok(false);
        }
    };
    let p = &old.provenance;
    println!(
        "Baseline: {} at {}, {} ({})",
        p.commit.as_deref().unwrap_or("unknown commit"),
        p.created_utc,
        p.weights.display(),
        p.weights_blake3
    );
    let time_share = if trace_count > 0 {
        timed.len() as f64 / trace_count as f64
    } else {
        share
    };
    if !selected.is_empty() {
        println!(
            "Projected overall impact assuming unchanged behavior elsewhere ({:.4}% validation, {:.4}% timing)",
            share * 100.,
            time_share * 100.
        );
    }
    // The baseline stores model costs and validation loss. Both timing
    // workers receive the same positions from the current run.
    if current.trace_blake3 != old.score.trace_blake3 {
        let source = if trace_count > 0 {
            "on the current search trace"
        } else {
            "in validation order"
        };
        println!("Timing both builds {source}");
    }
    let delta = timing::paired(weights, timed, p, selected)?;
    current.costs.compare(
        &old.score.costs,
        nats * share,
        delta.scaled(time_share),
        share,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_validation_supports_subsampling_and_protects_the_baseline() {
        let parse =
            |flag| Args::try_parse_from(["benchmark", "--validation", "test.parquet", flag]);
        assert!(parse("--save-baseline").is_err());
        assert!(parse("--trace-only").is_err());
        assert!(parse("--train-positions=100").is_err());
        assert_eq!(
            parse("--test-positions=8192").unwrap().test_positions,
            Some(8192)
        );
    }

    #[test]
    fn fingerprint_tracks_file_contents_and_ignores_directory() {
        let capture = |dir: &str, contents: &[u8]| {
            Provenance::capture(
                dir.into(),
                BTreeMap::from([("endgame/KRvKB", blake3::hash(contents))]),
                String::new(),
            )
            .weights_blake3
        };
        let original = capture("weights", b"first");
        assert_eq!(original, capture("results/copy", b"first"));
        assert_ne!(original, capture("weights", b"second"));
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
        rows[0].training = Total {
            count: 100,
            error: 200.,
        };
        rows[0].validation.add(40.);
        for error in [10., 25., 25.] {
            rows[1].validation.add(error);
        }
        let valid = total(&rows, |r| r.validation);
        assert_eq!(valid.report("Validation"), Some((4, 25.)));
        assert_eq!(
            total(&rows, |r| r.training).report("Training"),
            Some((100, 2.))
        );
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
            train_positions: 100,
            test_positions: 0,
            trace_blake3: None,
            limit_cp: 300,
            validation_positions: 42,
            wdl_nats: 0.75,
            costs: Costs {
                weighted_mib: 1.,
                uncompressed_bytes: 1234,
                training: None,
            },
        };
        let stored = toml::to_string(&old).unwrap();
        assert!(toml::from_str::<Baseline>(&stored).is_err());
        let mut new: Score = toml::from_str(&stored).unwrap();
        new.wdl_nats -= 0.125;
        assert_eq!(new.change(&old).unwrap(), -0.125);
        new.test_positions = 1;
        assert!(new.change(&old).is_err());
        new.test_positions = 0;
        new.trace_blake3 = Some("trace".into());
        assert_eq!(new.change(&old).unwrap(), -0.125);
        new.train_positions += 1;
        assert!(new.change(&old).is_err());
        new.train_positions = old.train_positions;
        new.limit_cp -= 1;
        assert!(new.change(&old).is_err());
    }
}
