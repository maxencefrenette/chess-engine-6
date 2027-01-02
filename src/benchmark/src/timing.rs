//! Pass the candidate's exact sequence to the saved executable once. Only the
//! evaluation loop is timed, never process startup, loading or pipe traffic.
use super::baseline;
use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, EvalState, chess_evaluate};
use std::{
    hint::black_box,
    io::{BufWriter, Read, Write},
    process::{Command, Stdio},
    time::Instant,
};

type Positions = [(EvalBoard, bool)];
const PAIRS: usize = 6;

#[derive(Default)]
pub struct Group {
    pub positions: Vec<(EvalBoard, bool)>,
    pub calls: usize,
}

pub fn weighted(state: &EvalState, groups: &[Group]) -> f64 {
    let mut sum = 0.;
    let mut total = 0;
    for g in groups.iter().filter(|g| g.calls > 0) {
        sum += pass(state, &g.positions) * g.calls as f64;
        total += g.calls;
    }
    sum / total.max(1) as f64
}

fn pass(state: &EvalState, positions: &Positions) -> f64 {
    let repeats = 1_024usize.div_ceil(positions.len());
    let start = Instant::now();
    for _ in 0..repeats {
        for (board, white) in positions {
            black_box(chess_evaluate(state, black_box(board), *white));
        }
    }
    start.elapsed().as_nanos() as f64 / (repeats * positions.len()) as f64
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub median: f64,
    pub mad: f64,
    pub min: f64,
    pub max: f64,
}

impl Timing {
    pub fn scaled(self, share: f64) -> Self {
        Self {
            median: self.median * share,
            mad: self.mad * share,
            min: self.min * share,
            max: self.max * share,
        }
    }
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2] + times[(times.len() - 1) / 2]) / 2.
}

fn summarize(mut times: Vec<f64>) -> Timing {
    let center = median(&mut times);
    let (min, max) = (times[0], times[times.len() - 1]);
    for t in &mut times {
        *t = (*t - center).abs();
    }
    Timing {
        median: center,
        min,
        max,
        mad: median(&mut times),
    }
}

pub fn latency(state: &EvalState, positions: &Positions) -> Timing {
    summarize((0..5).map(|_| pass(state, positions)).collect())
}

pub fn worker() -> Result<()> {
    let weights = std::env::args_os().nth(2).context("missing weights")?;
    let expected = std::env::args().nth(3).filter(|s| !s.is_empty());
    let selected: std::collections::BTreeSet<_> = std::env::args().skip(4).collect();
    let mut state = EvalState::empty();
    let mut files = std::collections::BTreeMap::new();
    for (id, model) in state
        .instances()
        .filter(|(id, _)| selected.is_empty() || selected.contains(id.name()))
    {
        let bytes = std::fs::read(super::weight_path(id, weights.as_ref())?)?;
        if expected.is_some() {
            files.insert(id.name(), blake3::hash(&bytes));
        }
        model.load_bytes(&bytes)?;
    }
    if let Some(expected) = expected {
        ensure!(
            baseline::fingerprint(files) == blake3::Hash::from_hex(&expected)?,
            "baseline weights changed"
        );
    }
    let mut input = std::io::stdin().lock();
    let mut read_size = || -> Result<usize> {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes) as usize)
    };
    let count = read_size()?;
    let sizes = (0..count)
        .map(|_| Ok((read_size()?, read_size()?)))
        .collect::<Result<Vec<_>>>()?;
    let mut groups = Vec::new();
    for (calls, len) in sizes {
        let mut data = vec![0; len];
        input.read_exact(&mut data)?;
        let positions: Vec<_> = chess_benchmark::records(&data)?.collect();
        ensure!(
            positions
                .iter()
                .all(|(board, _)| selected.contains(board.evaluator_id().name())),
            "missing replay model"
        );
        groups.push(Group { calls, positions });
    }
    let mut out = std::io::stdout().lock();
    while input.read(&mut [0])? != 0 {
        out.write_all(&weighted(&state, &groups).to_le_bytes())?;
        out.flush()?;
    }
    Ok(())
}

struct Worker(std::process::Child);

impl Worker {
    fn start(command: &mut Command, groups: &[Group]) -> Result<Self> {
        let mut worker = Self(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        {
            let mut input = BufWriter::new(worker.0.stdin.as_mut().unwrap());
            let active: Vec<_> = groups.iter().filter(|g| g.calls > 0).collect();
            input.write_all(&(active.len() as u64).to_le_bytes())?;
            for group in &active {
                let len =
                    chess_benchmark::HEADER.len() + group.positions.len() * chess_benchmark::RECORD;
                input.write_all(&(group.calls as u64).to_le_bytes())?;
                input.write_all(&(len as u64).to_le_bytes())?;
            }
            for group in active {
                input.write_all(chess_benchmark::HEADER)?;
                for (board, white) in &group.positions {
                    input.write_all(bytemuck::bytes_of(board))?;
                    input.write_all(&[*white as u8])?;
                }
            }
            input.flush()?;
        }
        Ok(worker)
    }

    fn measure(&mut self) -> Result<f64> {
        self.0.stdin.as_mut().unwrap().write_all(&[1])?;
        let mut bytes = [0; 8];
        self.0.stdout.as_mut().unwrap().read_exact(&mut bytes)?;
        Ok(f64::from_le_bytes(bytes))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.0.stdin.take();
        let _ = self.0.wait();
    }
}

pub fn paired(
    weights: &std::path::Path,
    groups: &[Group],
    old: &baseline::Baseline,
    selected: &super::selection::Names,
) -> Result<Timing> {
    let baseline = &old.provenance;
    let exe = std::path::Path::new(baseline::REPLAY).join("benchmark");
    ensure!(
        blake3::hash(&std::fs::read(&exe)?) == blake3::Hash::from_hex(&baseline.executable_blake3)?,
        "baseline executable changed, refresh with --save-baseline"
    );
    let mut reference = Worker::start(
        Command::new(exe.canonicalize()?)
            .current_dir(baseline::REPLAY)
            .args(["--timing-worker-v2", "weights", &baseline.weights_blake3])
            .args(old.models.iter().map(|m| &m.name)),
        groups,
    )?;
    let mut candidate = Worker::start(
        Command::new(std::env::current_exe()?)
            .arg("--timing-worker-v2")
            .arg(weights)
            .arg("")
            .args(selected),
        groups,
    )?;
    #[cfg(target_os = "linux")]
    {
        use rustix::thread::{CpuSet, sched_getcpu, sched_setaffinity};
        let mut cpu = CpuSet::new();
        cpu.set(sched_getcpu());
        for child in [&reference, &candidate] {
            sched_setaffinity(rustix::thread::Pid::from_raw(child.0.id() as i32), &cpu)?;
        }
    }
    let (new, old, delta) = alternate(|| candidate.measure(), || reference.measure())
        .context("replay failed, refresh with --save-baseline")?;
    println!(
        "Latency ({PAIRS} alternating pairs, {} positions, median ± MAD in ns/eval)",
        groups
            .iter()
            .filter(|g| g.calls > 0)
            .map(|g| g.positions.len())
            .sum::<usize>()
    );
    for (label, t) in [
        ("Candidate", new),
        ("Baseline", old),
        ("Paired change", delta),
    ] {
        println!("{label:<16} {:>8.2} ± {:.2}", t.median, t.mad);
    }
    println!(
        "Paired range: {:+.2} to {:+.2} ns/eval",
        delta.min, delta.max
    );
    Ok(delta)
}

fn alternate(
    mut candidate: impl FnMut() -> Result<f64>,
    mut baseline: impl FnMut() -> Result<f64>,
) -> Result<(Timing, Timing, Timing)> {
    // Warm both working sets, then balance which version goes first.
    baseline()?;
    candidate()?;
    let mut new = Vec::new();
    let mut old = Vec::new();
    for i in 0..PAIRS {
        if i % 2 == 0 {
            old.push(baseline()?);
            new.push(candidate()?);
        } else {
            new.push(candidate()?);
            old.push(baseline()?);
        }
    }
    let differences = new.iter().zip(&old).map(|(n, o)| n - o).collect();
    Ok((summarize(new), summarize(old), summarize(differences)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn pairs_balance_order_exclude_warmup_and_subtract_before_aggregation() {
        let order = RefCell::new(String::new());
        let mut candidate = [500., 10., 20., 30., 40., 50., 60.].into_iter();
        let mut baseline = [999., 9., 18., 27., 36., 49., 100.].into_iter();
        let (new, old, d) = alternate(
            || {
                order.borrow_mut().push('C');
                Ok(candidate.next().unwrap())
            },
            || {
                order.borrow_mut().push('B');
                Ok(baseline.next().unwrap())
            },
        )
        .unwrap();
        assert_eq!(order.into_inner(), "BCBCCBBCCBBCCB");
        assert_eq!((new.median, old.median), (35., 31.5));
        assert_eq!((d.median, d.mad, d.min, d.max), (1.5, 1., -40., 4.));
    }
}
