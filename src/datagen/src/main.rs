mod dataset;
mod labels;

use anyhow::{Context, Result, ensure};
use chess_benchmark::{BOOK, book, cores, stockfish_path};
use dataset::Dataset;
use labels::{Games, Labeler};
use std::{
    env,
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::Path,
    process::{Child, Command},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn start(dir: &Path, binary: &Path, openings: &Path, seconds: u64, seed: u64) -> Result<Child> {
    let cpus = cores()?;
    let log = File::create(dir.join("match.log"))?;
    println!(
        "Stockfish 19 vs Stockfish 19, 1+0.01, {} cores, {seconds}s, seed {seed}",
        cpus.len()
    );
    Ok(Command::new("timeout")
        .current_dir(dir)
        .args([
            "--signal=INT",
            "--kill-after=15s",
            &format!("{seconds}s"),
            "fastchess",
        ])
        .args([
            "-engine",
            &format!("cmd={}", binary.display()),
            "name=SF19-A",
        ])
        .args([
            "-engine",
            &format!("cmd={}", binary.display()),
            "name=SF19-B",
        ])
        .args([
            "-each",
            "proto=uci",
            "tc=1+0.01",
            "option.Threads=1",
            "option.Hash=16",
            "option.Ponder=false",
            "option.UCI_LimitStrength=false",
        ])
        .args([
            "-openings",
            &format!("file={}", openings.display()),
            "format=epd",
            "order=random",
            "-srand",
            &seed.to_string(),
        ])
        .args([
            "-games",
            "1",
            "-rounds",
            "100000",
            "-concurrency",
            &cpus.len().to_string(),
            "-use-affinity",
            &cpus.join(","),
        ])
        .args([
            "-events",
            "file=events.jsonl",
            "-pgnout",
            "file=games.pgn",
            "nodes=true",
            "-ratinginterval",
            "0",
            "-autosaveinterval",
            "0",
        ])
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?)
}

// Consume the durable stream as games finish. The writer can be between two writes at EOF.
fn collect(
    child: &mut Child,
    dir: &Path,
    base: u64,
    data: &mut Dataset,
    labeler: &mut Labeler,
) -> Result<()> {
    let mut reader = BufReader::new(File::open(dir.join("events.jsonl"))?);
    let mut games = Games::default();
    let mut line = String::new();
    let mut finished = None;
    loop {
        if reader.read_line(&mut line)? == 0 {
            if finished.is_some() {
                break;
            }
            finished = child.try_wait()?;
            thread::sleep(Duration::from_millis(50));
        } else if line.ends_with('\n') {
            let rows = games.event(&line, base)?;
            if !rows.is_empty() {
                labeler.append(data, rows)?;
            }
            line.clear();
        }
    }
    data.flush()?;
    let status = finished.unwrap();
    ensure!(
        status.success() || status.code() == Some(124),
        "Fastchess failed ({status}), see {}/match.log",
        dir.display()
    );
    ensure!(
        data.written > 0,
        "no positions collected, see {}/match.log",
        dir.display()
    );
    println!(
        "{} completed games, {} interrupted or abnormal, {} new positions",
        games.completed, games.skipped, data.written
    );
    Ok(())
}

fn main() -> Result<()> {
    let seconds: u64 = env::args()
        .nth(1)
        .unwrap_or_else(|| "1200".into())
        .parse()?;
    ensure!(seconds > 0, "duration must be positive");
    let root = Path::new("data");
    fs::create_dir_all(root.join("games"))?;
    let lock = File::create(root.join("datagen.lock"))?;
    lock.try_lock().context("datagen is already running")?;
    let mut data = Dataset::open(&root.join("positions"))?;
    let binary = stockfish_path()?;
    let mut labeler = Labeler::new(&binary)?;
    let mut openings = tempfile::Builder::new().suffix(".epd").tempfile()?;
    io::copy(&mut book()?.by_name(BOOK)?, &mut openings)?;
    let seed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let dir = root.join("games").join(seed.to_string());
    fs::create_dir(&dir)?;
    File::create(dir.join("events.jsonl"))?;
    println!("Game files: {}", dir.display());
    let now = Instant::now();
    let mut child = start(&dir, &binary, openings.path(), seconds, seed)?;
    let result = collect(&mut child, &dir, seed * 1_000_000, &mut data, &mut labeler);
    if result.is_err() && child.try_wait()?.is_none() {
        let _ = Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status();
        let _ = child.wait();
    }
    println!("Elapsed: {:.1}s", now.elapsed().as_secs_f64());
    result
}
