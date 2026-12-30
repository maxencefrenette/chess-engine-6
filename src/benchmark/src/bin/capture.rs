use anyhow::{Result, ensure};
use chess_benchmark::{HEADER, TRACE, records};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
};

const ROOTS: &[&str] = &[
    "startpos",
    "fen r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 w - - 0 1",
    "fen 3r2k1/pp3ppp/2b1p3/8/2P5/2B1P3/PP3PPP/3R2K1 w - - 0 1",
    "fen 6k1/pp3pp1/4p2p/2r5/8/2P1P2P/PP3PP1/4R1K1 w - - 0 1",
    "fen 3r2k1/1p2qppp/2p5/p3n3/4P3/1P4P1/P1Q2PBP/3R2K1 w - - 0 1",
    "fen 1r3rk1/2p1qpbp/p1np2p1/1p2p3/4P3/1PNP1NP1/P1P1QPBP/R4RK1 w - - 0 1",
    "fen 6k1/pp3ppp/2n1p3/8/8/2B1P3/PP3PPP/6K1 w - - 0 1",
    "fen 4k3/6p1/3q4/4P3/8/4K3/1Q3P2/8 w - - 0 1",
    "fen 3r2k1/5pp1/2n4p/8/8/2B1P2P/5PP1/3R2K1 w - - 0 1",
    "fen 6k1/4r3/5p2/4P3/3K3P/8/4R3/8 w - - 0 1",
];

#[derive(serde::Deserialize)]
struct Config {
    capture: Capture,
}

#[derive(serde::Deserialize)]
struct Capture {
    movetime_ms: std::num::NonZeroU32,
}

fn main() -> Result<()> {
    ensure!(
        std::env::args_os().len() == 1,
        "capture takes no arguments, set capture.movetime_ms in config/eval.toml"
    );
    let config: Config = toml::from_str(&fs::read_to_string("config/eval.toml")?)?;
    let movetime_ms = config.capture.movetime_ms;
    fs::create_dir_all("data")?;
    let dir = tempfile::tempdir_in("data")?;
    let path = dir.path().join("search.trace");
    fs::write(&path, HEADER)?;
    let mut engine = Command::new(fs::canonicalize("build/stockfish-capture")?)
        .current_dir(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = engine.stdin.take().unwrap();
    let mut output = BufReader::new(engine.stdout.take().unwrap()).lines();
    writeln!(input, "setoption name Threads value 1")?;
    for root in ROOTS {
        writeln!(
            input,
            "ucinewgame\nposition {root}\ngo movetime {movetime_ms}"
        )?;
        loop {
            let Some(line) = output.next() else {
                anyhow::bail!("search ended early ({})", engine.wait()?);
            };
            if line?.starts_with("bestmove ") {
                break;
            }
        }
    }
    writeln!(input, "quit")?;
    ensure!(engine.wait()?.success(), "capture failed");
    let count = records(&fs::read(&path)?)?.len();
    fs::rename(path, TRACE)?;
    println!(
        "Saved {count} evaluations from {} searches to {TRACE}",
        ROOTS.len()
    );
    Ok(())
}
