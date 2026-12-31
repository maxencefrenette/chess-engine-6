use anyhow::{Context, Result, ensure};
use chess_benchmark::{HEADER, TRACE, records, search};
use clap::Parser;
use shakmaty::{EnPassantMode, fen::Fen};
use std::{fs, path::Path};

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

#[derive(Parser)]
struct Args {
    /// Sample roots from a Fastchess games.pgn file from a previous match.
    #[arg(long)]
    games: Option<std::path::PathBuf>,
}

// Replay Fastchess's annotated SAN lines, then sample roots at even intervals
// of Rust-side search work. Each root still uses capture.movetime_ms.
fn match_roots(text: &str, count: usize) -> Result<Vec<String>> {
    // Pick one unit for the whole match. Fastchess always records elapsed
    // time, but only includes node counts when requested at game start.
    let nodes = text.contains(", n=");
    let mut entries = Vec::new();
    let mut total = 0u64;
    search::visit(text, "Rust", |root| {
        total += if nodes {
            let (_, n) = root
                .details
                .split_once(", n=")
                .context("missing node count")?;
            n.split(',').next().unwrap().parse::<u64>()?
        } else {
            let secs = root
                .details
                .split(',')
                .next()
                .and_then(|s| s.split_whitespace().next_back())
                .and_then(|s| s.strip_suffix('s'))
                .context("missing move time")?;
            (secs.parse::<f64>()? * 1000.).round() as u64
        };
        entries.push((
            total,
            Fen::from_position(root.position, EnPassantMode::Legal),
        ));
        Ok(())
    })?;
    ensure!(total > 0, "no Rust search work found in Fastchess PGN");
    Ok((0..count)
        .map(|i| {
            let n = (2 * i + 1) as u64 * total / (2 * count) as u64;
            let idx = entries.partition_point(|(end, _)| *end <= n);
            format!("fen {}", entries[idx].1)
        })
        .collect())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let roots = match args.games {
        None => ROOTS.iter().map(|s| s.to_string()).collect(),
        Some(pgn) => match_roots(&fs::read_to_string(pgn)?, 128)?,
    };
    fs::create_dir_all("data")?;
    let dir = tempfile::tempdir_in("data")?;
    let path = dir.path().join("search.trace");
    fs::write(&path, HEADER)?;
    search::replay(
        Path::new("build/stockfish-capture"),
        dir.path(),
        roots.iter().map(String::as_str),
    )?;
    let count = records(&fs::read(&path)?)?.len();
    fs::rename(path, TRACE)?;
    println!(
        "Saved {count} evaluations from {} searches to {TRACE}",
        roots.len()
    );
    Ok(())
}

#[test]
fn sampling_uses_only_rust_searches_in_proportion_to_work() {
    let pgn = r#"[Event "Fastchess Tournament"]
[Round "1"]
[White "Rust"]
[Black "SF19"]
[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
1. e4 {+0.1, n=10, nps=42} e5 {+0.2, n=400, nps=100}
[Event "Fastchess Tournament"]
[Round "2"]
[White "SF19"]
[Black "Rust"]
[FEN "1r5k/3p4/8/8/4P3/8/5K2/R7 w - - 0 1"]
1. e5 {+0.1, n=900, nps=42} d6 {+0.2, n=30, nps=100}"#;
    let roots = match_roots(pgn, 4).unwrap();
    assert!(roots[0].starts_with("fen rnbqkbnr/"));
    assert!(
        roots[1..]
            .iter()
            .all(|root| root.starts_with("fen 1r5k/3p4/8/4P3/8/8/5K2/R7 b"))
    );
    assert!(match_roots("1. e4 {+0.1, n=10, nps=42}", 4).is_err());
}

#[test]
fn sampling_uses_elapsed_time_when_nodes_are_absent() {
    let pgn = r#"[Event "Fastchess Tournament"]
[Round "1"]
[White "Rust"]
[Black "SF19"]
[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
1. e4 {+0.12/13 0.010s} e5 {+0.20/15 1.000s}
2. Nf3 {+0.07/14 0.030s, Draw by agreement}"#;
    let roots = match_roots(pgn, 4).unwrap();
    assert!(roots[0].starts_with("fen rnbqkbnr/pppppppp/"));
    assert!(roots[1..].iter().all(|s| s.contains("/4p3/4P3/")));
}
