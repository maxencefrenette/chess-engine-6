use anyhow::{Context, Result, ensure};
use chess_benchmark::{FREQUENCY, HEADER, RECORD, TRACE, records, search};
use chess_dataset::{Config, Targets};
use chess_eval::{EvaluatorId, Sample, samples};
use clap::Parser;
use rayon::prelude::*;
use shakmaty::{
    Bitboard, CastlingMode, Chess, Color, EnPassantMode, Piece, Position, Role, Setup, fen::Fen,
};
use std::{
    fs,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    /// Sample roots from a Fastchess games.pgn file from a previous match.
    #[arg(long)]
    games: Option<PathBuf>,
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

#[derive(serde::Deserialize)]
struct Settings {
    capture: Capture,
}

#[derive(serde::Deserialize)]
struct Capture {
    movetime_ms: u32,
    roots_per_evaluator: usize,
    match_roots: usize,
}

// Parquet carries no castling, en-passant or move history. Only use legal,
// nonterminal roots that can immediately call the static evaluator.
fn root(sample: &Sample) -> Option<String> {
    let mut setup = Setup::empty();
    setup.turn = Color::from_white(sample.white_to_move);
    let b = sample.board;
    for (role, bits) in [
        (Role::Pawn, b.pawns),
        (Role::Knight, b.knights),
        (Role::Bishop, b.bishops),
        (Role::Rook, b.rooks),
        (Role::Queen, b.queens),
        (Role::King, b.kings),
    ] {
        for sq in Bitboard(bits) {
            let color = Color::from_white(Bitboard(b.white).contains(sq));
            setup.board.set_piece_at(sq, Piece { color, role });
        }
    }
    let position = setup.position::<Chess>(CastlingMode::Standard).ok()?;
    if position.is_check() || position.is_game_over() {
        return None;
    }
    Some(format!(
        "fen {}",
        Fen::from_position(&position, EnPassantMode::Legal)
    ))
}

fn stratified(count: usize) -> Result<Vec<String>> {
    let mut groups = vec![Vec::new(); EvaluatorId::all().count()];
    Config::load()?.for_each_validation_batch(&Targets::default(), |batch| {
        for (id, s) in batch
            .column("evaluator")?
            .u32()?
            .no_null_iter()
            .zip(samples(&batch)?)
        {
            groups[id as usize].push(s);
        }
        Ok(())
    })?;
    let mut roots = Vec::new();
    let mut rng = fastrand::Rng::with_seed(624);
    let mut covered = 0;
    for id in EvaluatorId::trainable() {
        let group = &mut groups[id.index()];
        rng.shuffle(group);
        let mut seen = std::collections::HashSet::new();
        roots.extend(
            group
                .iter()
                .filter_map(root)
                .filter(|fen| seen.insert(fen.clone()))
                .take(count),
        );
        covered += usize::from(!seen.is_empty());
    }
    rng.shuffle(&mut roots);
    println!(
        "{} distinct validation roots covering {covered}/{} trainable evaluators",
        roots.len(),
        EvaluatorId::trainable().count()
    );
    Ok(roots)
}

fn latest_match() -> Result<PathBuf> {
    fs::read_dir("results/match")
        .context("run mise run match first or supply --games")?
        .map(|e| Ok(e?.path().join("games.pgn")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|p| {
            p.is_file()
                && p.parent().unwrap().file_name().unwrap().as_encoded_bytes()[0].is_ascii_digit()
        })
        .max()
        .context("run mise run match first or supply --games")
}

// Retain contiguous runs for timing and evenly spaced individual calls
// for estimating frequencies. Bound the resident trace size independently
// of the number of calls Stockfish makes in each search.
fn capture(
    dir: &Path,
    roots: &[String],
    ms: u32,
    block: usize,
    stride: usize,
    name: &str,
) -> Result<PathBuf> {
    ensure!(!roots.is_empty(), "no search roots");
    let files = roots
        .par_chunks(roots.len().div_ceil(4))
        .map(|chunk| {
            let tmp = tempfile::tempdir_in(dir)?;
            let path = tmp.path().join("search.trace");
            fs::File::create(&path)?;
            search::replay_timed(
                Path::new("build/stockfish-capture"),
                tmp.path(),
                chunk.iter().map(String::as_str),
                ms,
            )?;
            Ok(tmp)
        })
        .collect::<Result<Vec<_>>>()?;
    let output = dir.join(name);
    let mut out = BufWriter::new(fs::File::create(&output)?);
    out.write_all(HEADER)?;
    let mut buf = vec![0; RECORD * stride * 64];
    let mut count = 0;
    for tmp in files {
        let mut file = fs::File::open(tmp.path().join("search.trace"))?;
        let mut left = file.metadata()?.len() as usize;
        ensure!(left.is_multiple_of(RECORD), "partial search record");
        while left > 0 {
            let n = left.min(buf.len());
            file.read_exact(&mut buf[..n])?;
            for part in buf[..n].chunks(RECORD * stride) {
                let keep = part.len().min(RECORD * block);
                out.write_all(&part[..keep])?;
                count += keep / RECORD;
            }
            left -= n;
        }
    }
    out.flush()?;
    let data = fs::read(&output)?;
    let mut calls = vec![0; EvaluatorId::all().count()];
    for (b, _) in records(&data)? {
        calls[b.evaluator_id().index()] += 1;
    }
    println!(
        "{name}: {count} calls from {} searches, covering {} trainable evaluators",
        roots.len(),
        EvaluatorId::trainable()
            .filter(|id| calls[id.index()] > 0)
            .count()
    );
    Ok(output)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cfg = toml::from_str::<Settings>(&fs::read_to_string("config/eval.toml")?)?.capture;
    ensure!(
        cfg.movetime_ms > 0 && cfg.roots_per_evaluator > 0 && cfg.match_roots > 0,
        "capture settings must be positive"
    );
    let games = match args.games {
        Some(path) => path,
        None => latest_match()?,
    };
    println!("Sampling search work from {}", games.display());
    let positions = match_roots(&fs::read_to_string(games)?, cfg.match_roots)?;
    let roots = stratified(cfg.roots_per_evaluator)?;
    let dir = tempfile::tempdir_in("data")?;
    let timing = capture(
        dir.path(),
        &roots,
        cfg.movetime_ms,
        64,
        4096,
        "search.trace",
    )?;
    let frequency = capture(
        dir.path(),
        &positions,
        cfg.movetime_ms,
        1,
        8,
        "frequency.trace",
    )?;
    fs::rename(timing, TRACE)?;
    fs::rename(frequency, FREQUENCY)?;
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
