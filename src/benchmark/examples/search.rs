//! Replay one SF19 search per game and compare scores from the side to move.
//! cargo run --release -p chess-benchmark --example search -- games.pgn build/stockfish-rust
//! TSV columns are game, SF19 cp, replay cp, replay depth and FEN.
use anyhow::{Context, Result, ensure};
use chess_benchmark::search;
use chess_eval::{EvalBoard, wdl_cross_entropy, win_rate_params};
use shakmaty::{EnPassantMode, Position, fen::Fen};
use std::{fs, path::Path};

struct Sample {
    id: usize,
    root: String,
    target: i32,
    scale: f64,
}

fn samples(text: &str) -> Result<Vec<Sample>> {
    let mut samples = Vec::new();
    search::visit(text, "SF19", |r| {
        // Vary the distance from the opening, keeping each pair together.
        // Only use centipawn scores. Mate scores have no comparable scale.
        if r.index == 8 + r.round % 16
            && let Some((score, _)) = r.details.split_once('/')
            && let Ok(cp) = score.parse::<f64>()
        {
            let fen = Fen::from_position(r.position, EnPassantMode::Legal);
            let (a, b) = win_rate_params(&EvalBoard::from(r.position.board()));
            samples.push(Sample {
                id: 2 * r.round - usize::from(r.position.turn().is_white()),
                root: format!("fen {fen}"),
                target: (cp * 100.).round() as i32,
                scale: a / b,
            });
        }
        Ok(())
    })?;
    samples.sort_unstable_by_key(|s| s.id);
    ensure!(!samples.is_empty(), "no search scores");
    Ok(samples)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: search games.pgn path/to/engine");
    let samples = samples(&fs::read_to_string(&args[1])?)?;
    let engine = Path::new(&args[2]);
    let limit = chess_dataset::Config::load()?.wdl.limit_cp;
    let n = std::thread::available_parallelism()?.get().div_ceil(2);
    let scores: Result<Vec<_>> = std::thread::scope(|s| {
        let workers: Vec<_> = samples
            .chunks(samples.len().div_ceil(n))
            .map(|chunk| {
                s.spawn(move || {
                    search::replay(
                        engine,
                        Path::new("."),
                        chunk.iter().map(|s| s.root.as_str()),
                    )
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut sum = 0.;
    for (sample, line) in samples.iter().zip(scores?.into_iter().flatten()) {
        let depth = line.split_whitespace().nth(2).context("missing depth")?;
        let (_, score) = line.split_once(" score ").context("missing score")?;
        let mut tokens = score.split_whitespace();
        let kind = tokens.next().context("missing score kind")?;
        let value = tokens.next().context("missing score")?.parse::<i32>()?;
        let cp = match kind {
            "cp" => value,
            "mate" => value.signum() * 10000,
            _ => anyhow::bail!("unknown UCI score {score}"),
        };
        let target = sample.target;
        sum += wdl_cross_entropy(
            target.clamp(-limit, limit),
            cp.clamp(-limit, limit),
            sample.scale,
        );
        println!(
            "{}\t{target}\t{cp}\t{depth}\t{}",
            sample.id,
            &sample.root[4..]
        );
    }
    let wdl = sum / samples.len() as f64;
    eprintln!(
        "Search WDL cross-entropy over {} positions = {wdl:.6} nats",
        samples.len()
    );
    Ok(())
}
