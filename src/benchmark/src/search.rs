//! Replay a player's annotated Fastchess positions with a fresh hash at each root.
use anyhow::{Context, Result, ensure};
use shakmaty::{CastlingMode, Chess, Color, Position, fen::Fen, san::San};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

pub struct Root<'a> {
    pub round: usize,
    /// Zero-based index of this player's search in the game.
    pub index: usize,
    pub position: &'a Chess,
    pub details: &'a str,
}

pub fn visit(pgn: &str, player: &str, mut visit: impl FnMut(Root<'_>) -> Result<()>) -> Result<()> {
    for game in pgn.split("[Event ").skip(1) {
        let tag = |field: &str| {
            game.split_once(&format!("[{field} \""))
                .and_then(|(_, s)| s.split_once("\"]"))
                .map(|(s, _)| s)
                .with_context(|| format!("missing {field}"))
        };
        let round = tag("Round")?.parse::<std::num::NonZeroUsize>()?.get();
        let color = match (tag("White")? == player, tag("Black")? == player) {
            (true, false) => Color::White,
            (false, true) => Color::Black,
            _ => anyhow::bail!("expected one {player} in round {round}"),
        };
        let mut board: Chess = tag("FEN")?
            .parse::<Fen>()?
            .into_position(CastlingMode::Standard)?;
        let mut index = 0;
        for (token, details) in game.split('}').filter_map(|s| s.split_once(" {")) {
            let san = token
                .split_whitespace()
                .next_back()
                .context("missing SAN")?;
            let m = san
                .parse::<San>()?
                .to_move(&board)
                .with_context(|| format!("invalid move {san} in round {round}"))?;
            if board.turn() == color {
                visit(Root {
                    round,
                    index,
                    position: &board,
                    details,
                })?;
                index += 1;
            }
            board.play_unchecked(m);
        }
    }
    Ok(())
}

// Both trace capture and score comparisons use the same search budget.
// Return the last scored info line for every root in order.
pub fn replay<'a>(
    engine: &Path,
    dir: &Path,
    roots: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<String>> {
    #[derive(serde::Deserialize)]
    struct Config {
        capture: Capture,
    }
    #[derive(serde::Deserialize)]
    struct Capture {
        movetime_ms: std::num::NonZeroU32,
    }
    let config: Config = toml::from_str(&fs::read_to_string("config/eval.toml")?)?;
    replay_timed(engine, dir, roots, config.capture.movetime_ms.get())
}

pub fn replay_timed<'a>(
    engine: &Path,
    dir: &Path,
    roots: impl IntoIterator<Item = &'a str>,
    ms: u32,
) -> Result<Vec<String>> {
    Ok(
        analyze(Command::new(engine.canonicalize()?), dir, roots, ms, false)?
            .into_iter()
            .map(|s| s.info)
            .collect(),
    )
}

pub struct Analysis {
    pub info: String,
    /// Static evaluation in centipawns from White's perspective, if requested.
    pub white_cp: Option<i32>,
}

pub fn analyze<'a>(
    mut engine: Command,
    dir: &Path,
    roots: impl IntoIterator<Item = &'a str>,
    ms: u32,
    include_static: bool,
) -> Result<Vec<Analysis>> {
    ensure!(ms > 0, "missing search time");
    let mut child = engine
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    writeln!(input, "setoption name Threads value 1\nisready")?;
    while output.next().context("missing readyok")?? != "readyok" {}
    let mut scores = Vec::new();
    for root in roots {
        writeln!(input, "ucinewgame\nposition {root}")?;
        if include_static {
            writeln!(input, "eval")?;
        }
        writeln!(input, "go movetime {ms}")?;
        let mut white_cp = None;
        let mut score = None;
        loop {
            let line = output.next().context("search ended before bestmove")??;
            if let Some(value) = line.strip_prefix("Final evaluation ") {
                let pawns: f64 = value
                    .split_whitespace()
                    .next()
                    .context("empty static eval")?
                    .parse()?;
                white_cp = Some((pawns * 100.).round() as i32);
            }
            if line.starts_with("bestmove ") {
                break;
            }
            if line.starts_with("info depth ")
                && line.contains(" score ")
                && (!include_static || !line.contains("bound"))
            {
                score = Some(line);
            }
        }
        scores.push(Analysis {
            info: score.context("missing UCI score")?,
            white_cp,
        });
    }
    writeln!(input, "quit")?;
    ensure!(child.wait()?.success(), "engine failed");
    Ok(scores)
}

#[test]
fn black_start_preserves_the_round_and_uses_the_board_before_the_move() {
    let pgn = r#"[Event "Fastchess Tournament"]
[Round "7"]
[Black "SF19"]
[White "Rust"]
[FEN "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]

1... c5 {-0.10/15 0.024s, n=973}
2. Nf3 {+0.16/16 0.025s, n=923} d6 {-0.08/16 0.012s, n=481}"#;
    let mut values = Vec::new();
    visit(pgn, "SF19", |r| {
        assert_eq!(r.position.turn(), Color::Black);
        assert_eq!(r.round, 7);
        values.push((r.index, r.position.fullmoves().get(), r.details.to_owned()));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        values,
        [
            (0, 1, "-0.10/15 0.024s, n=973".into()),
            (1, 2, "-0.08/16 0.012s, n=481".into()),
        ]
    );
    assert!(visit(pgn, "Unknown", |_| Ok(())).is_err());
    assert!(visit(&pgn.replace("Nf3", "Nf5"), "SF19", |_| Ok(())).is_err());
}
