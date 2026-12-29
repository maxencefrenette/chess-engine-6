use crate::dataset::{Dataset, Row};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    GameStarted {
        game: u64,
        start_fen: String,
    },
    Move {
        game: u64,
        ply: u16,
        fen: String,
        score: Option<Score>,
        nodes: Option<u64>,
        legal: bool,
    },
    GameFinished {
        game: u64,
        termination: String,
    },
    GameAborted {
        game: u64,
    },
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct Score {
    cp: Option<i32>,
}

#[derive(Default)]
pub struct Games {
    active: HashMap<u64, (String, Vec<Row>)>,
    pub completed: usize,
    pub skipped: usize,
}

fn perspective(fen: &str, white_cp: i32) -> Result<i32> {
    match fen.split_whitespace().nth(1) {
        Some("w") => Ok(white_cp),
        Some("b") => Ok(-white_cp),
        _ => anyhow::bail!("invalid side to move: {fen}"),
    }
}

impl Games {
    pub fn event(&mut self, line: &str, base: u64) -> Result<Vec<Row>> {
        match serde_json::from_str(line)? {
            Event::GameStarted { game, start_fen } => {
                self.active.insert(game, (start_fen, Vec::new()));
            }
            Event::Move {
                game,
                ply,
                fen,
                score,
                nodes,
                legal,
            } => {
                let (current, rows) = self
                    .active
                    .get_mut(&game)
                    .context("move before game start")?;
                // The event FEN is AFTER the move. Its score belongs to the previous FEN.
                let before = std::mem::replace(current, fen);
                if let (true, Some(cp), Some(nodes @ 1..)) =
                    (legal, score.and_then(|s| s.cp), nodes)
                {
                    rows.push(Row {
                        game_id: base + game,
                        ply,
                        search_eval: perspective(&before, cp)?,
                        fen: before,
                        nodes,
                        nnue_eval: 0,
                    });
                }
            }
            Event::GameFinished { game, termination } => {
                let (_, rows) = self.active.remove(&game).context("missing game start")?;
                if termination == "normal" {
                    self.completed += 1;
                    return Ok(rows);
                }
                self.skipped += 1;
            }
            Event::GameAborted { game } => {
                self.active.remove(&game);
                self.skipped += 1;
            }
            Event::Other => {}
        }
        Ok(Vec::new())
    }
}

// Use a separate unrestricted engine so labeling never touches the game clocks or search state.
pub struct Labeler {
    engine: Child,
    stdout: BufReader<ChildStdout>,
}

impl Labeler {
    pub fn new(binary: &Path) -> Result<Self> {
        let mut engine = Command::new(binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let stdout = BufReader::new(engine.stdout.take().unwrap());
        Ok(Self { engine, stdout })
    }

    fn nnue(&mut self, fen: &str) -> Result<Option<i32>> {
        writeln!(
            self.engine.stdin.as_mut().unwrap(),
            "position fen {fen}\neval"
        )?;
        let mut line = String::new();
        let mut score = None;
        loop {
            line.clear();
            ensure!(
                self.stdout.read_line(&mut line)? != 0,
                "Stockfish exited during eval"
            );
            if line.starts_with("Final evaluation: none (in check)") {
                return Ok(None);
            }
            if line.starts_with("NNUE evaluation") && line.contains("(white side)") {
                let pawns: f64 = line
                    .split_whitespace()
                    .nth(2)
                    .context("missing NNUE score")?
                    .parse()?;
                score = Some(perspective(fen, (100.0 * pawns).round() as i32)?);
            }
            if line.starts_with("Final evaluation") {
                return Ok(Some(score.context("missing Stockfish 19 NNUE trace")?));
            }
        }
    }

    pub fn append(&mut self, data: &mut Dataset, rows: Vec<Row>) -> Result<()> {
        for mut row in rows {
            if data.is_new(&row.fen)?
                && let Some(cp) = self.nnue(&row.fen)?
            {
                row.nnue_eval = cp;
                data.rows.push(row);
            }
        }
        if data.rows.len() >= 16_384 {
            data.flush()?;
        }
        Ok(())
    }
}

impl Drop for Labeler {
    fn drop(&mut self) {
        self.engine.stdin.take();
        let _ = self.engine.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_use_previous_fen_and_turn_even_after_a_mate_score() -> Result<()> {
        let mut games = Games::default();
        for event in [
            r#"{"event":"game_started","game":1,"start_fen":"start w - - 0 1"}"#,
            r#"{"event":"move","game":1,"ply":1,"score":{"mate":3},"legal":true,"fen":"second b - - 0 1","nodes":5}"#,
            r#"{"event":"move","game":1,"ply":2,"score":{"cp":43},"legal":true,"fen":"third w - - 0 2","nodes":701}"#,
        ] {
            assert!(games.event(event, 100)?.is_empty());
        }
        let rows = games.event(
            r#"{"event":"game_finished","game":1,"termination":"normal"}"#,
            100,
        )?;
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert_eq!(r.fen, "second b - - 0 1");
        assert_eq!(
            (r.game_id, r.ply, r.search_eval, r.nodes),
            (101, 2, -43, 701)
        );
        Ok(())
    }
}
