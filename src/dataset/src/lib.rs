use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, Sample};
use serde::Deserialize;
use sfbinpack::{
    CompressedTrainingDataEntryReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
};
use std::fs;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

#[cfg(feature = "polars")]
pub mod parquet;
#[cfg(feature = "polars")]
mod targets;
#[cfg(feature = "polars")]
pub use targets::Targets;

#[derive(Deserialize)]
pub struct Config {
    pub mae: MaeConfig,
    dataset: Dataset,
}

#[derive(Deserialize)]
pub struct MaeConfig {
    pub limit_cp: i32,
}

#[derive(Deserialize)]
struct Dataset {
    binpack: PathBuf,
    parquet: PathBuf,
    sequences: usize,
}

impl Config {
    pub fn load() -> Result<Self> {
        let text = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
        let config: Self = toml::from_str(&text).context("invalid config/eval.toml")?;
        ensure!(config.mae.limit_cp > 0, "mae.limit_cp must be positive");
        ensure!(
            config.dataset.sequences > 0,
            "dataset.sequences must be positive"
        );
        Ok(config)
    }

    pub fn binpack(&self) -> &Path {
        &self.dataset.binpack
    }

    pub fn parquet(&self) -> &Path {
        &self.dataset.parquet
    }

    #[cfg(feature = "polars")]
    pub fn for_each_sample(
        &self,
        targets: &Targets,
        mut visit: impl FnMut(Split, Sample),
    ) -> Result<()> {
        let filter = parquet::Filter {
            sequences: 1..=self.dataset.sequences,
            ..Default::default()
        };
        let available = filter.read_matching(
            self.parquet(),
            |family, n| targets.candidate(family, n),
            |id, pos| {
                if targets.matches(&pos.board) {
                    visit(Split::for_sequence(id), pos.sample());
                }
            },
        )?;
        ensure!(
            available >= self.dataset.sequences,
            "expected {} sequences, found {available}",
            self.dataset.sequences
        );
        Ok(())
    }
}

// Stockfish 19 UCIEngine::to_cp and win_rate_params in vendor/Stockfish/src/uci.cpp.
fn units_per_pawn(b: &EvalBoard) -> f64 {
    let material = b.pawns.count_ones()
        + 3 * (b.knights | b.bishops).count_ones()
        + 5 * b.rooks.count_ones()
        + 9 * b.queens.count_ones();
    let m = f64::from(material.clamp(17, 78)) / 58.0;
    ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Training,
    Validation,
}

impl Split {
    pub fn for_sequence(id: usize) -> Self {
        if id.is_multiple_of(10) {
            Self::Validation
        } else {
            Self::Training
        }
    }
}

/// Raw evaluator inputs, before Stockfish unit conversion and clipping.
pub struct Position {
    pub board: EvalBoard,
    pub white_to_move: bool,
    pub score: i16,
}

impl Position {
    pub fn sample(self) -> Sample {
        Sample::from_units(
            self.board,
            self.white_to_move,
            self.score.into(),
            units_per_pawn(&self.board),
        )
    }

    pub fn material(&self) -> u32 {
        let b = self.board;
        let side = |color: u64| {
            ((b.queens & color).count_ones() << 12)
                | ((b.rooks & color).count_ones() << 8)
                | ((b.bishops & color).count_ones() << 4)
                | (b.knights & color).count_ones()
        };
        let (x, y) = (side(b.white), side(b.black));
        x.max(y) << 16 | x.min(y)
    }
}

impl From<TrainingDataEntry> for Position {
    fn from(entry: TrainingDataEntry) -> Self {
        let pos = entry.pos;
        let board = EvalBoard {
            white: pos.pieces_bb(Color::White).bits(),
            black: pos.pieces_bb(Color::Black).bits(),
            pawns: pos.pieces_bb_type(PieceType::Pawn).bits(),
            knights: pos.pieces_bb_type(PieceType::Knight).bits(),
            bishops: pos.pieces_bb_type(PieceType::Bishop).bits(),
            rooks: pos.pieces_bb_type(PieceType::Rook).bits(),
            queens: pos.pieces_bb_type(PieceType::Queen).bits(),
            kings: pos.pieces_bb_type(PieceType::King).bits(),
        };
        Self {
            board,
            white_to_move: pos.side_to_move() == Color::White,
            score: entry.score,
        }
    }
}

pub fn read_binpack(
    file: impl Read + Seek,
    limit: Option<usize>,
    mut visit: impl FnMut(usize, Position),
) -> Result<usize> {
    let mut reader = CompressedTrainingDataEntryReader::new(file)?;
    let mut sequence = 0usize;
    // Binpacks have no game IDs. Keep each stem and all its continuations together.
    while reader.has_next() {
        if !reader.is_next_entry_continuation() {
            if Some(sequence) == limit {
                break;
            }
            sequence += 1;
        }
        visit(sequence, reader.next().into());
    }
    if let Some(limit) = limit {
        ensure!(
            sequence == limit,
            "expected {limit} sequences, found {sequence}"
        );
    }
    Ok(sequence)
}

#[derive(Default)]
pub struct Mae {
    count: usize,
    error: u64,
}

impl Mae {
    pub fn add(&mut self, count: usize, error: u64) {
        self.count += count;
        self.error += error;
    }

    pub fn report(&self, name: &str, after: Option<u64>) {
        if self.count == 0 {
            println!("{name} (0 positions): n/a");
            return;
        }
        let mean = |error: u64| error as f64 / self.count as f64;
        print!("{name} ({} positions): {:.3}", self.count, mean(self.error));
        if let Some(error) = after {
            print!(" -> {:.3}", mean(error));
        }
        println!(" cp");
    }
}

/// The keys encode QRBN counts per side, larger numeric key first.
pub fn family(material: u32, pieces: u32) -> &'static str {
    match material {
        0 => "pawns",
        0x0001_0001 => "nvn",
        0x0010_0001 => "bvn",
        0x0010_0010 => "bvb",
        0x0100_0100 => "rvr",
        0x1000_1000 => "qvq",
        _ => other_family(pieces),
    }
}

fn other_family(pieces: u32) -> &'static str {
    match pieces {
        0..=8 => "other02-08",
        9..=10 => "other09-10",
        11..=12 => "other11-12",
        13..=14 => "other13-14",
        15..=16 => "other15-16",
        17..=18 => "other17-18",
        19..=20 => "other19-20",
        21..=22 => "other21-22",
        23..=24 => "other23-24",
        25..=26 => "other25-26",
        27..=28 => "other27-28",
        29..=30 => "other29-30",
        _ => "other31-32",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sfbinpack::{
        CompressedTrainingDataEntryWriter,
        chess::{
            coords::Square,
            r#move::{Move, MoveType},
            piece::Piece,
            position::Position,
        },
    };
    use std::io::Cursor;

    #[test]
    fn split_and_limit_use_complete_sequences() {
        let normal = |from, to| {
            Move::new(
                Square::from_string(from).unwrap(),
                Square::from_string(to).unwrap(),
                MoveType::Normal,
                Piece::NONE,
            )
        };
        let first = TrainingDataEntry {
            pos: Position::new(),
            mv: normal("e2", "e4"),
            score: 300,
            ply: 0,
            result: 0,
        };
        let reply = TrainingDataEntry {
            pos: first.pos.after_move(first.mv),
            mv: normal("e7", "e5"),
            score: -300,
            ply: 1,
            result: 0,
        };
        let mut bytes = Vec::new();
        {
            let mut writer = CompressedTrainingDataEntryWriter::new(&mut bytes).unwrap();
            for _ in 0..11 {
                writer.write_entry(&first).unwrap();
                writer.write_entry(&reply).unwrap();
            }
        }
        let mut rows = Vec::new();
        read_binpack(Cursor::new(bytes), Some(10), |id, pos| {
            rows.push((Split::for_sequence(id), pos.sample()))
        })
        .unwrap();
        assert_eq!(rows.len(), 20);
        for (i, pair) in rows.chunks_exact(2).enumerate() {
            let split = if i == 9 {
                Split::Validation
            } else {
                Split::Training
            };
            let [(a, white), (b, black)] = pair else {
                unreachable!()
            };
            assert_eq!((*a, *b), (split, split));
            assert!(white.white_to_move && !black.white_to_move);
            assert_eq!(white.board.white, 0xffff);
            assert_eq!(black.board.pawns, 0x00ff_0000_1000_ef00);
            assert!(white.search_cp > 0);
            assert_eq!(black.search_cp, -white.search_cp);
        }
    }
}
