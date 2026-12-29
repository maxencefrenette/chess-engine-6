use anyhow::{Context, Result, ensure};
use chess_eval::{EvalBoard, Sample};
use sfbinpack::{
    CompressedTrainingDataEntryReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
};
use std::fs::{self, File};
use std::io::{Read, Seek};

const BINPACK: &str = "data/nodes5000pv2_UHO.binpack";
const SEQUENCES: usize = 10_000;

pub fn limit_cp() -> Result<i32> {
    let config = fs::read_to_string("config/eval.toml").context("reading config/eval.toml")?;
    let config: toml::Table = toml::from_str(&config).context("invalid config/eval.toml")?;
    let limit = config
        .get("mae")
        .and_then(|mae| mae.get("limit_cp"))
        .and_then(toml::Value::as_integer)
        .and_then(|n| i32::try_from(n).ok())
        .filter(|&n| n > 0)
        .context("mae.limit_cp must be a positive 32-bit integer")?;
    Ok(limit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Training,
    Validation,
}

fn sample(entry: TrainingDataEntry) -> Sample {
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
    Sample::from_units(
        board,
        pos.side_to_move() == Color::White,
        i32::from(entry.score),
    )
}

pub fn for_each_sample(visit: impl FnMut(Split, Sample)) -> Result<()> {
    let file = File::open(BINPACK).with_context(|| format!("opening {BINPACK}"))?;
    read_sequences(file, SEQUENCES, visit)
}

fn read_sequences(
    file: impl Read + Seek,
    limit: usize,
    mut visit: impl FnMut(Split, Sample),
) -> Result<()> {
    let mut reader = CompressedTrainingDataEntryReader::new(file)?;
    let mut sequence = 0usize;
    // Binpacks have no game IDs. Keep each stem and all its continuations together.
    while reader.has_next() {
        if !reader.is_next_entry_continuation() {
            if sequence == limit {
                break;
            }
            sequence += 1;
        }
        let split = if sequence.is_multiple_of(10) {
            Split::Validation
        } else {
            Split::Training
        };
        visit(split, sample(reader.next()));
    }
    ensure!(
        sequence == limit,
        "expected {limit} sequences, found {sequence}"
    );
    Ok(())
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
        read_sequences(Cursor::new(bytes), 10, |split, s| rows.push((split, s))).unwrap();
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
