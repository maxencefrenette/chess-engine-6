use anyhow::{Result, ensure};
use chess_dataset::Position;
use chess_eval::EvalBoard;
use sfbinpack::{
    CompressedTrainingDataEntryReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
};
use std::{
    fs::File,
    io::{Cursor, Read},
};

fn chunk_header(file: &mut File, start: u64, len: u64) -> Result<([u8; 8], u64)> {
    let mut header = [0; 8];
    file.read_exact(&mut header)?;
    ensure!(&header[..4] == b"BINP", "invalid binpack at byte {start}");
    let size = u32::from_le_bytes(header[4..].try_into()?);
    let end = start + 8 + u64::from(size);
    ensure!(size > 0 && end <= len, "invalid chunk ending at byte {end}");
    Ok((header, end))
}

/// Read consecutive chunks without indexing the unused tail of a capped input.
pub fn chunks(mut file: File) -> Result<impl Iterator<Item = Result<Vec<u8>>>> {
    let len = file.metadata()?.len();
    let mut start = 0;
    Ok(std::iter::from_fn(move || {
        if start == len {
            return None;
        }
        Some((|| {
            let (header, end) = chunk_header(&mut file, start, len)?;
            let mut bytes = vec![0; (end - start) as usize];
            bytes[..8].copy_from_slice(&header);
            file.read_exact(&mut bytes[8..])?;
            start = end;
            Ok(bytes)
        })())
    }))
}

#[derive(Clone, Copy)]
pub struct Row {
    pub position: Position,
    pub sequence: usize,
}

pub struct Shard {
    pub rows: Vec<Row>,
    pub sequences: usize,
}

fn position(entry: TrainingDataEntry) -> Position {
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
    Position {
        board,
        white_to_move: pos.side_to_move() == Color::White,
        score: entry.score,
    }
}

impl Shard {
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut rows = Vec::with_capacity(bytes.len() / 3);
        let mut reader = CompressedTrainingDataEntryReader::new(Cursor::new(bytes))?;
        let mut sequences = 0;
        while reader.has_next() {
            if !reader.is_next_entry_continuation() {
                sequences += 1;
            }
            let position = position(reader.next());

            rows.push(Row {
                position,
                sequence: sequences,
            });
        }
        Ok(Self { rows, sequences })
    }
}

pub fn validation(sequence: usize) -> bool {
    sequence.is_multiple_of(10)
}
