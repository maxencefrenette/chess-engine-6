use super::Position;
use anyhow::{Result, ensure};
use chess_eval::{EvalBoard, EvaluatorId, Sample};
use rayon::prelude::*;
use sfbinpack::{
    CompressedTrainingDataEntryReader, TrainingDataEntry,
    chess::{color::Color, piecetype::PieceType},
};
use std::path::Path;
use std::{
    fs::File,
    io::{Cursor, Read, Seek, SeekFrom},
};

// A binpack chunk always starts a new sequence. Index the chunk boundaries
// once so workers can decode independent byte ranges without splitting games.
pub fn index(file: &mut File) -> Result<Vec<u64>> {
    let len = file.metadata()?.len();
    let mut ends = vec![0];
    let mut end = 0;
    ensure!(len > 0, "empty binpack");
    while end < len {
        end = chunk_header(file, end, len)?.1;
        file.seek(SeekFrom::Start(end))?;
        ends.push(end);
    }
    Ok(ends)
}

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
        Self::filtered(bytes, |_| true)
    }

    fn filtered(bytes: &[u8], keep: impl Fn(&Position) -> bool) -> Result<Self> {
        let mut rows = Vec::with_capacity(bytes.len() / 3);
        let mut reader = CompressedTrainingDataEntryReader::new(Cursor::new(bytes))?;
        let mut sequences = 0;
        while reader.has_next() {
            if !reader.is_next_entry_continuation() {
                sequences += 1;
            }
            let position = position(reader.next());
            if keep(&position) {
                rows.push(Row {
                    position,
                    sequence: sequences,
                });
            }
        }
        Ok(Self { rows, sequences })
    }
}

pub fn validation(sequence: usize) -> bool {
    sequence.is_multiple_of(10)
}

/// Decode complete chunks in parallel, then assign global sequence numbers in
/// file order. Buffer only one shuffle window at a time.
pub fn training_windows(
    path: &Path,
    first: usize,
    mut offset: usize,
    count: usize,
    batch: &[EvaluatorId],
) -> Result<impl ExactSizeIterator<Item = Result<Vec<Sample>>> + use<>> {
    // Count every game for the split, but avoid storing and scoring rows
    // which cannot reach this GPU batch. The exact route is checked later.
    let classes: [_; 65] = std::array::from_fn(|n| {
        let routes: Vec<_> = batch
            .iter()
            .copied()
            .filter(|id| {
                let (min, max) = id.piece_range();
                (min..=max).contains(&(n as u32))
            })
            .collect();
        (!routes.is_empty() || batch.is_empty()).then(|| super::selected_material(&routes))
    });
    let mut file = File::open(path)?;
    let ends = index(&mut file)?;
    ensure!(
        (first == 0) == (offset == 0),
        "supply both the chunk and sequence offset to resume"
    );
    let limit = first
        .checked_add(count)
        .ok_or_else(|| anyhow::anyhow!("chunk range overflow"))?;
    ensure!(
        count > 0 && limit < ends.len(),
        "invalid range {first}..{limit} for {} binpack chunks",
        ends.len() - 1
    );
    file.seek(SeekFrom::Start(ends[first]))?;
    Ok((first..limit).step_by(12).map(move |start| {
        let end = (start + 12).min(limit);
        let mut bytes = vec![0; (ends[end] - ends[start]) as usize];
        file.read_exact(&mut bytes)?;
        let shards = ends[start..=end]
            .par_windows(2)
            .map(|pair| {
                let range = (pair[0] - ends[start]) as usize..(pair[1] - ends[start]) as usize;
                Shard::filtered(&bytes[range], |p| {
                    let b = &p.board;
                    let occupied = b.white | b.black;
                    match classes[occupied.count_ones() as usize].as_deref() {
                        None => false,
                        Some([]) => true,
                        Some([0]) => b.pawns | b.kings == occupied,
                        Some(keys) => keys.contains(&p.material()),
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let numbered: Vec<_> = shards
            .into_iter()
            .map(|shard| {
                let start = offset;
                offset += shard.sequences;
                (start, shard)
            })
            .collect();
        if end == limit {
            eprintln!("Next binpack window starts at --start {end} --offset {offset}");
        }
        Ok(numbered
            .into_par_iter()
            .flat_map_iter(|(start, shard)| {
                shard
                    .rows
                    .into_iter()
                    .filter(move |r| !validation(start + r.sequence))
                    .map(|r| r.position.sample())
            })
            .collect())
    }))
}
