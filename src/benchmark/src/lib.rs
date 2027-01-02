//! Local, native-endian replay of the engine's evaluation calls.
use anyhow::{Context, Result, ensure};
use chess_eval::EvalBoard;
use std::fs;

mod calibration;
pub use calibration::Calibration;
pub mod search;

pub const FREQUENCY: &str = "data/frequency.trace";
pub const TRACE: &str = "data/search.trace";
pub const HEADER: &[u8] = if cfg!(target_endian = "little") {
    b"EVL1"
} else {
    b"EVB1"
};
pub const RECORD: usize = size_of::<EvalBoard>() + 1;

pub fn records(data: &[u8]) -> Result<impl ExactSizeIterator<Item = (EvalBoard, bool)> + '_> {
    let data = data
        .strip_prefix(HEADER)
        .context("incompatible search trace")?;
    ensure!(
        !data.is_empty() && data.len().is_multiple_of(RECORD),
        "empty or truncated trace"
    );
    let rows = data.chunks_exact(RECORD);
    ensure!(
        rows.clone().all(|row| row[RECORD - 1] <= 1),
        "invalid trace turn"
    );
    Ok(rows.map(|row| {
        (
            bytemuck::pod_read_unaligned(&row[..RECORD - 1]),
            row[RECORD - 1] == 1,
        )
    }))
}

pub fn load() -> Result<Vec<u8>> {
    fs::read(TRACE).context("reading data/search.trace, run mise run capture-trace first")
}

#[test]
fn replay_preserves_order_and_rejects_partial_records() {
    use bytemuck::Zeroable;
    let mut data = HEADER.to_vec();
    assert!(records(&data).is_err());
    for i in 0..2 {
        let board = EvalBoard {
            white: 1 << i,
            ..EvalBoard::zeroed()
        };
        data.extend_from_slice(bytemuck::bytes_of(&board));
        data.push(i);
    }
    let calls: Vec<_> = records(&data).unwrap().map(|(b, w)| (b.white, w)).collect();
    assert_eq!(calls, [(1, false), (2, true)]);
    data.pop();
    assert!(records(&data).is_err());
    data.push(2);
    assert!(records(&data).is_err());
}
