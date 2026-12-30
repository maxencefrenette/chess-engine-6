use crate::{EvalBoard, Evaluator};
#[cfg(feature = "frames")]
use polars_core::prelude::*;

#[derive(Clone, Copy)]
pub struct Sample {
    pub board: EvalBoard,
    pub white_to_move: bool,
    pub search_cp: i32,
    pub units_per_pawn: f64,
}

impl Sample {
    #[cfg(test)]
    pub(super) fn test(fen: &str, search_cp: i32) -> Self {
        let (board, white_to_move) = crate::bitboard::position(fen);
        Self {
            board,
            white_to_move,
            search_cp,
            units_per_pawn: 300.0,
        }
    }

    pub fn from_units(
        board: EvalBoard,
        white_to_move: bool,
        score: i32,
        units_per_pawn: f64,
    ) -> Self {
        Self {
            board,
            white_to_move,
            search_cp: to_cp(score, units_per_pawn),
            units_per_pawn,
        }
    }

    pub fn residual(&self, evaluator: &(impl Evaluator + ?Sized), limit: i32) -> i64 {
        self.residual_from_score(evaluator.eval(&self.board, self.white_to_move), limit)
    }

    pub fn residual_from_score(&self, score: i32, limit: i32) -> i64 {
        let cp = to_cp(score, self.units_per_pawn);
        i64::from(self.search_cp.clamp(-limit, limit)) - i64::from(cp.clamp(-limit, limit))
    }
}

pub(super) fn to_cp(score: i32, units_per_pawn: f64) -> i32 {
    (100.0 * f64::from(score) / units_per_pawn).round() as i32
}

/// Borrow the columns of a single contiguous position batch.
#[cfg(feature = "frames")]
pub fn boards(
    data: &DataFrame,
) -> anyhow::Result<impl ExactSizeIterator<Item = (EvalBoard, bool)> + '_> {
    let turns = data.column("white_to_move")?.bool()?;
    anyhow::ensure!(turns.null_count() == 0, "null side to move");
    let bits = |name| data.column(name)?.u64()?.cont_slice();
    let white = bits("white")?;
    let pawns = bits("pawns")?;
    let knights = bits("knights")?;
    let bishops = bits("bishops")?;
    let rooks = bits("rooks")?;
    let queens = bits("queens")?;
    let kings = bits("kings")?;
    Ok((0..data.height()).map(move |i| {
        let white_to_move = turns.get(i).unwrap();
        let occupied = pawns[i] | knights[i] | bishops[i] | rooks[i] | queens[i] | kings[i];
        let board = EvalBoard {
            white: white[i],
            black: occupied & !white[i],
            pawns: pawns[i],
            knights: knights[i],
            bishops: bishops[i],
            rooks: rooks[i],
            queens: queens[i],
            kings: kings[i],
        };
        (board, white_to_move)
    }))
}

#[cfg(feature = "frames")]
pub fn samples(data: &DataFrame) -> anyhow::Result<impl ExactSizeIterator<Item = Sample> + '_> {
    let targets = data.column("search_cp")?.i32()?.cont_slice()?;
    let units = data.column("units_per_pawn")?.f64()?.cont_slice()?;
    Ok(boards(data)?
        .enumerate()
        .map(move |(i, (board, white_to_move))| Sample {
            board,
            white_to_move,
            search_cp: targets[i],
            units_per_pawn: units[i],
        }))
}

#[cfg(feature = "training")]
pub fn total_error(
    evaluator: &(impl Evaluator + ?Sized),
    data: &DataFrame,
    limit: i32,
) -> anyhow::Result<u64> {
    if data.height() == 0 {
        return Ok(0);
    }
    Ok(samples(data)?
        .map(|s| s.residual(evaluator, limit).unsigned_abs())
        .sum())
}

#[cfg(all(test, feature = "training"))]
pub(super) fn test_frame(fen: &str, targets: &[i32]) -> DataFrame {
    let (b, turn) = crate::bitboard::position(fen);
    let n = targets.len();
    df!("white"=>vec![b.white;n], "pawns"=>vec![b.pawns;n], "knights"=>vec![b.knights;n],
        "bishops"=>vec![b.bishops;n], "rooks"=>vec![b.rooks;n], "queens"=>vec![b.queens;n],
        "kings"=>vec![b.kings;n], "white_to_move"=>vec![turn;n],
        "search_cp"=>targets, "units_per_pawn"=>vec![300.0;n])
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(i32);
    impl Evaluator for Fixed {
        fn eval(&self, _: &EvalBoard, _: bool) -> i32 {
            self.0
        }
    }

    #[test]
    fn clips_both_scores_before_subtracting() {
        let sample = Sample::test("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 600);
        assert_eq!(sample.residual(&Fixed(2000), 300), 0);
        assert_eq!(sample.residual(&Fixed(-2000), 200), 400);
    }
}
