use chess_eval::{EvalBoard, Sample};

pub mod parquet;
mod targets;
pub use parquet::Config;
pub use targets::{Targets, Task};

/// Raw evaluator inputs, before Stockfish unit conversion and clipping.
#[derive(Clone, Copy)]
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
            chess_eval::win_rate_params(&self.board).0,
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
