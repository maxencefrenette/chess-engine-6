use chess_eval::{EvalBoard, Sample};

#[cfg(feature = "polars")]
pub mod parquet;
#[cfg(feature = "polars")]
mod targets;
#[cfg(feature = "polars")]
pub use targets::{Targets, Task};

#[cfg(feature = "polars")]
pub use parquet::Config;

// Stockfish 19 UCIEngine::to_cp and win_rate_params in vendor/Stockfish/src/uci.cpp.
pub fn win_rate_params(b: &EvalBoard) -> (f64, f64) {
    let material = b.pawns.count_ones()
        + 3 * (b.knights | b.bishops).count_ones()
        + 5 * b.rooks.count_ones()
        + 9 * b.queens.count_ones();
    let m = f64::from(material.clamp(17, 78)) / 58.0;
    let a = ((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m + 415.23490212;
    let b = ((5.93832785 * m + 15.61267078) * m - 30.57816876) * m + 69.63866711;
    (a, b)
}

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
            win_rate_params(&self.board).0,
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
