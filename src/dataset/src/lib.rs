#[cfg(feature = "binpack")]
pub mod binpack;
use chess_eval::{EvalBoard, Sample};

#[cfg(feature = "polars")]
pub mod parquet;
#[cfg(feature = "polars")]
mod targets;
#[cfg(feature = "polars")]
pub use targets::{Targets, Task};

#[cfg(feature = "polars")]
pub use parquet::Config;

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

// Both readers can reject unrelated material before building samples.
// An empty selection or any unrestricted route needs every material class.
#[cfg(any(feature = "binpack", feature = "polars"))]
fn selected_material(ids: &[chess_eval::EvaluatorId]) -> Vec<u32> {
    let mut keys = Vec::new();
    for id in ids {
        let class = id.material_keys();
        if class.is_empty() {
            return Vec::new();
        }
        keys.extend_from_slice(class);
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}
