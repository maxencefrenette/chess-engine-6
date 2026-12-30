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
    const EVERY: usize = 10;
    pub fn for_sequence(id: usize) -> Self {
        if id.is_multiple_of(Self::EVERY) {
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
        material_key(side(b.white), side(b.black))
    }
}

fn material_key(x: u32, y: u32) -> u32 {
    x.max(y) << 16 | x.min(y)
}

#[derive(Default)]
pub struct Mae {
    count: usize,
    before: u64,
    after: Option<u64>,
}

impl Mae {
    pub fn count(&self) -> usize {
        self.count
    }

    pub fn mean_cp(&self) -> Option<f64> {
        (self.count > 0).then(|| self.before as f64 / self.count as f64)
    }

    pub fn add(&mut self, count: usize, before: u64, after: Option<u64>) {
        self.count += count;
        self.before += before;
        if let Some(after) = after {
            *self.after.get_or_insert(0) += after;
        }
    }

    pub fn report(&self, name: &str) {
        let Some(mean) = self.mean_cp() else {
            println!("{name} (0 positions): n/a");
            return;
        };
        print!("{name} ({} positions): {mean:.3}", self.count);
        if let Some(error) = self.after {
            print!(" -> {:.3}", error as f64 / self.count as f64);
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
