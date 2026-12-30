//! Static evaluation in Stockfish internal units, from the side to move.

mod binary;
mod bitboard;
mod calibration;
mod draw;
#[cfg(feature = "experiment")]
pub mod experiment;
mod features;
mod hce;
mod kpk;
mod params;
#[cfg(feature = "scoring")]
mod sample;
mod see;
mod tables;
#[cfg(feature = "training")]
mod train;
mod weights;

pub use bitboard::EvalBoard;
#[cfg(feature = "scoring")]
pub use sample::{Sample, total_error};

use hce::Hce;
use params::{ENDGAMES, MIDDLEGAMES, OPENINGS, ROOKS};
use std::sync::LazyLock;

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    openings: [Hce; OPENINGS.len()],
    middlegames: [Hce; MIDDLEGAMES.len()],
    endgames: [Hce; ENDGAMES.len()],
    pawns: Hce,
    rooks: [Hce; ROOKS.len()],
    minors: [Hce; 4],
}

/// The engine routes once. Dataset selection and scoring reuse that decision.
/// cbindgen:ignore
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EvaluatorId {
    Opening(usize),
    Middlegame(usize),
    Endgame(usize),
    Pawns,
    Rooks(usize),
    BvbSame,
    BvbOpposite,
    Bvn,
    Nvn,
    Draw,
    Kpk,
}

impl EvaluatorId {
    pub fn trainable() -> impl Iterator<Item = Self> {
        (0..OPENINGS.len())
            .map(Self::Opening)
            .chain((0..MIDDLEGAMES.len()).map(Self::Middlegame))
            .chain((0..ENDGAMES.len()).map(Self::Endgame))
            .chain([Self::Pawns])
            .chain((0..ROOKS.len()).map(Self::Rooks))
            .chain([Self::BvbSame, Self::BvbOpposite, Self::Bvn, Self::Nvn])
    }

    fn metadata(self) -> (&'static str, (u32, u32)) {
        use EvaluatorId::*;
        let config = match self {
            Opening(i) => &OPENINGS[i],
            Middlegame(i) => &MIDDLEGAMES[i],
            Endgame(i) => &ENDGAMES[i],
            Pawns => &params::PAWNS,
            Rooks(i) => &ROOKS[i],
            BvbSame => &params::BVB_SAME,
            BvbOpposite => &params::BVB_OPPOSITE,
            Bvn => &params::BVN,
            Nvn => &params::NVN,
            Draw => return ("draw", (2, 20)),
            Kpk => return ("kpk", (3, 3)),
        };
        (config.name, config.range)
    }

    pub fn name(self) -> &'static str {
        self.metadata().0
    }

    pub fn piece_range(self) -> (u32, u32) {
        self.metadata().1
    }
}

impl EvalBoard {
    // Keep routing independent of the weights being trained.
    fn material_gap(&self) -> u32 {
        let balance = |pieces: u64| {
            (pieces & self.white).count_ones() as i32 - (pieces & self.black).count_ones() as i32
        };
        (balance(self.pawns)
            + 3 * balance(self.knights | self.bishops)
            + 5 * balance(self.rooks)
            + 9 * balance(self.queens))
        .unsigned_abs()
    }

    fn kings_on_home_flanks(&self) -> bool {
        // Files a-c or g-h on each king's own back rank.
        self.kings & self.white & 0xc7 != 0 && self.kings & self.black & (0xc7 << 56) != 0
    }

    // Endgame names use p for pawn count and pq for the combined pawn and queen count.
    // Count and gap compare the two sides. The remaining splits use the entire board.
    fn small_endgame_bucket(&self, gap: u32) -> usize {
        let pawns = self.pawns.count_ones() as usize;
        let pawns_and_queens = pawns + self.queens.count_ones() as usize;
        if self.white.count_ones() != self.black.count_ones() {
            if gap >= 2 {
                let base = if self.rooks == 0 { 0 } else { 4 };
                return base + pawns.min(3);
            }
            return 8 + pawns_and_queens.saturating_sub(1).min(2);
        }
        if gap < 4 {
            return 11 + pawns.min(3);
        }
        let base = if self.bishops | self.knights == 0 {
            15
        } else {
            17
        };
        base + usize::from(pawns_and_queens >= 2)
    }

    fn is_opening(&self) -> bool {
        let minors = self.bishops | self.knights;
        self.pawns & 0xff00_0000_0000_00ff == 0
            && [self.white, self.black].into_iter().all(|side| {
                (side & self.queens).count_ones() == 1
                    && (side & minors).count_ones() >= 3
                    && (side & self.kings).count_ones() == 1
            })
    }

    pub fn evaluator_id(&self) -> EvaluatorId {
        use EvaluatorId::*;
        if draw::insufficient_material(self) {
            return Draw;
        }
        let count = (self.white | self.black).count_ones();
        if count >= 25 && self.is_opening() {
            return if (self.white & self.pawns).count_ones()
                == (self.black & self.pawns).count_ones()
            {
                Opening(0)
            } else {
                Opening(1)
            };
        }
        if self.queens == 0
            && self.pawns != 0
            && self.pawns & 0xff00_0000_0000_00ff == 0
            && (self.white & self.kings).count_ones() == 1
            && (self.black & self.kings).count_ones() == 1
        {
            let minors = self.bishops | self.knights;
            if self.rooks == 0
                && (minors & self.white).count_ones() == 1
                && (minors & self.black).count_ones() == 1
            {
                return match self.bishops.count_ones() {
                    0 => Nvn,
                    1 => Bvn,
                    _ if (self.bishops & 0x55aa_55aa_55aa_55aa).count_ones() == 1 => BvbOpposite,
                    _ => BvbSame,
                };
            }
            if minors == 0
                && (self.white & self.rooks).count_ones() == 1
                && (self.black & self.rooks).count_ones() == 1
            {
                return Rooks((self.pawns.count_ones() as usize).min(ROOKS.len()) - 1);
            }
            if self.rooks | minors == 0 {
                // A lone pawn goes to the exact, non-trainable KPvK bitbase.
                return if count > 3 { Pawns } else { Kpk };
            }
        }
        let gap = self.material_gap();
        match count as usize {
            0..=8 => Endgame(16 + self.small_endgame_bucket(gap)),
            n @ 9..=16 => {
                // Each queen-presence group starts with four close-material pairs.
                let base = if self.queens == 0 { 0 } else { 8 };
                let bucket = if gap < 2 {
                    (n - 9) / 2
                } else {
                    // Split 9-12 and 13-16 again by piece-count parity.
                    4 + 2 * ((n - 9) / 4) + n % 2
                };
                Endgame(base + bucket)
            }
            n @ 17..=24 => {
                let bucket = if gap >= 2 {
                    4 + (n - 17) / 4
                } else if self.kings_on_home_flanks() {
                    6
                } else {
                    (n - 17) / 2
                };
                // Within each pair the two-queen model comes first.
                Middlegame(2 * bucket + usize::from(self.queens.count_ones() != 2))
            }
            _ if gap == 0 => Opening(2),
            _ => Opening(3),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(params::init);
    &STATE
}

#[cfg(feature = "training")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingLoss {
    pub before: u64,
    pub after: u64,
}

pub trait Evaluator: Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[Sample], limit: i32) -> anyhow::Result<TrainingLoss> {
        let before = total_error(self, samples, limit);
        Ok(TrainingLoss {
            before,
            after: before,
        })
    }

    #[cfg(feature = "training")]
    fn load(&mut self, _path: &std::path::Path) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, _path: &std::path::Path) -> anyhow::Result<()> {
        Ok(())
    }
}

impl EvalState {
    pub fn evaluator(&self, id: EvaluatorId) -> &dyn Evaluator {
        use EvaluatorId::*;
        match id {
            Opening(n) => &self.openings[n],
            Middlegame(n) => &self.middlegames[n],
            Endgame(n) => &self.endgames[n],
            Pawns => &self.pawns,
            Rooks(i) => &self.rooks[i],
            BvbSame => &self.minors[0],
            BvbOpposite => &self.minors[1],
            Bvn => &self.minors[2],
            Nvn => &self.minors[3],
            Draw => &draw::Draw,
            Kpk => &*kpk::KPK,
        }
    }

    #[cfg(feature = "training")]
    pub fn instances(&mut self) -> impl Iterator<Item = (EvaluatorId, &mut dyn Evaluator)> {
        let models = self
            .openings
            .iter_mut()
            .chain(&mut self.middlegames)
            .chain(&mut self.endgames)
            .chain([&mut self.pawns])
            .chain(&mut self.rooks)
            .chain(&mut self.minors);
        EvaluatorId::trainable().zip(models.map(|h| h as &mut dyn Evaluator))
    }
}

impl Evaluator for EvalState {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32 {
        self.evaluator(board.evaluator_id())
            .eval(board, white_to_move)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    let score = state.eval(board, white_to_move);
    #[cfg(feature = "experiment")]
    let score = experiment::perturb(board, white_to_move, score);
    score
}

#[cfg(test)]
mod tests;
