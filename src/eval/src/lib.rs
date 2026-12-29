//! Static evaluation in Stockfish internal units, from the side to move.

mod hce;
mod kpk;
mod opening;
mod params;
mod pawns;
mod rooks;
mod sample;
mod see;
#[cfg(feature = "training")]
mod train;
pub use sample::{Sample, total_error};

use hce::Hce;
use std::sync::LazyLock;

/// Stockfish bitboards, with bit 0 at a1. Field order matches the C++ adapter.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EvalBoard {
    pub white: u64,
    pub black: u64,
    pub pawns: u64,
    pub knights: u64,
    pub bishops: u64,
    pub rooks: u64,
    pub queens: u64,
    pub kings: u64,
}

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    buckets: [Hce; 11],
    pawns: pawns::Pawns,
    rooks: rooks::Rooks,
    opening: opening::Opening,
}

/// cbindgen:ignore
pub const BUCKETS: [&str; 14] = [
    "hce/01-08-unequal-count-gap2plus",
    "hce/01-08-unequal-count-gap0-1",
    "hce/01-08-equal-count-gap0-3",
    "hce/01-08-equal-count-gap4plus",
    "hce/09-16-gap0-1",
    "hce/09-16-gap2plus",
    "hce/17-24-gap0-1",
    "hce/17-24-gap2plus",
    "hce/25-32-unequal-material",
    "hce/25-32-equal-material",
    "hce/17-24-gap0-1-flanks",
    "pawns",
    "rooks",
    "opening",
];
const PAWNS: usize = 11;
const ROOKS: usize = 12;
const OPENING: usize = 13;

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

    pub fn training_bucket(&self) -> Option<usize> {
        let count = (self.white | self.black).count_ones();
        if count >= 25 && opening::matches(self) {
            return Some(OPENING);
        }
        if self.queens | self.knights | self.bishops == 0
            && self.pawns != 0
            && self.pawns & 0xff00_0000_0000_00ff == 0
            && (self.white & self.kings).count_ones() == 1
            && (self.black & self.kings).count_ones() == 1
        {
            if (self.white & self.rooks).count_ones() == 1
                && (self.black & self.rooks).count_ones() == 1
            {
                return Some(ROOKS);
            }
            if self.rooks == 0 {
                // A lone pawn goes to the exact, non-trainable KPvK bitbase.
                return (count > 3).then_some(PAWNS);
            }
        }
        let gap = self.material_gap();
        Some(match count {
            25.. if gap == 0 => 9,
            25.. => 8,
            17..=24 if gap >= 2 => 7,
            17..=24 if self.kings_on_home_flanks() => 10,
            17..=24 => 6,
            9..=16 if gap >= 2 => 5,
            9..=16 => 4,
            0..=8 if self.white.count_ones() == self.black.count_ones() => {
                if gap >= 4 {
                    3
                } else {
                    2
                }
            }
            0..=8 if gap < 2 => 1,
            0..=8 => 0,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(params::init);
    &STATE
}

pub trait Evaluator: Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn train(&mut self, _samples: &[Sample], _limit: i32) -> anyhow::Result<()> {
        Ok(())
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
    pub fn route(&self, board: &EvalBoard) -> &dyn Evaluator {
        match board.training_bucket() {
            Some(OPENING) => &self.opening,
            Some(PAWNS) => &self.pawns,
            Some(ROOKS) => &self.rooks,
            Some(i) => &self.buckets[i],
            None => &*kpk::KPK,
        }
    }

    #[cfg(feature = "training")]
    pub fn instances(&mut self) -> impl Iterator<Item = (&'static str, &mut dyn Evaluator)> {
        BUCKETS.into_iter().zip(
            self.buckets
                .iter_mut()
                .map(|h| h as &mut dyn Evaluator)
                .chain([
                    &mut self.pawns as &mut dyn Evaluator,
                    &mut self.rooks,
                    &mut self.opening,
                ]),
        )
    }
}

impl Evaluator for EvalState {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32 {
        self.route(board).eval(board, white_to_move)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    state.eval(board, white_to_move)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    fn board(fen: &str) -> EvalBoard {
        let b = fen.parse::<Fen>().unwrap().into_setup().board;
        EvalBoard {
            white: b.white().0,
            black: b.black().0,
            pawns: b.pawns().0,
            knights: b.knights().0,
            bishops: b.bishops().0,
            rooks: b.rooks().0,
            queens: b.queens().0,
            kings: b.kings().0,
        }
    }

    #[test]
    fn routes_openings_and_preserves_color_symmetry() {
        let state = chess_init();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            "rnbqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKB1R", // 25 pieces, three minors each
        ] {
            let b = board(fen);
            assert_eq!(b.training_bucket(), Some(OPENING));
            assert_eq!(state.eval(&b, true), state.opening.eval(&b, true));
        }
        let a = board("rnbqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R");
        let b = board("rnbqkb1r/pppp1ppp/5n2/4p3/8/8/PPPPPPPP/RNBQKBNR");
        assert_eq!(state.eval(&a, false), state.eval(&b, true));
    }

    #[cfg(feature = "training")]
    #[test]
    fn opening_training_reduces_clipped_error() {
        let mut opening = opening::Opening::default();
        let samples = [Sample::new("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b", 50).unwrap()];
        let before = total_error(&opening, &samples, 300);
        opening.train(&samples, 300).unwrap();
        assert!(total_error(&opening, &samples, 300) < before);
    }

    #[test]
    fn routes_hce_by_count_and_material() {
        let state = chess_init();
        for (fen, expected) in [
            ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR", 9), // 30
            ("r1bqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKBNR", 8),    // 25
            ("rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR", 6),       // 24
            ("rnbqkbnr/ppppp3/8/8/8/8/PPP5/RNBQKBNR", 7),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R4RK1", 10),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPP2/R4RK1", 7),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R", 6),
            ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", 6), // 17
            ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", 4),  // 16
            ("r3k2r/pp6/8/8/8/8/P7/R3K2R", 4),     // 9
            ("r3k2r/ppp5/8/8/8/8/P7/R3K2R", 5),
            ("r3k2r/p7/8/8/8/8/P7/R3K2R", 2), // 8
            ("r3k2r/8/8/8/8/8/PP6/R3K2R", 0),
            ("r3k2r/8/8/8/8/8/P7/R3K2R", 1),
            ("4k2r/8/8/8/8/8/8/3QK3", 3),
            ("4k2r/8/8/8/8/8/8/3BK3", 2),
            ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1", 8),
        ] {
            let b = board(fen);
            assert_eq!(b.training_bucket(), Some(expected), "{fen}");
            assert_eq!(
                chess_evaluate(state, &b, true),
                state.buckets[expected].eval(&b, true),
                "{fen}"
            );
        }
    }

    #[test]
    fn bishop_pair_override_only_affects_its_bucket() {
        let mut state = params::init();
        let early = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R");
        let late = board("4k3/8/8/8/8/8/8/2B1KB2");
        let before = chess_evaluate(&state, &late, true);
        let unchanged = chess_evaluate(&state, &early, true);
        let other_side = chess_evaluate(&state, &late, false);
        state.buckets[0].weights.bishop_pair += 50;
        assert_eq!(chess_evaluate(&state, &late, false), other_side - 50);
        assert_eq!(chess_evaluate(&state, &late, true), before + 50);
        assert_eq!(chess_evaluate(&state, &early, true), unchanged);
    }

    #[test]
    fn bishop_pairs_cancel() {
        let mut state = params::init();
        let both = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR");
        let before = chess_evaluate(&state, &both, true);
        state.buckets[9].weights.bishop_pair += 50;
        assert_eq!(chess_evaluate(&state, &both, true), before);
    }

    #[test]
    fn mirrored_positions_score_equally() {
        let state = chess_init();
        let a = board("4k3/3p4/8/1P6/3N4/8/8/4K3 w - - 0 1");
        let b = board("4k3/8/8/3n4/1p6/8/3P4/4K3 b - - 0 1");
        assert_eq!(
            chess_evaluate(state, &a, true),
            chess_evaluate(state, &b, false)
        );
        assert!(chess_evaluate(state, &a, true) > 0);
        assert!(chess_evaluate(state, &a, false) < 0);
    }

    #[test]
    fn king_prefers_safety_early_and_activity_late() {
        let state = chess_init();
        let early = &state.buckets[9].squares[5];
        let late = &state.buckets[0].squares[5];
        let (home, center) = (6, 27); // g1 and d4
        assert!(early[home][0] > early[center][0]);
        assert!(late[home][1] < late[center][1]);
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = params::init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for values in &mut state.buckets[0].squares[4] {
            values[0] += 100;
            values[1] += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
