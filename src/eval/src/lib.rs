//! Static evaluation in Stockfish internal units, from the side to move.

mod bitboard;
mod draw;
mod hce;
mod kpk;
mod linear;
mod minor;
mod opening;
mod params;
mod pawns;
mod rooks;
#[cfg(feature = "scoring")]
mod sample;
mod see;
#[cfg(feature = "training")]
mod train;

pub use bitboard::EvalBoard;
#[cfg(feature = "scoring")]
pub use sample::{Sample, total_error};

use hce::Hce;
use std::sync::LazyLock;

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    buckets: [Hce; HCE_COUNT],
    endgames: [Hce; 19],
    pawns: pawns::Pawns,
    rooks: rooks::Rooks,
    opening: opening::Opening,
    minors: [minor::Minor; 4],
}

/// cbindgen:ignore
pub const BUCKETS: [&str; MINOR + 4] = [
    "hce/09-10-gap0-1",
    "hce/11-12-gap0-1",
    "hce/13-14-gap0-1",
    "hce/15-16-gap0-1",
    "hce/09-16-gap2plus-even",
    "hce/09-16-gap2plus-odd",
    "hce/17-18-gap0-1",
    "hce/19-20-gap0-1",
    "hce/21-22-gap0-1",
    "hce/23-24-gap0-1",
    "hce/17-20-gap2plus",
    "hce/21-24-gap2plus",
    "hce/17-24-gap0-1-flanks",
    "hce/25-32-unequal-material",
    "hce/25-32-equal-material",
    "pawns",
    "rooks",
    "opening",
    "endgame/unequal-gap2plus-rookless-0p",
    "endgame/unequal-gap2plus-rookless-1p",
    "endgame/unequal-gap2plus-rookless-2p",
    "endgame/unequal-gap2plus-rookless-3pplus",
    "endgame/unequal-gap2plus-rook-0p",
    "endgame/unequal-gap2plus-rook-1p",
    "endgame/unequal-gap2plus-rook-2p",
    "endgame/unequal-gap2plus-rook-3pplus",
    "endgame/unequal-gap0-1-0-1pq",
    "endgame/unequal-gap0-1-2pq",
    "endgame/unequal-gap0-1-3pluspq",
    "endgame/equal-gap0-3-0p",
    "endgame/equal-gap0-3-1p",
    "endgame/equal-gap0-3-2p",
    "endgame/equal-gap0-3-3pplus",
    "endgame/equal-gap4plus-no-minor-0-1pq",
    "endgame/equal-gap4plus-no-minor-2pluspq",
    "endgame/equal-gap4plus-minor-0-1pq",
    "endgame/equal-gap4plus-minor-2pluspq",
    "bvb-same",
    "bvb-opposite",
    "bvn",
    "nvn",
];
const HCE_COUNT: usize = 15;
const PAWNS: usize = HCE_COUNT;
const ROOKS: usize = PAWNS + 1;
const OPENING: usize = ROOKS + 1;
const ENDGAME: usize = OPENING + 1;
const MINOR: usize = ENDGAME + 19;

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
    fn endgame_bucket(&self, gap: u32) -> usize {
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

    /// Exact draws and KPvK have no trainable weights.
    pub fn training_bucket(&self) -> Option<usize> {
        if draw::insufficient_material(self) {
            return None;
        }
        let count = (self.white | self.black).count_ones();
        if count >= 25 && opening::matches(self) {
            return Some(OPENING);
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
                return Some(
                    MINOR
                        + match self.bishops.count_ones() {
                            0 => 3,
                            1 => 2,
                            _ => usize::from(Hce::opposite_bishops(self)),
                        },
                );
            }
            if minors == 0
                && (self.white & self.rooks).count_ones() == 1
                && (self.black & self.rooks).count_ones() == 1
            {
                return Some(ROOKS);
            }
            if self.rooks | minors == 0 {
                // A lone pawn goes to the exact, non-trainable KPvK bitbase.
                return (count > 3).then_some(PAWNS);
            }
        }
        let gap = self.material_gap();
        Some(match count as usize {
            0..=8 => ENDGAME + self.endgame_bucket(gap),
            // Odd counts guarantee unequal piece counts, even at the same material gap.
            n @ 9..=16 if gap >= 2 => 4 + n % 2,
            n @ 9..=16 => (n - 9) / 2,
            n @ 17..=24 if gap >= 2 => 10 + (n - 17) / 4,
            17..=24 if self.kings_on_home_flanks() => 12,
            n @ 17..=24 => 6 + (n - 17) / 2,
            _ if gap == 0 => 14,
            _ => 13,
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
    fn route(&self, board: &EvalBoard) -> &dyn Evaluator {
        match board.training_bucket() {
            Some(OPENING) => &self.opening,
            Some(PAWNS) => &self.pawns,
            Some(ROOKS) => &self.rooks,
            Some(i) if i >= MINOR => &self.minors[i - MINOR],
            Some(i) if i >= ENDGAME => &self.endgames[i - ENDGAME],
            Some(i) => &self.buckets[i],
            None if board.pawns == 0 => &draw::Draw,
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
                ])
                .chain(self.endgames.iter_mut().map(|h| h as &mut dyn Evaluator))
                .chain(self.minors.iter_mut().map(|h| h as &mut dyn Evaluator)),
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
    use crate::bitboard::board;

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
        let samples = [Sample::test(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b",
            50,
        )];
        let before = total_error(&opening, &samples, 300);
        opening.train(&samples, 300).unwrap();
        assert!(total_error(&opening, &samples, 300) < before);
    }

    #[test]
    fn routes_hce_by_count_and_material() {
        let state = chess_init();
        for (fen, expected) in [
            ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR", 14), // 30
            ("r1bqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKBNR", 13),    // 25
            ("rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR", 9),        // 24
            ("rnbqkbnr/ppppp3/8/8/8/8/PPP5/RNBQKBNR", 11),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R4RK1", 12),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPP2/R4RK1", 10),
            ("2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R", 8),
            ("rnbqkbnr/pp6/8/8/8/8/PP6/RNBQKBNR", 7),   // 20
            ("rnbqkbnr/pppp4/8/8/8/8/P7/RNBQKBNR", 11), // 21
            ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", 6),      // 17
            ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", 3),       // 16
            ("r3k2r/pppp4/8/8/8/8/PPP5/R3K2R", 2),      // 13
            ("r3k2r/ppp5/8/8/8/8/PPP5/R3K2R", 1),       // 12
            ("r3k2r/ppp5/8/8/8/8/8/R3K2R", 5),          // 9, odd and unbalanced
            ("r3k2r/pp6/8/8/8/8/P7/R3K2R", 0),          // 9
            ("r3k2r/ppp5/8/8/8/8/P7/R3K2R", 4),
            ("r3k2r/p7/8/8/8/8/P7/R3K2R", ENDGAME + 13), // 8
            ("r3k2r/8/8/8/8/8/PP6/R3K2R", ENDGAME + 6),
            ("r3k2r/8/8/8/8/8/P7/R3K2R", ENDGAME + 8),
            ("4k2r/8/8/8/8/8/8/3QK3", ENDGAME + 15),
            ("4k2r/8/8/8/8/8/8/3BK3", ENDGAME + 11),
            ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1", 13),
        ] {
            let b = board(fen);
            assert_eq!(b.training_bucket(), Some(expected), "{fen}");
            assert_eq!(
                chess_evaluate(state, &b, true),
                if expected >= ENDGAME {
                    state.endgames[expected - ENDGAME].eval(&b, true)
                } else {
                    state.buckets[expected].eval(&b, true)
                },
                "{fen}"
            );
        }
    }

    #[test]
    fn routes_material_endings_by_pawns_queens_and_minors() {
        for (fen, name) in [
            (
                "4k3/8/8/8/8/8/PPP5/2B1K3",
                "endgame/unequal-gap2plus-rookless-3pplus",
            ),
            (
                "4k3/8/8/8/8/8/PPP5/R3K3",
                "endgame/unequal-gap2plus-rook-3pplus",
            ),
            ("4k2r/8/8/8/8/8/PP6/2B1K3", "endgame/unequal-gap0-1-2pq"),
            (
                "4k2r/8/8/8/8/8/8/3QK3",
                "endgame/equal-gap4plus-no-minor-0-1pq",
            ),
            (
                "4k3/p7/8/8/8/8/8/3QK3",
                "endgame/equal-gap4plus-no-minor-2pluspq",
            ),
            (
                "4k1n1/8/8/8/8/8/8/3QK3",
                "endgame/equal-gap4plus-minor-0-1pq",
            ),
            (
                "4k1n1/p7/8/8/8/8/P7/3QK3",
                "endgame/equal-gap4plus-minor-2pluspq",
            ),
        ] {
            let b = board(fen);
            assert_eq!(BUCKETS[b.training_bucket().unwrap()], name, "{fen}");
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
        state.endgames[0].weights.bishop_pair += 50;
        assert_eq!(chess_evaluate(&state, &late, false), other_side - 50);
        assert_eq!(chess_evaluate(&state, &late, true), before + 50);
        assert_eq!(chess_evaluate(&state, &early, true), unchanged);
    }

    #[test]
    fn bishop_pairs_cancel() {
        let mut state = params::init();
        let both = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR");
        let before = chess_evaluate(&state, &both, true);
        state.buckets[14].weights.bishop_pair += 50;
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
        let early = &state.buckets[14].squares[5];
        let late = &state.endgames[0].squares[5];
        let (home, center) = (6, 27); // g1 and d4
        assert!(early[home] > early[center]);
        assert!(late[home] < late[center]);
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = params::init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for value in &mut state.endgames[0].squares[4] {
            *value += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
