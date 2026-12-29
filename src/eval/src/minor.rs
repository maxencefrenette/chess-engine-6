//! One minor piece per side, with separate weights for each matchup.
use crate::{
    EvalBoard,
    bitboard::{CENTRALITY, orient, passed_pawns, pawn_attacks},
    see::See,
};
use shakmaty::{Bitboard, Square, attacks};

const N: usize = 36;
crate::linear::linear_weights! { Minor, passed, N;
    tempo, pawn, extra, two_up, split_passers, lone, single_wing, advance, supported, doubled, both_wings,
    king_center, king_activity, bishop, bishop_pawns, bishop_targets,
    mobility, minor_center, outpost, pawn_threat, weak_pawns, hanging,
    passer_support, blocked, defended_push, free_push, promotion_control,
    connected, capture, minor_capture,
}

struct Side {
    own: u64,
    pawns: u64,
    king: Square,
    piece: Square,
    bishop: bool,
    moves: u64,
    control: u64,
    attacks: u64,
}

impl Side {
    fn new(b: &EvalBoard, white: bool) -> Self {
        let own = if white { b.white } else { b.black };
        let pawns = b.pawns & own;
        let king = Square::new((b.kings & own).trailing_zeros());
        let piece = Square::new(((b.knights | b.bishops) & own).trailing_zeros());
        let bishop = b.bishops & own != 0;
        let moves = if bishop {
            attacks::bishop_attacks(piece, Bitboard(b.white | b.black))
        } else {
            attacks::knight_attacks(piece)
        }
        .0;
        let control = pawn_attacks(pawns, white);
        let attacks = moves | control | attacks::king_attacks(king).0;
        Self {
            own,
            pawns,
            king,
            piece,
            bishop,
            moves,
            control,
            attacks,
        }
    }
}

impl Minor {
    fn side(us: &Side, them: &Side, white: bool) -> Self {
        let relative = orient(white);
        let pawns = relative(us.pawns);
        let enemy = relative(them.pawns);
        let passed = passed_pawns(pawns, enemy);
        const FILE_A: u64 = 0x0101_0101_0101_0101;
        let mut t = Self {
            pawn: pawns.count_ones() as i32,
            ..Self::default()
        };
        let diff = t.pawn - enemy.count_ones() as i32;
        t.extra = i32::from(diff > 0);
        t.lone = i32::from(t.pawn == 1 && enemy == 0);
        t.two_up = i32::from(diff >= 2);
        const LEFT: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        t.split_passers = i32::from(passed & LEFT != 0 && passed & !LEFT != 0);
        let all = pawns | enemy;
        t.single_wing = i32::from(diff > 0 && (all & LEFT == 0 || all & !LEFT == 0));
        t.supported = (us.pawns & us.control).count_ones() as i32;
        let mut files = pawns;
        files |= files >> 8;
        files |= files >> 16;
        files |= files >> 32;
        t.doubled = t.pawn - (files & 255).count_ones() as i32;
        t.both_wings = i32::from(files & 15 != 0 && files & 240 != 0);
        t.king_center = CENTRALITY[us.king as usize];
        t.minor_center = CENTRALITY[us.piece as usize];
        t.mobility = (us.moves & !(us.own | them.control)).count_ones() as i32;
        t.outpost = i32::from(Bitboard(us.control & !them.control).contains(us.piece));
        t.pawn_threat = i32::from(Bitboard(us.control).contains(them.piece));
        t.hanging = i32::from(Bitboard(us.attacks & !them.attacks).contains(them.piece));
        t.weak_pawns = (us.attacks & them.pawns & !them.attacks).count_ones() as i32;
        if us.bishop {
            let dark = 0xaa55_aa55_aa55_aa55;
            let color = if Bitboard(dark).contains(us.piece) {
                dark
            } else {
                !dark
            };
            t.bishop = 1;
            t.bishop_pawns = (us.pawns & color).count_ones() as i32;
            t.bishop_targets = (them.pawns & color).count_ones() as i32;
        }
        let ours = relative(us.attacks);
        let theirs = relative(them.attacks);
        let occupied = relative(us.own | them.own);
        let (king, defender) = if white {
            (us.king, them.king)
        } else {
            (us.king.flip_vertical(), them.king.flip_vertical())
        };
        for sq in Bitboard(pawns) {
            let rank = sq.rank() as usize;
            t.advance += rank as i32 - 1;
            let push = Square::new(sq as u32 + 8);
            let proximity = defender.distance(push) as i32 - king.distance(push) as i32;
            t.king_activity += proximity;
            if !Bitboard(passed).contains(sq) {
                continue;
            }
            t.passed[rank - 1] += 1;
            t.passer_support += proximity;
            let next = 1u64 << push as u32;
            let path = FILE_A << push as u32;
            t.blocked += i32::from(next & occupied != 0);
            t.defended_push += i32::from(next & ours != 0);
            t.free_push += i32::from(path & (theirs | occupied) == 0) * rank as i32;
            t.promotion_control += i32::from(path & theirs & 0xff00000000000000 != 0);
            t.connected +=
                i32::from(((FILE_A << sq.file() as u32) >> 1) & !(FILE_A << 7) & passed != 0);
        }
        t
    }

    fn features(b: &EvalBoard, white: bool) -> [i32; N] {
        let us = Side::new(b, white);
        let them = Side::new(b, !white);
        let mut a = Self::side(&us, &them, white);
        let d = Self::side(&them, &us, !white).vector();
        a.tempo = 1;
        let gain =
            See([1, 3, 3, 5, 9]).capture_bonus(b, white, us.attacks & them.own, them.attacks);
        a.capture = i32::from(gain > 0);
        a.minor_capture = i32::from(gain >= 3);
        // A defender can sacrifice the minor for the last pawn. Discount quiet lone-pawn advantages.
        let scale = if b.pawns.count_ones() == 1 && gain == 0 {
            1
        } else {
            3
        };
        let a = a.vector();
        std::array::from_fn(|i| (a[i] - d[i]) * scale)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Evaluator, EvaluatorId, bitboard::board, chess_init};

    #[test]
    fn selects_one_minor_per_side_with_pawns() {
        for (fen, name) in [
            ("2b4k/8/8/8/8/8/P7/4KB2", "bvb-same"),
            ("2b4k/8/8/8/8/8/P7/2B1K3", "bvb-opposite"),
            ("2b4k/8/8/8/8/8/P7/1N2K3", "bvn"),
            ("1n5k/8/8/8/8/8/P7/2B1K3", "bvn"),
            ("1n5k/8/8/8/8/8/P7/1N2K3", "nvn"),
        ] {
            let b = board(fen);
            assert_eq!(b.evaluator_id().name(), name);
        }
        for fen in [
            "2b4k/8/8/8/8/8/8/4KB2",
            "1n5k/8/8/8/8/8/8/1N2K3",
            "7k/8/8/8/8/8/P7/1NB1K3",
            "1n5k/8/8/8/8/8/P7/R1B1K3",
            "1n5k/8/8/8/8/8/P7/1NB1K3",
        ] {
            assert!(
                !matches!(
                    board(fen).evaluator_id(),
                    EvaluatorId::Bvn
                        | EvaluatorId::Nvn
                        | EvaluatorId::BvbSame
                        | EvaluatorId::BvbOpposite
                ),
                "{fen}"
            );
        }
    }

    #[test]
    fn color_reversal_preserves_minor_scores() {
        let state = chess_init();
        let a = board("6k1/p4n2/8/2P5/4B3/8/P6P/2K5");
        let b = board("2k5/p6p/8/4b3/2p5/8/P4N2/6K1");
        for white in [true, false] {
            assert_eq!(state.eval(&a, white), state.eval(&b, !white));
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn cached_training_improves_the_actual_score() {
        use crate::{Sample, total_error};
        let mut minor = super::Minor::default();
        let samples = [Sample::test("1n5k/8/8/8/8/8/PP6/1N2K3 w", 150)];
        let initial = total_error(&minor, &samples, 300);
        let loss = minor.train(&samples, 300).unwrap();
        assert_eq!(loss.before, initial);
        assert_eq!(loss.after, total_error(&minor, &samples, 300));
        assert!(loss.after < initial);
    }
}
