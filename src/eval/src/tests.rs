use super::*;
use crate::bitboard::board;
use EvaluatorId::Hce as Route;
use HceId::*;
use QueenlessId::*;

#[test]
fn routes_openings_and_preserves_color_symmetry() {
    let state = chess_init();
    for (fen, id) in [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            OpeningEqualPawns,
        ),
        (
            "rnbqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKB1R",
            OpeningUnequalPawns,
        ), // 25 pieces, three minors each
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id(), Route(id));
        assert_eq!(state.eval(&b, true), state.hce[id as usize].eval(&b, true));
    }
    let a = board("rnbqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R");
    let b = board("rnbqkb1r/pppp1ppp/5n2/4p3/8/8/PPPPPPPP/RNBQKBNR");
    assert_eq!(state.eval(&a, false), state.eval(&b, true));
}

#[cfg(feature = "training")]
#[test]
fn opening_training_reduces_clipped_error() {
    let mut opening = Hce::default();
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
        (
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR",
            Route(OpeningEqualMaterial),
        ), // 30
        (
            "r1bqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKBNR",
            Route(OpeningUnequalMaterial),
        ), // 25
        (
            "rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR",
            Route(Mid23To24CloseTwoQueens),
        ), // 24
        (
            "rnbqkbnr/ppppp3/8/8/8/8/PPP5/RNBQKBNR",
            Route(Mid21To24WideTwoQueens),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R4RK1",
            Route(MidFlanksCloseOther),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPP2/R4RK1",
            Route(Mid17To20WideOther),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R",
            Route(Mid21To22CloseOther),
        ),
        (
            "rnbqkbnr/pp6/8/8/8/8/PP6/RNBQKBNR",
            Route(Mid19To20CloseTwoQueens),
        ), // 20
        (
            "rnbqkbnr/pppp4/8/8/8/8/P7/RNBQKBNR",
            Route(Mid21To24WideTwoQueens),
        ), // 21
        (
            "rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR",
            Route(Mid17To18CloseTwoQueens),
        ), // 17
        ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", Route(End15To16CloseQueens)), // 16
        (
            "r3k2r/pppp4/8/8/8/8/PPP5/R3K2R",
            EvaluatorId::Queenless(End13To14CloseQueenless),
        ), // 13
        (
            "r3k2r/ppp5/8/8/8/8/PPP5/R3K2R",
            EvaluatorId::Queenless(End11To12CloseQueenless),
        ), // 12
        (
            "r3k2r/ppp5/8/8/8/8/8/R3K2R",
            EvaluatorId::Queenless(End9To12WideOddQueenless),
        ), // 9, odd and unbalanced
        (
            "r3k2r/pp6/8/8/8/8/P7/R3K2R",
            EvaluatorId::Queenless(End9To10CloseQueenless),
        ), // 9
        (
            "r3k2r/ppp5/8/8/8/8/P7/R3K2R",
            EvaluatorId::Queenless(End9To12WideEvenQueenless),
        ),
        ("r3k2r/p7/8/8/8/8/P7/R3K2R", Route(Equal2P)), // 8
        ("r3k2r/8/8/8/8/8/PP6/R3K2R", Route(UnequalWideWithRook2P)),
        ("r3k2r/8/8/8/8/8/P7/R3K2R", Route(UnequalClose0To1PQ)),
        ("4k2r/8/8/8/8/8/8/3QK3", Route(EqualWideNoMinor0To1PQ)),
        ("4k2r/8/8/8/8/8/8/3BK3", EvaluatorId::RookBishop),
        (
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1",
            Route(OpeningUnequalMaterial),
        ),
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id(), expected, "{fen}");
        assert_eq!(
            chess_evaluate(state, &b, true),
            state.evaluator(expected).eval(&b, true),
            "{fen}"
        );
    }
}

#[test]
fn queen_presence_and_piece_count_select_the_trained_weights() {
    for (fen, name) in [
        (
            "r3k2r/pp6/8/8/8/8/P7/R3K2R",
            "endgame/09-10-gap0-1-queenless",
        ),
        ("q3k2r/pp6/8/8/8/8/P7/Q3K2R", "endgame/09-10-gap0-1-queens"),
        (
            "r2qk2r/pppp4/8/8/8/8/P7/R2QK2R",
            "endgame/13-16-gap2plus-odd-queens",
        ),
        (
            "r2qk2r/pppp4/8/8/8/8/PP6/R2QK2R",
            "endgame/13-16-gap2plus-even-queens",
        ),
        (
            "r2qk2r/ppppp3/8/8/8/8/PPPPP3/R2QK2R",
            "middlegame/17-18-gap0-1-2q",
        ),
        (
            "r2bk2r/ppppp3/8/8/8/8/PPPPP3/R2BK2R",
            "middlegame/17-18-gap0-1-other",
        ),
    ] {
        assert_eq!(board(fen).evaluator_id().name(), name, "{fen}");
    }
}

#[test]
fn rook_endings_cap_the_pawn_bucket_at_eight() {
    for count in 1..=16 {
        let mut b = board("4k2r/8/8/8/8/8/8/R3K3");
        b.pawns = ((1 << count) - 1) << 8;
        b.white |= b.pawns & 0xff00;
        b.black |= b.pawns & 0xff0000;
        let id = b.evaluator_id();
        assert_eq!(
            id.name(),
            if count >= 8 {
                "endgame/rooks-8pplus".to_owned()
            } else {
                format!("endgame/rooks-{count}p")
            }
        );
        let (lo, hi) = id.piece_range();
        assert!((lo..=hi).contains(&(count as u32 + 4)));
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
        assert_eq!(b.evaluator_id().name(), name, "{fen}");
    }
}

#[test]
fn bishop_pair_override_only_affects_its_bucket() {
    let mut state = registry::init();
    let early = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R");
    let late = board("4k3/8/8/8/8/8/8/2B1KB2");
    for expert in state.hce[UnequalWideRookless0P as usize].experts.iter_mut() {
        expert.calibration = Default::default();
    }
    let before = chess_evaluate(&state, &late, true);
    let unchanged = chess_evaluate(&state, &early, true);
    let other_side = chess_evaluate(&state, &late, false);
    for expert in state.hce[UnequalWideRookless0P as usize].experts.iter_mut() {
        expert.weights.bishop_pair += 50;
    }
    assert_eq!(chess_evaluate(&state, &late, false), other_side - 50);
    assert_eq!(chess_evaluate(&state, &late, true), before + 50);
    assert_eq!(chess_evaluate(&state, &early, true), unchanged);
}

#[test]
fn bishop_pairs_cancel() {
    let mut state = registry::init();
    let both = board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR");
    let before = chess_evaluate(&state, &both, true);
    for expert in state.hce[OpeningEqualMaterial as usize].experts.iter_mut() {
        expert.weights.bishop_pair += 50;
    }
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
    // Test complete positions because shelter, attacks, and distance to
    // passed pawns now contribute alongside the king's square.
    let home = board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1");
    let center = board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NK1N2/PPPP1PPP/R1BQ1R2");
    assert_eq!(home.evaluator_id(), Route(OpeningEqualPawns));
    assert!(state.eval(&home, true) > state.eval(&center, true));
    let home = board("6kr/7p/8/3P4/8/8/8/R5K1");
    let center = board("6kr/7p/8/3P4/3K4/8/8/R7");
    assert!(state.eval(&home, true) < state.eval(&center, true));
}

#[test]
fn promoted_queens_use_supplied_material() {
    let mut state = registry::init();
    let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
    for expert in state.hce[UnequalWideRookless0P as usize].experts.iter_mut() {
        expert.calibration = Default::default();
    }
    let before = chess_evaluate(&state, &b, true);
    for expert in state.hce[UnequalWideRookless0P as usize].experts.iter_mut() {
        expert.weights.material[4] += 100;
    }
    assert_eq!(chess_evaluate(&state, &b, true), before + 200);
}

#[test]
fn selects_one_minor_per_side_with_pawns() {
    for (fen, name) in [
        ("2b4k/8/8/8/8/8/P7/4KB2", "endgame/bvb-same"),
        ("2b4k/8/8/8/8/8/P7/2B1K3", "endgame/bvb-opposite-1p"),
        ("2b4k/8/8/8/8/8/P7/1N2K3", "endgame/bvn"),
        ("1n5k/8/8/8/8/8/P7/2B1K3", "endgame/bvn"),
        ("1n5k/8/8/8/8/8/P7/1N2K3", "endgame/nvn"),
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
                EvaluatorId::Queenless(BishopKnight)
                    | EvaluatorId::Queenless(Knights)
                    | EvaluatorId::Queenless(BishopsSame)
                    | EvaluatorId::Queenless(BishopsOpposite)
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
    let mut minor = crate::hce::Hce::default();
    let samples = [Sample::test("1n5k/8/8/8/8/8/PP6/1N2K3 w", 150)];
    let initial = total_error(&minor, &samples, 300);
    let loss = minor.train(&samples, 300).unwrap();
    assert_eq!(loss.before, initial);
    assert_eq!(loss.after, total_error(&minor, &samples, 300));
    assert!(loss.after < initial);
}

#[test]
fn requires_one_rook_each_and_at_least_one_pawn() {
    for (fen, expected) in [
        ("4k2r/8/8/8/8/8/P7/R3K3", EvaluatorId::Queenless(Rooks1P)),
        (
            "4k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K3",
            EvaluatorId::Queenless(Rooks8PlusP),
        ),
        ("4k2r/8/8/8/8/8/8/R3K3", EvaluatorId::RookDuel),
        ("4k3/8/8/8/8/8/P7/R3K2R", Route(UnequalWideWithRook1P)),
        ("4k2r/8/8/8/8/8/P7/RN2K3", Route(UnequalWideWithRook1P)),
    ] {
        assert_eq!(board(fen).evaluator_id(), expected);
    }
}

#[test]
fn color_reversal_preserves_rooks_scores() {
    let white = board("4k2r/6p1/8/1P6/8/8/5P2/1R2K3");
    let black = board("1r2k3/5p2/8/8/1p6/8/6P1/4K2R");
    assert_eq!(
        chess_init().eval(&white, true),
        chess_init().eval(&black, false)
    );
}

#[test]
fn blocked_rook_cannot_support_a_passer() {
    let mut rooks = chess_init().queenless[Rooks2P as usize].clone();
    for expert in rooks.experts.iter_mut() {
        expert.calibration = Default::default();
    }
    let clear = board("4k2r/6p1/8/1P6/8/8/8/1R2K3");
    let blocked = board("4k2r/6p1/8/1P6/8/1K6/8/1R6");
    let before = rooks.eval(&clear, true);
    let other = rooks.eval(&blocked, true);
    for expert in rooks.experts.iter_mut() {
        expert.weights.passer_rook_behind += 100;
    }
    assert_eq!(rooks.eval(&clear, true), before + 100);
    assert_eq!(rooks.eval(&blocked, true), other);
}

#[test]
fn routes_only_multi_pawn_endings() {
    for (fen, expected) in [
        ("7k/8/8/8/8/8/PP6/K7", EvaluatorId::Pawns(PawnId::Two)),
        (
            "7k/pppppppp/8/8/8/8/PPPPPPPP/K7",
            EvaluatorId::Pawns(PawnId::NinePlus),
        ),
        ("7k/8/8/8/8/8/P7/K7", EvaluatorId::Kpk),
        ("7k/8/8/8/8/8/PP6/KN6", Route(UnequalWideRookless2P)),
    ] {
        assert_eq!(board(fen).evaluator_id(), expected);
    }
}

#[test]
fn color_reversal_preserves_pawns_scores() {
    let white = board("7k/8/8/2P5/8/5p2/8/K7");
    let black = board("k7/8/5P2/8/2p5/8/8/7K");
    assert_eq!(
        chess_init().eval(&white, true),
        chess_init().eval(&black, false)
    );
}

#[cfg(feature = "training")]
#[test]
fn training_targets_the_same_instances_as_inference() {
    let mut state = registry::init();
    let expected: Vec<_> = EvaluatorId::trainable()
        .map(|id| (id, std::ptr::from_ref(state.evaluator(id)).cast::<()>()))
        .collect();
    let actual: Vec<_> = state
        .instances()
        .map(|(id, expert)| (id, std::ptr::from_ref(expert).cast::<()>()))
        .collect();
    assert_eq!(actual, expected);
}
