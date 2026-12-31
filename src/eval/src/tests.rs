use super::*;
use crate::bitboard::board;
use EvaluatorId::General as Route;
use GeneralId::*;
use QueenlessId::*;

#[test]
fn routes_openings_and_preserves_color_symmetry() {
    let state = test_state();
    for (fen, id) in [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            OpeningEqualPawnsFullMinors,
        ),
        (
            "2kr1bnr/pppppppp/2n1bq2/8/8/2N1BN2/PPPPPPPP/R2Q1BKR",
            OpeningEqualPawnsFullMinorsOppositeFlanks,
        ),
        (
            "rnbqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKB1R",
            OpeningUnequalPawns,
        ), // 25 pieces, three minors each
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id(), Route(id));
        assert_eq!(
            state.eval(&b, true),
            state.general[id as usize].eval(&b, true)
        );
    }
    let a = board("rnbqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R");
    let b = board("rnbqkb1r/pppp1ppp/5n2/4p3/8/8/PPPPPPPP/RNBQKBNR");
    assert_eq!(state.eval(&a, false), state.eval(&b, true));
}

#[test]
fn central_pawn_structure_routes_within_the_same_material() {
    // Eight minors, seven pawns per side. An empty file wins over a lock on the other.
    for (ranks, expected) in [
        ("ppppppp1/8/8/8/8/PPPPPPP1", OpeningEqualPawnsFullMinors),
        ("ppppppp1/8/8/8/8/PPP1PPPP", EqualPawns8MinorsSemiOpen),
        ("ppp1pppp/8/8/8/8/PPP1PPPP", EqualPawns8MinorsOpen),
        ("pppp1pp1/8/4p3/4P3/8/PPPP1PP1", EqualPawns8MinorsLocked),
        ("ppp2ppp/8/4p3/4P3/8/PPP2PPP", EqualPawns8MinorsOpen),
    ] {
        let b = board(&format!("rnbqkbnr/{ranks}/RNBQKBNR"));
        assert_eq!(b.evaluator_id(), Route(expected), "{ranks}");
    }
}

#[test]
fn king_placement_refines_some_opening_centers() {
    for (back, expected) in [
        ("R1BQKBNR", EqualPawnsOpen),
        ("R1BQ1RK1", UnequalMaterialFlankKingsOpen),
        ("RNBQBRK1", EqualPawnsFlankKingsOpen),
    ] {
        let b = board(&format!("r1bqnrk1/ppp1pppp/2b5/8/8/8/PPP1PPPP/{back}"));
        assert_eq!(b.evaluator_id(), Route(expected));
    }
}

#[cfg(feature = "training")]
#[test]
fn opening_training_reduces_clipped_error() {
    let mut opening = Activity::new(activity::Profile::Opening);
    let samples =
        crate::sample::test_frame("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b", &[50]);
    let before = total_error(&opening, &samples, 300).unwrap();
    opening
        .train(&samples, 300, &crate::TrainingConfig::test())
        .unwrap();
    assert!(total_error(&opening, &samples, 300).unwrap() < before);
}

#[test]
fn routes_general_by_count_and_material() {
    let state = test_state();

    for (fen, expected) in [
        (
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR",
            Route(OpeningEqualMaterialQueenless),
        ), // 30
        (
            "r1bqkb1r/ppppp3/8/8/8/8/PPPPPP2/RNBQKBNR",
            Route(OpeningUnequalMaterial),
        ), // 25
        (
            "rnbqkbnr/pppp4/8/8/8/8/PPPP4/RNBQKBNR",
            Route(Mid23To24Close2Q4R),
        ), // 24
        (
            "rnbqkbnr/ppppp3/8/8/8/8/PPP5/RNBQKBNR",
            Route(Mid21To24Wide2Q4R),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R4RK1",
            Route(MidOppositeFlanksCloseNoQueen),
        ),
        (
            "r4rk1/pppppppp/8/8/8/8/PPPPPPPP/R4RK1",
            Route(Mid21To24FlanksCloseNoQueen4R),
        ),
        (
            "2kr1q1r/pppppppp/8/8/8/8/PPPPPPPP/R2Q1RK1",
            Route(MidOppositeFlanksCloseTwoQueens),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPP2/R4RK1",
            Route(Mid17To20WideNoQueen),
        ),
        (
            "2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R",
            Route(Mid21To22CloseNoQueen),
        ),
        (
            "rnbqkbnr/pp6/8/8/8/8/PP6/RNBQKBNR",
            Route(Mid19To20CloseTwoQueens),
        ), // 20
        (
            "rnbqkbnr/pppp4/8/8/8/8/P7/RNBQKBNR",
            Route(Mid21To24Wide2Q4R),
        ), // 21
        (
            "rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR",
            Route(Mid17To18CloseTwoQueens),
        ), // 17
        ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", Route(End15To16CloseQueens)), // 16
        (
            "r3k2r/pppp4/8/8/8/8/PPP5/R3K2R",
            EvaluatorId::Queenless(KRRPPPPvKRRPPP),
        ), // 13
        (
            "r3k2r/ppp5/8/8/8/8/PPP5/R3K2R",
            EvaluatorId::Queenless(KRRPPPvKRRPPP),
        ), // 12
        (
            "r3k2r/ppp5/8/8/8/8/8/R3K2R",
            EvaluatorId::Queenless(End9To12WideOddQueenless),
        ), // 9, odd and unbalanced
        (
            "r3k2r/pp6/8/8/8/8/P7/R3K2R",
            EvaluatorId::Queenless(KRRPPvKRRP),
        ), // 9
        (
            "r3k2r/ppp5/8/8/8/8/P7/R3K2R",
            EvaluatorId::Queenless(KRRPPPvKRRP),
        ),
        ("r3k2r/p7/8/8/8/8/P7/R3K2R", Route(Equal2P)), // 8
        ("r3k2r/8/8/8/8/8/PP6/R3K2R", Route(UnequalWideWithRook2P)),
        ("r3k2r/8/8/8/8/8/P7/R3K2R", Route(UnequalClose0To1PQ)),
        ("4k2r/8/8/8/8/8/8/3QK3", Route(EqualWideNoMinor0To1PQ)),
        ("4k2r/8/8/8/8/8/8/3BK3", EvaluatorId::KRvKB),
        (
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1",
            Route(OpeningUnequalMaterial),
        ),
        (
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBN1",
            Route(OpeningUnequalMaterialQueenless),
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
fn distinguishes_material_within_a_piece_count_bucket() {
    use EvaluatorId::Queenless;
    for (fen, id) in [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPP1/RNBQKBNR",
            Route(OpeningUnequalPawnsFullMinors),
        ),
        (
            "rnbqkb1r/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R",
            Route(OpeningEqualPawns),
        ),
        (
            "r2qk3/pppppp2/8/8/8/8/PPPPPP2/R2QK3",
            Route(Mid17To18Close2Q2R),
        ),
        (
            "r2bk3/pppppp2/8/8/8/8/PPPPPP2/R2BK3",
            Route(Mid17To18CloseNoQueen2R),
        ),
        ("r2bk3/pp6/8/8/8/8/PP6/R2BK3", Queenless(KRBPPvKRBPP)),
        ("r2bk3/pp6/8/8/8/8/PP6/R1B1K3", Queenless(SameKRBPPvKRBPP)),
        (
            "1n1bk3/pp6/8/8/8/8/PP6/1N1BK3",
            Queenless(End9To10CloseNoMajors),
        ),
        (
            "r2bk3/pppp4/8/8/8/8/P7/R2BK3",
            Queenless(End9To12WideOddOneRookEach),
        ),
        (
            "3qk3/pppp4/8/8/8/8/P7/3QK3",
            Route(End9To12WideOddQueenDuel),
        ),
        (
            "3qk3/ppppp3/8/8/8/8/P7/3QK3",
            Route(End9To12WideEvenQueenDuel),
        ),
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id(), id, "{fen}");
        let reversed = EvalBoard {
            white: b.black,
            black: b.white,
            ..b
        };
        assert_eq!(reversed.evaluator_id(), id, "{fen}");
    }
}

#[test]
fn queen_presence_and_piece_count_select_the_trained_weights() {
    for (fen, name) in [
        ("r3k2r/pp6/8/8/8/8/P7/R3K2R", "endgame/rrvrr/KRRPPvKRRP"),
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
            "middlegame/17-18-gap0-1-noq",
        ),
    ] {
        assert_eq!(board(fen).evaluator_id().name(), name, "{fen}");
    }
}

#[test]
fn material_names_route_to_their_own_evaluators() {
    // Put each side's pieces on its home rank and pawns one rank ahead.
    // Shift one bishop by a file for the same-color family.
    fn ranks(side: &str) -> (String, String) {
        let pieces = side.trim_end_matches('P');
        let pawns = &side[pieces.len()..];
        let rank = |s: &str| format!("{s}{}", 8 - s.len());
        (rank(pieces), rank(pawns))
    }

    // A wrong partition filter silently drops the model's training rows.
    fn material(side: &str) -> u32 {
        side.bytes()
            .map(|piece| match piece {
                b'Q' => 0x1000,
                b'R' => 0x0100,
                b'B' => 0x0010,
                b'N' => 0x0001,
                _ => 0,
            })
            .sum()
    }

    for id in EvaluatorId::all() {
        let label = id.name().rsplit('/').next().unwrap();
        if !label.starts_with('K') {
            continue;
        }
        let (white, black) = label.split_once('v').unwrap();
        assert!(white.len() >= black.len(), "{label}");
        let count = (white.len() + black.len()) as u32;
        let (a, b) = (material(white), material(black));
        assert_eq!(id.piece_range(), (count, count), "{label}");
        assert_eq!(id.material_keys(), &[a.max(b) << 16 | a.min(b)], "{label}");
        let (w, wp) = ranks(white);
        let (b, bp) = ranks(black);
        let b = if id.name().starts_with("endgame/bvb-same/") {
            "K1B5".to_owned()
        } else if id.name().starts_with("endgame/rbvrb-same/") {
            "KR1B4".to_owned()
        } else {
            b
        };
        let top = format!("{b}/{bp}").to_ascii_lowercase();
        // Put an advanced pawn on the other wing to avoid the quiet draw route.
        let position = if id.name().starts_with("endgame/bvb-opposite/") && white == black {
            let n = white.len() - 2;
            let pawns = format!("{}{}", 8 - n, "p".repeat(n));
            board(&format!(
                "{}/8/8/8/8/{pawns}/{wp}/{w}",
                b.to_ascii_lowercase()
            ))
        } else {
            board(&format!("{top}/8/8/8/8/{wp}/{w}"))
        };
        assert_eq!(position.evaluator_id(), id, "{label}");
        let reversed = EvalBoard {
            white: position.black,
            black: position.white,
            ..position
        };
        assert_eq!(reversed.evaluator_id(), id, "{label}");
    }
}

#[test]
fn exact_endgames_preserve_pawn_ownership_under_color_reversal() {
    use EvaluatorId::Queenless;
    for (fen, id) in [
        ("4k2r/p7/8/8/8/8/PP6/4K2R", Queenless(KRPPvKRP)),
        ("4k2r/8/8/8/8/8/PPP5/4K2R", Queenless(KRPPPvKR)),
        ("4k2q/8/8/8/8/8/P7/4K2Q", Route(KQPvKQ)),
        ("4k2q/p7/8/8/8/8/PP6/4K2Q", Route(KQPPvKQP)),
        ("4k2q/p7/8/8/8/8/P7/4K2Q", Route(KQPvKQP)),
        ("r2nk3/pp6/8/8/8/8/P7/R2BK3", Queenless(KRNPPvKRBP)),
        ("r2nk3/p7/8/8/8/8/PP6/R2BK3", Queenless(KRBPPvKRNP)),
        ("r2nk3/p7/8/8/8/8/PP6/R2NK3", Queenless(KRNPPvKRNP)),
    ] {
        let b = board(fen);
        let reversed = EvalBoard {
            white: b.black,
            black: b.white,
            ..b
        };
        assert_eq!(b.evaluator_id(), id, "{fen}");
        assert_eq!(reversed.evaluator_id(), id, "{fen}");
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
            match count {
                1..=4 => format!("endgame/rooks/KR{}vKR", "P".repeat(count)),
                5..=7 => format!("endgame/rooks-{count}p"),
                _ => "endgame/rooks-8pplus".to_owned(),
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
        ("4k3/8/8/8/8/8/PPP5/R3K3", "endgame/rook-conversion"),
        ("4k2r/8/8/8/8/8/PP6/2B1K3", "endgame/rvb/KBPPvKR"),
        (
            "4k2r/8/8/8/8/8/8/3QK3",
            "endgame/equal-gap4plus-no-minor-0-1pq",
        ),
        ("4k3/p7/8/8/8/8/8/3QK3", "endgame/queen-conversion"),
        (
            "4k1n1/8/8/8/8/8/8/3QK3",
            "endgame/equal-gap4plus-minor-0-1pq",
        ),
        ("4k1n1/p7/8/8/8/8/P7/3QK3", "endgame/queen-conversion"),
        (
            "4k3/p7/8/8/8/2n5/P7/3QK3",
            "endgame/equal-gap4plus-minor-2pluspq",
        ),
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id().name(), name, "{fen}");
    }
}

#[test]
fn mirrored_positions_score_equally() {
    let state = test_state();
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
#[ignore = "requires local weights"]
fn king_prefers_safety_early_and_activity_late() {
    let state = registry::init();
    // Test complete positions because shelter, attacks, and distance to
    // passed pawns now contribute alongside the king's square.
    let home = board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1");
    let center = board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NK1N2/PPPP1PPP/R1BQ1R2");
    assert_eq!(home.evaluator_id(), Route(EqualPawns8MinorsLocked));
    assert!(state.eval(&home, true) > state.eval(&center, true));
    let home = board("6kr/7p/8/3P4/8/8/8/R5K1");
    let center = board("6kr/7p/8/3P4/3K4/8/8/R7");
    assert!(state.eval(&home, true) < state.eval(&center, true));
}

#[test]
fn selects_one_minor_per_side_with_pawns() {
    for (fen, name) in [
        ("2b4k/8/8/8/8/8/P7/4KB2", "endgame/bvb-same"),
        ("2b4k/8/8/8/8/8/P7/2B1K3", "endgame/bvb-opposite/KBPvKB"),
        ("2b4k/8/8/8/8/8/P7/1N2K3", "endgame/bvn/KNPvKB"),
        ("1n5k/8/8/8/8/8/P7/2B1K3", "endgame/bvn/KBPvKN"),
        ("1n5k/8/8/8/8/8/P7/1N2K3", "endgame/nvn/KNPvKN"),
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
        let name = board(fen).evaluator_id().name();
        for family in ["endgame/bvn", "endgame/nvn", "endgame/bvb"] {
            assert!(!name.starts_with(family), "{fen}");
        }
    }
}

#[test]
fn color_reversal_preserves_minor_scores() {
    let state = test_state();
    let a = board("6k1/p4n2/8/2P5/4B3/8/P6P/2K5");
    let b = board("2k5/p6p/8/4b3/2p5/8/P4N2/6K1");
    for white in [true, false] {
        assert_eq!(state.eval(&a, white), state.eval(&b, !white));
    }
}

#[cfg(feature = "training")]
#[test]
fn cached_training_improves_the_actual_score() {
    use crate::total_error;
    let mut minor = Activity::new(activity::Profile::Queenless);
    let samples = crate::sample::test_frame("1n5k/8/8/8/8/8/PP6/1N2K3 w", &[150]);
    let initial = total_error(&minor, &samples, 300).unwrap();
    let loss = minor
        .train(&samples, 300, &crate::TrainingConfig::test())
        .unwrap();
    assert_eq!(loss.before, initial);
    assert_eq!(loss.after, total_error(&minor, &samples, 300).unwrap());
    assert!(loss.after < initial);
}

#[test]
fn requires_one_rook_each_and_at_least_one_pawn() {
    for (fen, expected) in [
        (
            "4k2r/8/8/8/8/8/P7/R3K3",
            EvaluatorId::Narrow(NarrowId::KRPvKR),
        ),
        (
            "4k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K3",
            EvaluatorId::Queenless(Rooks8PlusP),
        ),
        ("4k2r/8/8/8/8/8/8/R3K3", EvaluatorId::KRvKR),
        ("4k3/8/8/8/8/8/P7/R3K2R", EvaluatorId::RookConversion),
        ("4k2r/8/8/8/8/8/P7/RN2K3", Route(KRNPvKR)),
    ] {
        assert_eq!(board(fen).evaluator_id(), expected);
    }
}

#[test]
fn color_reversal_preserves_rooks_scores() {
    let white = board("4k2r/6p1/8/1P6/8/8/5P2/1R2K3");
    let black = board("1r2k3/5p2/8/8/1p6/8/6P1/4K2R");
    assert_eq!(
        test_state().eval(&white, true),
        test_state().eval(&black, false)
    );
}

#[test]
fn routes_only_multi_pawn_endings() {
    for (fen, expected) in [
        ("7k/4p3/8/8/8/8/P7/K7", EvaluatorId::Narrow(NarrowId::KPvKP)),
        (
            "7k/4p3/8/8/8/8/PP6/K7",
            EvaluatorId::Narrow(NarrowId::KPPvKP),
        ),
        (
            "7k/4pp2/8/8/8/8/P7/K7",
            EvaluatorId::Narrow(NarrowId::KPPvKP),
        ),
        ("7k/8/8/8/8/8/PP6/K7", EvaluatorId::Narrow(NarrowId::KPPvK)),
        (
            "7k/pppppppp/8/8/8/8/PPPPPPPP/K7",
            EvaluatorId::Narrow(NarrowId::Pawns),
        ),
        ("7k/8/8/8/8/8/P7/K7", EvaluatorId::KPvK),
        ("7k/8/8/8/8/8/PP6/KN6", Route(UnequalWideRookless2P)),
    ] {
        assert_eq!(board(fen).evaluator_id(), expected);
    }
}

#[test]
fn weight_loading_targets_the_same_instances_as_inference() {
    let mut state = EvalState::empty();
    let expected: Vec<_> = EvaluatorId::trainable()
        .map(|id| (id, std::ptr::from_ref(state.evaluator(id)).cast::<()>()))
        .collect();
    let actual: Vec<_> = state
        .instances()
        .map(|(id, expert)| (id, std::ptr::from_ref(expert).cast::<()>()))
        .collect();
    assert_eq!(actual, expected);
}
