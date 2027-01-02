use super::*;
use crate::bitboard::board;
use ActivityId::*;
use EvaluatorId::Activity;

#[test]
fn opening_and_middlegame_routes_follow_material_and_phase() {
    for (fen, id) in [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", OpeningEqual),
        (
            "rnbqkbnr/ppppppp1/8/8/8/8/PPPPPPPP/RNBQKBNR",
            OpeningPawnGap,
        ),
        ("rnbqkbnr/pppppp2/8/8/8/8/PPPPPPPP/RNBQKBNR", OpeningPawnGap),
        ("r1bqkbnr/pppppppp/8/8/8/8/PPPPP3/RNBQKBNR", OpeningPieceGap), // A knight for three pawns.
        ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR", OpeningEqual),
        (
            "rnb1kbnr/ppppppp1/8/8/8/8/PPPPPPPP/RNB1KBNR",
            OpeningPawnGap,
        ),
        ("rnbqkbnr/ppppp3/8/8/8/8/PPPPP3/RNBQKBNR", OpeningEqual), // 26 pieces
        ("rnbqkbnr/pppp4/8/8/8/8/PPPPP3/RNBQKBNR", MiddleQueensClose), // 25 pieces
        ("rnbqkbnr/ppp5/8/8/8/8/P7/RNBQKBNR", MiddleQueensWide),
        ("rnbqkbnr/8/8/8/8/8/P7/RNBQKBNR", MiddleQueensClose), // 17 pieces
        (
            "2kr3r/ppppppp1/8/8/8/8/PPPPPPP1/R4RK1",
            MiddleQueenlessClose,
        ),
        ("2kr3r/pppppppp/8/8/8/8/PPPPPP2/R4RK1", MiddleQueenlessWide),
    ] {
        let b = board(fen);
        assert_eq!(b.evaluator_id(), Activity(id), "{fen}");
        let reversed = EvalBoard {
            white: b.black,
            black: b.white,
            ..b
        };
        assert_eq!(reversed.evaluator_id(), Activity(id), "{fen}");
    }
}

#[test]
fn general_endings_are_split_by_queen_presence() {
    for (fen, id) in [
        ("rnbqkbnr/8/8/8/8/8/8/RNBQKBNR", Activity(EndQueens)), // 16
        ("1n2k2r/pp6/8/8/8/8/P7/1N2K1N1", Activity(EndQueenless)), // 9
        ("1n2k2r/p7/8/8/8/8/P7/1N2K1N1", Activity(SmallQueenless)), // 8
        ("3qk3/8/8/8/8/8/PP6/1N1QK3", Activity(SmallQueens)),
        ("4k3/p7/8/8/8/8/8/3QK3", EvaluatorId::QueenConversion),
    ] {
        assert_eq!(board(fen).evaluator_id(), id, "{fen}");
    }
}

#[test]
fn material_names_route_to_their_own_evaluators() {
    // Put each side's pieces on its home rank and pawns one rank ahead.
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
        let top = format!("{b}/{bp}").to_ascii_lowercase();
        let position = board(&format!("{top}/8/8/8/8/{wp}/{w}"));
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
fn related_endings_share_weights_across_pawn_counts_and_colors() {
    for (fen, id) in [
        ("4k2r/pp6/8/8/8/8/PPP5/4K2R", Activity(Rooks)),
        ("4k2r/ppp5/8/8/8/8/PPP5/4K2R", Activity(Rooks)),
        ("4k2q/8/8/8/8/8/P7/4K2Q", Activity(QueensFew)),
        ("4k2q/p7/8/8/8/8/PP6/4K2Q", Activity(QueensFew)),
        ("4k2q/pp6/8/8/8/8/PPP5/4K2Q", Activity(Queens)),
        ("r2nk3/pp6/8/8/8/8/P7/R2BK3", Activity(RookAndMinor)),
        ("r2nk3/p7/8/8/8/8/PP6/R2BK3", Activity(RookAndMinor)),
        ("r2nk3/p7/8/8/8/8/PP6/R2NK3", Activity(RookAndMinor)),
        ("r3k2r/p7/8/8/8/8/PP6/R3K2R", Activity(TwoRooks)),
        ("2b1kb2/p7/8/8/8/8/PP6/1N2K1N1", Activity(TwoMinors)),
        ("r1b1kb2/p7/8/8/8/8/PP6/RN2K1N1", Activity(RookAndTwoMinors)),
        ("r1b1k2r/p7/8/8/8/8/PP6/RN2K2R", Activity(TwoRooksAndMinor)),
        ("2bqk3/p7/8/8/8/8/PP6/1N1QK3", Activity(QueenAndPiece)),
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
fn rook_endings_route_across_the_full_pawn_range() {
    for count in 1..=16 {
        let mut b = board("4k2r/8/8/8/8/8/8/R3K3");
        b.pawns = ((1 << count) - 1) << 8;
        b.white |= b.pawns & 0xff00;
        b.black |= b.pawns & 0xff0000;
        let id = b.evaluator_id();
        let expected = match count {
            1 => Activity(KRPvKR),
            2 => Activity(KRPPvKR),
            3 => Activity(KRPPPvKR),
            4 => Activity(KRPPPPvKR),
            _ => Activity(Rooks),
        };
        assert_eq!(id, expected);
        let (lo, hi) = id.piece_range();
        assert!((lo..=hi).contains(&(count as u32 + 4)));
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
fn selects_one_minor_per_side_with_pawns() {
    for (fen, name) in [
        ("2b4k/8/8/8/8/8/P7/4KB2", "endgame/bvb-same/1-4p"),
        ("2b4k/8/8/8/8/8/P7/2B1K3", "endgame/bvb-opposite/KBPvKB"),
        ("2b4k/8/8/8/8/8/P7/1N2K3", "endgame/bvn/1-4p"),
        ("1n5k/8/8/8/8/8/P7/2B1K3", "endgame/bvn/1-4p"),
        ("1n5k/8/8/8/8/8/P7/1N2K3", "endgame/nvn/1-4p"),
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

#[test]
fn requires_one_rook_each_and_at_least_one_pawn() {
    for (fen, expected) in [
        ("4k2r/8/8/8/8/8/P7/R3K3", Activity(KRPvKR)),
        ("4k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K3", Activity(Rooks)),
        ("4k2r/8/8/8/8/8/8/R3K3", EvaluatorId::KRvKR),
        ("4k3/8/8/8/8/8/P7/R3K2R", EvaluatorId::RookConversion),
        ("4k2r/8/8/8/8/8/P7/RN2K3", Activity(RookKnightVsRookFew)),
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
        ("7k/4p3/8/8/8/8/P7/K7", Activity(Pawns)),
        ("7k/4p3/8/8/8/8/PP6/K7", Activity(Pawns)),
        ("7k/4pp2/8/8/8/8/P7/K7", Activity(Pawns)),
        ("7k/8/8/8/8/8/PP6/K7", Activity(Pawns)),
        ("7k/pppppppp/8/8/8/8/PPPPPPPP/K7", Activity(Pawns)),
        ("7k/8/8/8/8/8/P7/K7", EvaluatorId::KPvK),
        ("7k/8/8/8/8/8/PP6/KN6", Activity(KnightVsKing)),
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
