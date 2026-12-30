//! One pawn against a minor or a rook. Rook endings can include a
//! supporting piece. Features and targets are relative to the pawn side.
use crate::{
    EvalBoard, Evaluator,
    bitboard::{edge_distance, pawn_attacks, square},
    trees::Ensemble,
};
use shakmaty::{Bitboard, Square, attacks};

const COMMON: usize = 57;
const ROOK: usize = 12;
const N: usize = COMMON + ROOK;
const TAG: &[u8; 4] = b"RPT1";

#[derive(Clone, Default)]
pub(super) struct SinglePawn(Ensemble<N, 16>);

fn count(bits: u64) -> i8 {
    bits.count_ones() as i8
}

fn distance(a: Square, b: Square) -> i8 {
    a.distance(b) as i8
}

fn helper_distance(helper: u64, from: Square) -> i8 {
    Bitboard(helper)
        .first()
        .map_or(0, |piece| distance(from, piece))
}

fn piece_moves(b: &EvalBoard, piece: u64, occupied: Bitboard) -> u64 {
    if piece == 0 {
        0
    } else if piece & b.rooks != 0 {
        attacks::rook_attacks(square(piece), occupied).0
    } else if piece & b.bishops != 0 {
        attacks::bishop_attacks(square(piece), occupied).0
    } else {
        attacks::knight_attacks(square(piece)).0
    }
}

fn relative_rank(s: Square, north: bool) -> i8 {
    s.rank() as i8 ^ if north { 0 } else { 7 }
}

// RPT1 stores split indices into this array. Ranks are relative to the pawn.
fn features(b: &EvalBoard, white: bool) -> ([i8; N], i32) {
    let north = b.pawns & b.white != 0;
    let pushing = north == white;
    let us = if north { b.white } else { b.black };
    let them = us ^ b.white ^ b.black;
    let king = square(b.kings & us);
    let defender = square(b.kings & them);
    let pawn = square(b.pawns);
    let file = pawn.file() as u32;
    let rank = relative_rank(pawn, north);
    let goal = Square::new(file + if north { 56 } else { 0 });
    let step = if north { b.pawns << 8 } else { b.pawns >> 8 };
    let next = square(step);
    let blocker = them & if b.rooks == 0 { !b.kings } else { b.rooks };
    let other = them & !(blocker | b.kings);
    let helper = us & !(b.kings | b.pawns);
    let occupied = Bitboard(us | them);
    let zone = attacks::king_attacks(king).0;
    let guard = attacks::king_attacks(defender).0;
    let captures = pawn_attacks(b.pawns, north);
    let moves = piece_moves(b, blocker, occupied);
    let support = piece_moves(b, helper, occupied);
    let stop = guard | piece_moves(b, other, occupied);
    let own = zone | captures | support;
    let enemy = stop | moves;
    let check = us & b.kings & enemy != 0;
    let countercheck = them & b.kings & own != 0;
    let take = blocker & (captures | (zone | support) & !stop) != 0;
    let lose = helper & (enemy & !(zone | captures) | (stop & !guard)) != 0;
    let hanging = b.pawns & enemy & !own != 0;
    let clear = step & !(occupied.0 | moves | stop & !own) != 0;
    let race = distance(defender, goal) + rank - 7;
    let mut x = [0; N];
    let (common, rook) = x.split_at_mut(COMMON);
    common.copy_from_slice(&[
        // Pawn race and king placement.
        rank,
        file.min(7 - file) as i8,
        pushing as i8,
        check as i8,
        countercheck as i8,
        distance(king, pawn),
        distance(defender, pawn),
        distance(king, defender),
        distance(king, next),
        distance(defender, next),
        distance(king, goal),
        distance(defender, goal),
        race,
        edge_distance(king) as i8,
        edge_distance(defender) as i8,
        helper_distance(helper, king),
        helper_distance(helper, defender),
        distance(king, square(blocker)),
        distance(defender, square(blocker)),
        helper_distance(helper, pawn),
        distance(pawn, square(blocker)),
        // Coordination and loose pieces.
        count(enemy & b.pawns),
        count(zone & b.pawns),
        count(support & b.pawns),
        count(guard & b.pawns),
        count(moves & us),
        count(support & blocker),
        count(helper & enemy),
        count(helper & (zone | captures)),
        count(blocker & own),
        count(blocker & stop),
        count(own & !enemy & them),
        count(enemy & !own & us),
        count(zone & !enemy & !us),
        count(guard & !own & !them),
        count(zone & moves),
        count(guard & support),
        // Blockade, safe pushes and tactics that change the material class.
        count(step & occupied.0),
        count(step & enemy),
        count(step & own),
        count(step & zone),
        count(step & guard),
        count(step & moves),
        take as i8,
        lose as i8,
        hanging as i8,
        clear as i8,
        (take && pushing && !check) as i8,
        (lose && !pushing && !countercheck) as i8,
        (hanging && !pushing) as i8,
        (clear && rank == 6 && pushing && !check) as i8,
        (clear && rank == 6) as i8,
        // Can the defender cover the promotion square?
        (goal.is_light() == square(blocker).is_light()) as i8,
        Bitboard(moves).contains(goal) as i8,
        distance(goal, square(blocker)),
        distance(next, square(blocker)),
        relative_rank(square(blocker), north) - rank,
    ]);
    if b.rooks != 0 {
        rook.copy_from_slice(&rook_features(b, us, moves, own, north));
    }
    (x, if pushing { 1 } else { -1 })
}

// Safe rook checks, attacks on the pawn and cuts along its file.
fn rook_features(b: &EvalBoard, us: u64, moves: u64, own: u64, north: bool) -> [i8; ROOK] {
    let occupied = Bitboard(b.white | b.black);
    let them = occupied.0 ^ us;
    let king = square(us & b.kings);
    let defender = square(them & b.kings);
    let pawn = square(b.pawns);
    let rank = relative_rank(pawn, north);
    let goal = Square::new(pawn.file() as u32 + if north { 56 } else { 0 });
    let rook = square(them & b.rooks);
    let behind = rook.file() == pawn.file() && relative_rank(rook, north) < rank;
    let safe = moves & !own & !them;
    let checks = attacks::rook_attacks(king, occupied).0 & safe;
    let attack = attacks::rook_attacks(pawn, occupied).0;
    let zone = attacks::king_attacks(king).0;
    let guard = attacks::king_attacks(defender).0;
    let captures = pawn_attacks(b.pawns, north);
    [
        count(checks & attack),
        count(checks),
        count(attack & safe),
        behind as i8,
        relative_rank(king, north) - rank,
        relative_rank(defender, north) - rank,
        count(moves & attacks::rook_attacks(goal, occupied).0 & !own),
        count(zone & captures),
        count(guard & zone),
        count(moves & captures),
        count(guard & captures),
        count(moves & !occupied.0),
    ]
}

impl SinglePawn {
    pub(super) fn decode(bytes: &[u8]) -> anyhow::Result<Self> {
        Ensemble::decode(TAG, bytes).map(Self)
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.0.encode(TAG)
    }
}

impl Evaluator for SinglePawn {
    fn eval(&self, board: &EvalBoard, white: bool) -> i32 {
        let (x, sign) = features(board, white);
        self.0.score(&x) * sign
    }

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        config: &crate::TrainingConfig,
    ) -> anyhow::Result<crate::TrainingLoss> {
        crate::trees::train(self, samples, limit, config, features, |m| &m.0, Self)
    }

    #[cfg(any(test, feature = "runtime-weights"))]
    crate::persistence::weight_io!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::board;

    #[test]
    fn routes_by_the_piece_opposing_the_pawn() {
        use crate::{EvaluatorId, SinglePawnId::*};
        for (fen, id) in [
            ("7k/8/8/8/3P4/8/8/1K3b2", KBvKP),
            ("7k/8/8/8/3P4/8/8/1K3n2", KNvKP),
            ("7k/8/8/8/3P4/8/8/1K3r2", KRvKP),
            ("7k/8/8/8/3P4/8/2B5/1K3r2", KBPvKR),
            ("7k/8/8/8/3P4/8/2N5/1K3r2", KNPvKR),
            ("7k/8/8/8/3P4/8/2R5/1K2br2", KRBvKRP),
            ("7k/8/8/8/3P4/8/2R5/1K2nr2", KRNvKRP),
        ] {
            assert_eq!(
                board(fen).evaluator_id(),
                EvaluatorId::SinglePawn(id),
                "{fen}"
            );
        }
    }

    #[test]
    fn mirrored_pawn_races_agree_and_turn_changes_the_sign() {
        let a = board("7k/8/8/8/3P4/8/2B5/1K3r2");
        let b = board("1k3R2/2b5/8/3p4/8/8/8/7K");
        for turn in [true, false] {
            assert_eq!(features(&a, turn), features(&b, !turn));
            assert_eq!(features(&a, turn).1, -features(&a, !turn).1);
        }
    }
}
