//! Static evaluation in Stockfish internal units, from the side to move.

mod bishop_pair;

use shakmaty::{Bitboard, Color, Role, attacks};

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

/// Material plus square bonuses by piece, white-relative square, and phase
/// (middlegame, endgame). Shared read-only by Stockfish's network replicas.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EvalState {
    pub squares: [[[i32; 2]; 64]; 6],
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> EvalState {
    let mut squares = [[[0; 2]; 64]; 6];
    // Piece order follows Role::ALL: pawn, knight, bishop, rook, queen, king.
    for sq in 0..64 {
        let rank = sq / 8;
        let file = sq % 8;
        let x = file.min(7 - file) as i32;
        let y = rank.min(7 - rank) as i32;
        let center = x + y - 3;
        let values = [
            [
                208 + [0, 0, 5, 15, 28, 65, 130, 0][rank] + 9 * x,
                240 + [0, 0, 5, 15, 45, 115, 230, 0][rank],
            ],
            [781 + 35 * center, 740 + 28 * center],
            [825 + 16 * center, 800 + 12 * center],
            [1276 + if rank == 6 { 55 } else { 0 }, 1310 + 6 * center],
            [2538, 2538 + 18 * center],
            [-24 * rank as i32 - 21 * x, 42 * center],
        ];
        for (table, value) in squares.iter_mut().zip(values) {
            table[sq] = value;
        }
    }
    EvalState { squares }
}

fn passed_pawns(pawns: u64, enemy: u64) -> u64 {
    // Both masks face north. Fill behind enemy pawns and on adjacent files.
    let west = (enemy & !0x0101_0101_0101_0101) >> 1;
    let east = (enemy & !0x8080_8080_8080_8080) << 1;
    let mut blocked = (enemy | west | east) >> 8;
    blocked |= blocked >> 8;
    blocked |= blocked >> 16;
    blocked |= blocked >> 32;
    pawns & !blocked
}

#[derive(Default)]
struct Side {
    mg: i32,
    eg: i32,
    attacks: u64,
}

fn evaluate_side(state: &EvalState, b: &EvalBoard, color: Color) -> Side {
    let mut score = Side::default();
    let own = if color.is_white() { b.white } else { b.black };
    let occupied = Bitboard(b.white | b.black);
    let pieces = [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings];
    for ((role, mask), table) in Role::ALL.into_iter().zip(pieces).zip(&state.squares) {
        // Reference mobility and bonus per extra reachable square in each phase.
        let (base, mg, eg) = match role {
            Role::Knight => (4, 14, 12),
            Role::Bishop => (6, 12, 10),
            Role::Rook => (7, 7, 9),
            Role::Queen => (12, 4, 6),
            _ => (0, 0, 0),
        };
        let mut role_attacks = 0;
        for sq in Bitboard(mask & own) {
            let moves = attacks::attacks(sq, role.of(color), occupied).0;
            role_attacks |= moves;
            let mobility = (moves & !own).count_ones() as i32 - base;
            let relative = if color.is_white() {
                sq
            } else {
                sq.flip_vertical()
            };
            let [middle, end] = table[relative as usize];
            score.mg += middle + mobility * mg;
            score.eg += end + mobility * eg;
        }
        score.attacks |= role_attacks;
        if role == Role::Pawn {
            let targets = (b.knights | b.bishops | b.rooks | b.queens) & !own;
            let threats = (targets & role_attacks).count_ones() as i32;
            score.mg += 160 * threats;
            score.eg += 190 * threats;
        }
    }
    let relative = |bits: u64| {
        if color.is_white() {
            bits
        } else {
            bits.swap_bytes()
        }
    };
    let passed = passed_pawns(relative(b.pawns & own), relative(b.pawns & !own));
    for sq in Bitboard(passed) {
        let bonus = [0, 5, 10, 20, 50, 110, 200, 0][sq.rank() as usize];
        score.mg += bonus;
        score.eg += 2 * bonus;
    }
    score
}

// Credit only the most valuable undefended target. Attacks ignore pins.
fn capture_bonus(b: &EvalBoard, loose: u64) -> i32 {
    if loose & b.queens != 0 {
        2200
    } else if loose & b.rooks != 0 {
        1160
    } else if loose & (b.knights | b.bishops) != 0 {
        720
    } else if loose & b.pawns != 0 {
        180
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, b: &EvalBoard, white_to_move: bool) -> i32 {
    let white = evaluate_side(state, b, Color::White);
    let black = evaluate_side(state, b, Color::Black);
    let (us, them, own, enemy) = if white_to_move {
        (white, black, b.white, b.black)
    } else {
        (black, white, b.black, b.white)
    };
    // Starting material has 24 phase points. Promotions can push it above 24.
    let phase = (b.knights.count_ones()
        + b.bishops.count_ones()
        + 2 * b.rooks.count_ones()
        + 4 * b.queens.count_ones())
    .min(24) as i32;
    let score = ((us.mg - them.mg) * phase + (us.eg - them.eg) * (24 - phase)) / 24;
    // Opposite-colored bishops with no other pieces except pawns and kings.
    let score = if b.knights | b.rooks | b.queens == 0
        && (b.bishops & b.white).count_ones() == 1
        && (b.bishops & b.black).count_ones() == 1
        && (b.bishops & 0x55aa_55aa_55aa_55aa).count_ones() == 1
    {
        score / 2
    } else {
        score
    };
    const TEMPO: i32 = 25;
    score
        + bishop_pair::evaluate(b, own, enemy)
        + TEMPO
        + capture_bonus(b, enemy & us.attacks & !them.attacks)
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
    fn bishop_pair_depends_on_material_and_perspective() {
        let b = board("rnbqk1nr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKB1R w - - 0 1");
        let pair = |b: &EvalBoard| bishop_pair::evaluate(b, b.white, b.black);
        assert_eq!(pair(&b), 120);
        assert_eq!(bishop_pair::evaluate(&b, b.black, b.white), -120);

        // Removing a pawn from each side leaves the old phase unchanged.
        let b = board("rnbqk1nr/1ppppppp/8/8/8/8/1PPPPPPP/RNBQKB1R w - - 0 1");
        assert_eq!(pair(&b), 150);

        let both = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1");
        assert_eq!(pair(&both), 0);
    }

    #[test]
    fn extra_queens_do_not_overflow_the_material_table() {
        let b = board("4k3/8/8/8/8/8/QQ6/R1B1KB2 w - - 0 1");
        assert_eq!(bishop_pair::evaluate(&b, b.white, b.black), 20);
    }

    #[test]
    fn mirrored_positions_score_equally() {
        let state = chess_init();
        let a = board("4k3/3p4/8/1P6/3N4/8/8/4K3 w - - 0 1");
        let b = board("4k3/8/8/3n4/1p6/8/3P4/4K3 b - - 0 1");
        assert_eq!(
            chess_evaluate(&state, &a, true),
            chess_evaluate(&state, &b, false)
        );
        assert!(chess_evaluate(&state, &a, true) > 0);
        assert!(chess_evaluate(&state, &a, false) < 0);
    }

    #[test]
    fn king_prefers_safety_early_and_activity_late() {
        let state = chess_init();
        let home = state.squares[5][6];
        let center = state.squares[5][27];
        assert!(home[0] > center[0]);
        assert!(home[1] < center[1]);
    }

    #[test]
    fn only_enemy_pawns_ahead_on_nearby_files_stop_passers() {
        let a4 = 1 << 24;
        assert_eq!(passed_pawns(a4, 1 << 33), 0); // b5
        assert_eq!(passed_pawns(a4, 1 << 56), 0); // a8
        assert_eq!(passed_pawns(a4, (1 << 17) | (1 << 39)), a4); // b3 and h5
    }

    #[test]
    fn promoted_queens_use_supplied_tables() {
        let mut state = chess_init();
        let b = board("4k3/8/8/8/8/8/QQ6/4K3 w - - 0 1");
        let before = chess_evaluate(&state, &b, true);
        for values in &mut state.squares[4] {
            values[0] += 100;
            values[1] += 100;
        }
        assert_eq!(chess_evaluate(&state, &b, true), before + 200);
    }
}
