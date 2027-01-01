use shakmaty::Square;

pub(super) fn square(piece: u64) -> Square {
    Square::new(piece.trailing_zeros())
}

pub(super) fn edge_distance(king: Square) -> u32 {
    let file = king.file().to_u32();
    let rank = king.rank().to_u32();
    file.min(7 - file).min(rank.min(7 - rank))
}

/// Stockfish bitboards, with bit 0 at a1. Field order matches the C++ adapter.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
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

// Reuse the same two 64-byte rows for every pawn on the board.
#[inline]
pub(super) fn distance(a: Square, b: Square) -> usize {
    static DISTANCE: [[u8; 64]; 64] = {
        let mut table = [[0; 64]; 64];
        let mut i = 0;
        while i < 64 {
            let mut j = 0;
            while j < 64 {
                table[i][j] = Square::ALL[i].distance(Square::ALL[j]) as u8;
                j += 1;
            }
            i += 1;
        }
        table
    };
    usize::from(DISTANCE[a as usize][b as usize])
}

// View either side facing north. Applying the same transform restores board coordinates.
pub(super) fn orient(white: bool) -> impl Fn(u64) -> u64 {
    move |bits| if white { bits } else { bits.swap_bytes() }
}

pub(super) fn pawn_attacks(pawns: u64, white: bool) -> u64 {
    let relative = orient(white);
    let pawns = relative(pawns);
    relative(((pawns & !0x0101_0101_0101_0101) << 7) | ((pawns & !0x8080_8080_8080_8080) << 9))
}

#[inline]
pub(super) fn south_fill(mut squares: u64) -> u64 {
    squares |= squares >> 8;
    squares |= squares >> 16;
    squares | squares >> 32
}

pub(super) fn passed_pawns(pawns: u64, enemy: u64) -> u64 {
    // Both masks face north. Fill behind enemy pawns and on adjacent files.
    let west = (enemy & !0x0101_0101_0101_0101) >> 1;
    let east = (enemy & !0x8080_8080_8080_8080) << 1;
    pawns & !south_fill((enemy | west | east) >> 8)
}

#[cfg(any(test, feature = "scoring"))]
impl From<&shakmaty::Board> for EvalBoard {
    fn from(b: &shakmaty::Board) -> Self {
        Self {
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
}

#[cfg(test)]
pub(super) fn position(fen: &str) -> (EvalBoard, bool) {
    let setup = fen.parse::<shakmaty::fen::Fen>().unwrap().into_setup();
    (EvalBoard::from(&setup.board), setup.turn.is_white())
}

#[cfg(test)]
pub(super) fn board(fen: &str) -> EvalBoard {
    position(fen).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pawn_attacks_stay_on_board_in_both_directions() {
        let edges = (1 << 8) | (1 << 15); // a2 and h2
        assert_eq!(pawn_attacks(edges, true), (1 << 17) | (1 << 22));
        assert_eq!(pawn_attacks(edges, false), (1 << 1) | (1 << 6));
    }

    #[test]
    fn only_enemy_pawns_ahead_on_nearby_files_stop_passers() {
        let a4 = 1 << 24;
        assert_eq!(passed_pawns(a4, 1 << 33), 0); // b5
        assert_eq!(passed_pawns(a4, 1 << 56), 0); // a8
        assert_eq!(passed_pawns(a4, (1 << 17) | (1 << 39)), a4); // b3 and h5
    }
}
