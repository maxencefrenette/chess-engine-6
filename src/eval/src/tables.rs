//! Piece-square corrections shared across the tactical experts of one material bucket.
use shakmaty::Square;

pub(super) type PieceSquares = [[i32; 32]; 4];

#[derive(Clone, Default)]
#[repr(C)]
#[derive(Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Tables {
    pub squares: [PieceSquares; 6],
}

// Mirror files to put our king on the left. The top bit selects a separate
// board when the two kings are on opposite wings. Black also reverses ranks.
#[inline(always)]
pub(super) fn orientation(king: Square, enemy: Square, white: bool) -> usize {
    let opposite = ((king as usize ^ enemy as usize) & 4) << 4;
    let mirror = if (king as usize) & 4 != 0 { 7 } else { 0 };
    opposite | mirror | if white { 0 } else { 56 }
}

#[inline(always)]
pub(super) fn position(pst: &PieceSquares, sq: Square, flip: usize) -> i32 {
    let index = sq as usize ^ flip;
    pst[(index >> 5) & 3][index & 31]
}

#[cfg(feature = "training")]
impl Tables {
    pub fn fit(samples: &[crate::Sample], base: &[i32], limit: i32) -> Box<Self> {
        const N: usize = 6 * 128;
        let mut columns: Vec<Vec<(usize, f32)>> = vec![Vec::new(); N];
        for (row, s) in samples.iter().enumerate() {
            let b = &s.board;
            let white = Square::new((b.kings & b.white).trailing_zeros());
            let black = Square::new((b.kings & b.black).trailing_zeros());
            for (side, flip) in [
                (true, orientation(white, black, true)),
                (false, orientation(black, white, false)),
            ] {
                let pieces = if side { b.white } else { b.black };
                let sign = if side == s.white_to_move { 1. } else { -1. };
                for (role, board) in [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings]
                    .into_iter()
                    .enumerate()
                {
                    for sq in shakmaty::Bitboard(board & pieces) {
                        let col = &mut columns[role * 128 + (sq as usize ^ flip)];
                        // Mirrored pieces of the same type cancel on this row.
                        if col.last().is_some_and(|&(r, _)| r == row) {
                            col.pop();
                        } else {
                            col.push((row, sign));
                        }
                    }
                }
            }
        }
        // Reweighted coordinate descent on the calibrated expert's residual.
        // Each square affects only the positions in its sparse column.
        let mut weights = vec![0f32; N];
        let mut errors = vec![(0f32, 0f32); samples.len()];
        let mut scores: Vec<_> = base.iter().map(|&v| v as f32).collect();
        for floor in [140., 100., 70., 50., 40., 32., 24., 18.] {
            for ((s, &v), e) in samples.iter().zip(&scores).zip(&mut errors) {
                let scale = s.units_per_pawn as f32 / 100.;
                let target = s.search_cp.clamp(-limit, limit);
                let diff = target as f32 * scale - v;
                let w = if target.abs() == limit
                    && v * target.signum() as f32 >= limit as f32 * scale
                {
                    0.
                } else {
                    300. / (scale * diff.abs().max(floor))
                };
                *e = (w, diff);
            }
            for (col, weight) in columns.iter().zip(&mut weights) {
                let ridge = 220.;
                let (mut num, mut den) = (-ridge * *weight, ridge);
                for &(r, v) in col {
                    let (w, d) = errors[r];
                    num += v * w * d;
                    den += v * w * v;
                }
                let delta = num / den;
                *weight += delta;
                for &(r, v) in col {
                    scores[r] += v * delta;
                    errors[r].1 -= v * delta;
                }
            }
        }

        let mut result = Box::<Self>::default();
        for (x, v) in result.squares.iter_mut().flatten().flatten().zip(weights) {
            *x = v.round() as i32;
        }
        result
    }
}
