use crate::{EvalState, hce::Hce};

// Piece arrays follow Role::ALL. Score pairs are [middlegame, endgame].
pub(super) fn init() -> EvalState {
    let weights = SquareWeights {
        material: [
            [208, 240],
            [781, 740],
            [825, 800],
            [1276, 1310],
            [2538, 2538],
            [0, 0],
        ],
        center: [[0, 0], [35, 28], [16, 12], [0, 6], [0, 18], [0, 42]],
        pawn_rank: [
            [0, 0],
            [0, 0],
            [5, 5],
            [15, 15],
            [28, 45],
            [65, 115],
            [130, 230],
            [0, 0],
        ],
        pawn_center_file: [9, 0],
        rook_seventh: [55, 0],
        king_rank: [-24, 0],
        king_center_file: [-21, 0],
    };
    let defaults = Hce {
        tempo: 0,
        squares: weights.tables(),
        // Reference mobility and bonus per extra square in each phase.
        mobility: [
            [0, 0, 0],
            [4, 14, 12],
            [6, 12, 10],
            [7, 7, 9],
            [12, 4, 6],
            [0, 0, 0],
        ],
        pawn_threat: [160, 190],
        passed_pawn: [
            [0, 0],
            [5, 10],
            [10, 20],
            [20, 40],
            [50, 100],
            [110, 220],
            [200, 400],
            [0, 0],
        ],
        capture: [180, 720, 720, 1160, 2200],
        phase: [0, 1, 1, 2, 4, 0],
        max_phase: 24,
        opposite_bishops_percent: 50,
        bishop_pair: 1,
    };

    EvalState {
        pieces_25_32: Hce {
            tempo: 40,
            bishop_pair: 113,
            ..defaults
        },
        pieces_17_24: Hce {
            tempo: 25,
            bishop_pair: 144,
            ..defaults
        },
        pieces_9_16: Hce {
            tempo: 15,
            bishop_pair: 153,
            ..defaults
        },
        pieces_1_8: defaults,
    }
}

// Fold material and positional weights into a single lookup at initialization.
#[derive(Clone, Copy)]
struct SquareWeights {
    material: [[i32; 2]; 6],
    center: [[i32; 2]; 6],
    pawn_rank: [[i32; 2]; 8],
    pawn_center_file: [i32; 2],
    rook_seventh: [i32; 2],
    king_rank: [i32; 2],
    king_center_file: [i32; 2],
}

impl SquareWeights {
    fn tables(self) -> [[[i32; 2]; 64]; 6] {
        std::array::from_fn(|piece| {
            std::array::from_fn(|sq| {
                let rank = sq / 8;
                let file = sq % 8;
                let x = file.min(7 - file) as i32;
                let center = x + rank.min(7 - rank) as i32 - 3;
                std::array::from_fn(|phase| {
                    use shakmaty::Role;
                    let extra = match Role::ALL[piece] {
                        Role::Pawn => {
                            self.pawn_rank[rank][phase] + x * self.pawn_center_file[phase]
                        }
                        Role::Rook if rank == 6 => self.rook_seventh[phase],
                        Role::King => {
                            rank as i32 * self.king_rank[phase] + x * self.king_center_file[phase]
                        }
                        _ => 0,
                    };
                    self.material[piece][phase] + center * self.center[piece][phase] + extra
                })
            })
        })
    }
}
