use crate::{EvalState, hce::Hce};
use serde::{Deserialize, Serialize};

// Rows are pawn through queen. Columns are middlegame and endgame.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weights {
    pub tempo: i32,
    pub bishop_pair: i32,
    pub material: [[i32; 2]; 5],
}

pub(super) fn init() -> EvalState {
    // Embed the weights so the engine also works in Fastchess's match directory.
    let inputs = [
        include_str!("../../../config/hce/01-08.toml"),
        include_str!("../../../config/hce/09-16.toml"),
        include_str!("../../../config/hce/17-24.toml"),
        include_str!("../../../config/hce/25-32.toml"),
    ];
    EvalState {
        buckets: inputs.map(|s| Hce::new(toml::from_str(s).expect("invalid HCE weights"))),
    }
}

impl Hce {
    pub(super) fn new(weights: Weights) -> Self {
        let positional = SquareWeights {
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
        Hce {
            weights,
            squares: positional.tables(weights.material),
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
        }
    }
}

// Fold material and positional weights into a single lookup at initialization.
#[derive(Clone, Copy)]
struct SquareWeights {
    center: [[i32; 2]; 6],
    pawn_rank: [[i32; 2]; 8],
    pawn_center_file: [i32; 2],
    rook_seventh: [i32; 2],
    king_rank: [i32; 2],
    king_center_file: [i32; 2],
}

impl SquareWeights {
    fn tables(self, material: [[i32; 2]; 5]) -> [[[i32; 2]; 64]; 6] {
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
                    material.get(piece).map_or(0, |v| v[phase])
                        + center * self.center[piece][phase]
                        + extra
                })
            })
        })
    }
}
