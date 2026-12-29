//! Single-score HCEs for material-specific endings with at most eight pieces.
use crate::{
    EvalBoard, Evaluator,
    hce::{Hce, Side, evaluate_side},
};
use serde::{Deserialize, Serialize};
use shakmaty::{Bitboard, Color};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weights {
    pub tempo: i32,
    pub bishop_pair: i32,
    pub material: [i32; 5],
    pub center: [i32; 6],
    pub pawn_rank: [i32; 8],
    pub pawn_center_file: i32,
    pub rook_seventh: i32,
    pub king_rank: i32,
    pub king_center_file: i32,
    // Mobility rows are [reference square count, weight].
    pub mobility: [[i32; 2]; 6],
    pub pawn_threat: i32,
    pub passed_pawn: [i32; 8],
    pub capture: [i32; 5],
    pub opposite_bishops_percent: i32,
}

#[derive(Clone, Copy)]
pub(super) struct Endgame {
    pub weights: Weights,
    pub squares: [[i32; 64]; 6],
}

impl Endgame {
    fn side(&self, b: &EvalBoard, color: Color) -> Side<i32> {
        let mut side = evaluate_side(b, color, |value: &mut i32, i, sq, mobility| {
            let [base, weight] = self.weights.mobility[i];
            *value += self.squares[i][sq] + (mobility - base) * weight;
        });
        side.value += self.weights.pawn_threat * side.threats;
        for sq in Bitboard(side.passed) {
            side.value += self.weights.passed_pawn[sq.rank() as usize];
        }
        side
    }

    pub(super) fn parse(input: &str) -> anyhow::Result<Self> {
        let weights: Weights = toml::from_str(input)?;
        anyhow::ensure!(weights.valid(), "invalid HCE opposite-bishop scaling");
        Ok(Self::new(weights))
    }

    fn new(weights: Weights) -> Self {
        Self {
            squares: weights.tables(),
            weights,
        }
    }
}

impl Weights {
    pub(super) fn valid(&self) -> bool {
        (0..=100).contains(&self.opposite_bishops_percent)
    }

    // Fold material and positional weights into a single lookup at initialization.
    fn tables(&self) -> [[i32; 64]; 6] {
        std::array::from_fn(|piece| {
            std::array::from_fn(|sq| {
                let rank = sq / 8;
                let file = sq % 8;
                let x = file.min(7 - file) as i32;
                let center = crate::bitboard::CENTRALITY[sq];

                use shakmaty::Role;
                let extra = match Role::ALL[piece] {
                    Role::Pawn => self.pawn_rank[rank] + x * self.pawn_center_file,
                    Role::Rook if rank == 6 => self.rook_seventh,
                    Role::King => rank as i32 * self.king_rank + x * self.king_center_file,
                    _ => 0,
                };
                self.material.get(piece).copied().unwrap_or(0) + center * self.center[piece] + extra
            })
        })
    }
}

impl Evaluator for Endgame {
    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[crate::Sample], limit: i32) -> anyhow::Result<()> {
        *self = crate::train::fit::<7, _, _>(
            self.weights,
            samples,
            limit,
            |w| w.valid().then(|| Self::new(w)),
            |_, _| None,
            self.weights.opposite_bishops_percent,
        )?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        *self = Self::parse(&std::fs::read_to_string(path)?)?;
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
        crate::train::save(path, &self.weights)
    }

    fn eval(&self, b: &EvalBoard, white_to_move: bool) -> i32 {
        let white = self.side(b, Color::White);
        let black = self.side(b, Color::Black);
        let (us, them, own, enemy) = if white_to_move {
            (white, black, b.white, b.black)
        } else {
            (black, white, b.black, b.white)
        };
        let score = us.value - them.value;
        let score = if Hce::opposite_bishops(b) {
            score * self.weights.opposite_bishops_percent / 100
        } else {
            score
        };
        let has_pair = |side: u64| i32::from((b.bishops & side).count_ones() >= 2);
        score
            + self.weights.bishop_pair * (has_pair(own) - has_pair(enemy))
            + self.weights.tempo
            + crate::see::See(self.weights.capture).capture_bonus(
                b,
                white_to_move,
                enemy & us.attacks,
                them.attacks,
            )
    }
}

#[cfg(feature = "training")]
impl crate::train::Tunable for Weights {
    fn coordinates(&mut self) -> impl Iterator<Item = &mut i32> {
        use std::slice::from_mut;
        [
            from_mut(&mut self.tempo),
            from_mut(&mut self.bishop_pair),
            &mut self.material,
            &mut self.center,
            &mut self.pawn_rank,
            from_mut(&mut self.pawn_center_file),
            from_mut(&mut self.rook_seventh),
            from_mut(&mut self.king_rank),
            from_mut(&mut self.king_center_file),
            self.mobility.as_flattened_mut(),
            from_mut(&mut self.pawn_threat),
            &mut self.passed_pawn,
            &mut self.capture,
            from_mut(&mut self.opposite_bishops_percent),
        ]
        .into_iter()
        .flatten()
    }
}
