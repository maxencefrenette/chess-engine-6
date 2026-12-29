use crate::{EvalState, hce::Hce};
use serde::{Deserialize, Serialize};

// Piece rows follow Role::ALL, omitting the king for material and captures.
// Rank rows run from the home rank to promotion. Pairs are [middlegame, endgame].
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Weights {
    // Per undeveloped minor, shelter pawn and attacked square next to the king.
    pub development: Option<[i32; 3]>,
    pub tempo: i32,
    pub bishop_pair: i32,
    pub material: [[i32; 2]; 5],
    pub center: [[i32; 2]; 6],
    pub pawn_rank: [[i32; 2]; 8],
    pub pawn_center_file: [i32; 2],
    pub rook_seventh: [i32; 2],
    pub king_rank: [i32; 2],
    pub king_center_file: [i32; 2],
    // Mobility rows are [reference square count, middlegame, endgame].
    pub mobility: [[i32; 3]; 6],
    pub pawn_threat: [i32; 2],
    pub passed_pawn: [[i32; 2]; 8],
    pub capture: [i32; 5],
    pub phase: [i32; 6],
    pub max_phase: i32,
    pub opposite_bishops_percent: i32,
}

pub(super) fn init() -> EvalState {
    // Embed the weights so the engine also works in Fastchess's match directory.
    let inputs = [
        include_str!("../../../config/hce/09-16-gap0-1.toml"),
        include_str!("../../../config/hce/09-16-gap2plus.toml"),
        include_str!("../../../config/hce/17-24-gap0-1.toml"),
        include_str!("../../../config/hce/17-24-gap2plus.toml"),
        include_str!("../../../config/hce/25-32-unequal-material.toml"),
        include_str!("../../../config/hce/25-32-equal-material.toml"),
        include_str!("../../../config/hce/17-24-gap0-1-flanks.toml"),
    ];
    EvalState {
        endgames: [
            include_str!("../../../config/endgame/unequal-gap2plus-rookless-0p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rookless-1p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rookless-2p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rookless-3pplus.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rook-0p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rook-1p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rook-2p.toml"),
            include_str!("../../../config/endgame/unequal-gap2plus-rook-3pplus.toml"),
            include_str!("../../../config/endgame/unequal-gap0-1-0-1pq.toml"),
            include_str!("../../../config/endgame/unequal-gap0-1-2pq.toml"),
            include_str!("../../../config/endgame/unequal-gap0-1-3pluspq.toml"),
            include_str!("../../../config/endgame/equal-gap0-3-0p.toml"),
            include_str!("../../../config/endgame/equal-gap0-3-1p.toml"),
            include_str!("../../../config/endgame/equal-gap0-3-2p.toml"),
            include_str!("../../../config/endgame/equal-gap0-3-3pplus.toml"),
            include_str!("../../../config/endgame/equal-gap4plus-no-minor-0-1pq.toml"),
            include_str!("../../../config/endgame/equal-gap4plus-no-minor-2pluspq.toml"),
            include_str!("../../../config/endgame/equal-gap4plus-minor-0-1pq.toml"),
            include_str!("../../../config/endgame/equal-gap4plus-minor-2pluspq.toml"),
        ]
        .map(|s| crate::endgame::Endgame::parse(s).expect("invalid endgame weights")),
        opening: toml::from_str(include_str!("../../../config/opening.toml"))
            .expect("invalid opening weights"),
        rooks: toml::from_str(include_str!("../../../config/rooks.toml"))
            .expect("invalid rook weights"),
        pawns: toml::from_str(include_str!("../../../config/pawns.toml"))
            .expect("invalid pawn weights"),
        buckets: inputs.map(|s| Hce::parse(s).expect("invalid HCE weights")),
    }
}

impl Hce {
    pub(super) fn parse(input: &str) -> anyhow::Result<Self> {
        let weights: Weights = toml::from_str(input)?;
        anyhow::ensure!(
            weights.valid(),
            "invalid HCE phase or opposite-bishop scaling"
        );
        Ok(Self::new(weights))
    }

    pub(super) fn new(weights: Weights) -> Self {
        Self {
            squares: weights.tables(),
            weights,
        }
    }
}

impl Weights {
    pub(super) fn valid(&self) -> bool {
        self.max_phase > 0
            && self.phase.iter().all(|&v| v >= 0)
            && (0..=100).contains(&self.opposite_bishops_percent)
    }

    // Fold material and positional weights into a single lookup at initialization.
    fn tables(&self) -> [[[i32; 2]; 64]; 6] {
        std::array::from_fn(|piece| {
            std::array::from_fn(|sq| {
                let rank = sq / 8;
                let file = sq % 8;
                let x = file.min(7 - file) as i32;
                let center = crate::bitboard::CENTRALITY[sq];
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
                    self.material.get(piece).map_or(0, |v| v[phase])
                        + center * self.center[piece][phase]
                        + extra
                })
            })
        })
    }
}
