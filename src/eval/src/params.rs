use crate::{EvalState, hce::Hce};

// The CLI name, training path and engine's embedded weights share one source.
pub(super) struct Config {
    pub name: &'static str,
    pub range: (u32, u32),
    weights: &'static str,
}

impl Config {
    fn load(&self) -> Hce {
        toml::from_str(self.weights)
            .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", self.name))
    }
}

macro_rules! config {
    ($name:literal, $min:literal, $max:literal) => {
        Config {
            name: $name,
            range: ($min, $max),
            weights: include_str!(concat!("../../../config/", $name, ".toml")),
        }
    };
}

pub(super) const OPENINGS: [Config; 3] = [
    config!("openings/25-32-queens-and-minors", 25, 32),
    config!("openings/25-32-unequal-material", 25, 32),
    config!("openings/25-32-equal-material", 25, 32),
];

pub(super) const MIDDLEGAMES: [Config; 7] = [
    config!("middlegame/17-18-gap0-1", 17, 18),
    config!("middlegame/19-20-gap0-1", 19, 20),
    config!("middlegame/21-22-gap0-1", 21, 22),
    config!("middlegame/23-24-gap0-1", 23, 24),
    config!("middlegame/17-20-gap2plus", 17, 20),
    config!("middlegame/21-24-gap2plus", 21, 24),
    config!("middlegame/17-24-gap0-1-flanks", 17, 24),
];

pub(super) const ENDGAMES: [Config; 25] = [
    config!("endgame/09-10-gap0-1", 9, 10),
    config!("endgame/11-12-gap0-1", 11, 12),
    config!("endgame/13-14-gap0-1", 13, 14),
    config!("endgame/15-16-gap0-1", 15, 16),
    config!("endgame/09-16-gap2plus-even", 9, 16),
    config!("endgame/09-16-gap2plus-odd", 9, 16),
    // The remaining routes have at most eight pieces.
    config!("endgame/unequal-gap2plus-rookless-0p", 3, 8),
    config!("endgame/unequal-gap2plus-rookless-1p", 3, 8),
    config!("endgame/unequal-gap2plus-rookless-2p", 3, 8),
    config!("endgame/unequal-gap2plus-rookless-3pplus", 3, 8),
    config!("endgame/unequal-gap2plus-rook-0p", 3, 8),
    config!("endgame/unequal-gap2plus-rook-1p", 3, 8),
    config!("endgame/unequal-gap2plus-rook-2p", 3, 8),
    config!("endgame/unequal-gap2plus-rook-3pplus", 3, 8),
    config!("endgame/unequal-gap0-1-0-1pq", 3, 8),
    config!("endgame/unequal-gap0-1-2pq", 3, 8),
    config!("endgame/unequal-gap0-1-3pluspq", 3, 8),
    config!("endgame/equal-gap0-3-0p", 3, 8),
    config!("endgame/equal-gap0-3-1p", 3, 8),
    config!("endgame/equal-gap0-3-2p", 3, 8),
    config!("endgame/equal-gap0-3-3pplus", 3, 8),
    config!("endgame/equal-gap4plus-no-minor-0-1pq", 3, 8),
    config!("endgame/equal-gap4plus-no-minor-2pluspq", 3, 8),
    config!("endgame/equal-gap4plus-minor-0-1pq", 3, 8),
    config!("endgame/equal-gap4plus-minor-2pluspq", 3, 8),
];

pub(super) const PAWNS: Config = config!("endgame/pawns", 4, 18);
pub(super) const ROOKS: Config = config!("endgame/rooks", 5, 20);
pub(super) const BVB_SAME: Config = config!("endgame/bvb-same", 5, 20);
pub(super) const BVB_OPPOSITE: Config = config!("endgame/bvb-opposite", 5, 20);
pub(super) const BVN: Config = config!("endgame/bvn", 5, 20);
pub(super) const NVN: Config = config!("endgame/nvn", 5, 20);

pub(super) fn init() -> EvalState {
    EvalState {
        openings: OPENINGS.map(|c| c.load()),
        middlegames: MIDDLEGAMES.map(|c| c.load()),
        endgames: ENDGAMES.map(|c| c.load()),
        pawns: PAWNS.load(),
        rooks: ROOKS.load(),
        minors: [BVB_SAME, BVB_OPPOSITE, BVN, NVN].map(|c| c.load()),
    }
}
