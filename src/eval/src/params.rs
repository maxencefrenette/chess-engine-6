use crate::{EvalState, hce::Hce};

// The CLI name, training path and engine's embedded weights share one source.
pub(super) struct Config {
    pub name: &'static str,
    pub range: (u32, u32),
    weights: &'static [u8],
}

impl Config {
    fn load(&self) -> Hce {
        Hce::decode(self.weights)
            .unwrap_or_else(|e| panic!("invalid weights for {}: {e}", self.name))
    }
}

macro_rules! config {
    ($name:literal, $min:literal, $max:literal) => {
        Config {
            name: $name,
            range: ($min, $max),
            weights: include_bytes!(concat!("../../../weights/", $name, ".bin")),
        }
    };
}

pub(super) const OPENINGS: [Config; 4] = [
    config!("openings/25-32-queens-and-minors-equal-pawns", 25, 32),
    config!("openings/25-32-queens-and-minors-unequal-pawns", 25, 32),
    config!("openings/25-32-equal-material", 25, 32),
    config!("openings/25-32-unequal-material", 25, 32),
];

pub(super) const MIDDLEGAMES: [Config; 14] = [
    config!("middlegame/17-18-gap0-1-2q", 17, 18),
    config!("middlegame/17-18-gap0-1-other", 17, 18),
    config!("middlegame/19-20-gap0-1-2q", 19, 20),
    config!("middlegame/19-20-gap0-1-other", 19, 20),
    config!("middlegame/21-22-gap0-1-2q", 21, 22),
    config!("middlegame/21-22-gap0-1-other", 21, 22),
    config!("middlegame/23-24-gap0-1-2q", 23, 24),
    config!("middlegame/23-24-gap0-1-other", 23, 24),
    config!("middlegame/17-20-gap2plus-2q", 17, 20),
    config!("middlegame/17-20-gap2plus-other", 17, 20),
    config!("middlegame/21-24-gap2plus-2q", 21, 24),
    config!("middlegame/21-24-gap2plus-other", 21, 24),
    config!("middlegame/17-24-gap0-1-flanks-2q", 17, 24),
    config!("middlegame/17-24-gap0-1-flanks-other", 17, 24),
];

pub(super) const ENDGAMES: [Config; 35] = [
    // 9–16 pieces, grouped by queen presence.
    config!("endgame/09-10-gap0-1-queenless", 9, 10),
    config!("endgame/11-12-gap0-1-queenless", 11, 12),
    config!("endgame/13-14-gap0-1-queenless", 13, 14),
    config!("endgame/15-16-gap0-1-queenless", 15, 16),
    config!("endgame/09-12-gap2plus-even-queenless", 9, 12),
    config!("endgame/09-12-gap2plus-odd-queenless", 9, 12),
    config!("endgame/13-16-gap2plus-even-queenless", 13, 16),
    config!("endgame/13-16-gap2plus-odd-queenless", 13, 16),
    config!("endgame/09-10-gap0-1-queens", 9, 10),
    config!("endgame/11-12-gap0-1-queens", 11, 12),
    config!("endgame/13-14-gap0-1-queens", 13, 14),
    config!("endgame/15-16-gap0-1-queens", 15, 16),
    config!("endgame/09-12-gap2plus-even-queens", 9, 12),
    config!("endgame/09-12-gap2plus-odd-queens", 9, 12),
    config!("endgame/13-16-gap2plus-even-queens", 13, 16),
    config!("endgame/13-16-gap2plus-odd-queens", 13, 16),
    // Up to eight pieces.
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
pub(super) const ROOKS: [Config; 8] = [
    config!("endgame/rooks-1p", 5, 5),
    config!("endgame/rooks-2p", 6, 6),
    config!("endgame/rooks-3p", 7, 7),
    config!("endgame/rooks-4p", 8, 8),
    config!("endgame/rooks-5p", 9, 9),
    config!("endgame/rooks-6p", 10, 10),
    config!("endgame/rooks-7p", 11, 11),
    config!("endgame/rooks-8pplus", 12, 20),
];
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
        rooks: ROOKS.map(|c| c.load()),
        minors: [BVB_SAME, BVB_OPPOSITE, BVN, NVN].map(|c| c.load()),
    }
}

#[cfg(test)]
#[test]
fn all_embedded_weights_round_trip() {
    for config in OPENINGS
        .iter()
        .chain(&MIDDLEGAMES)
        .chain(&ENDGAMES)
        .chain(&ROOKS)
        .chain([&PAWNS, &BVB_SAME, &BVB_OPPOSITE, &BVN, &NVN])
    {
        assert_eq!(config.load().encode(), config.weights, "{}", config.name);
    }
}
