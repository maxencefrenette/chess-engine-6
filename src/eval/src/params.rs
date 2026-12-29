use crate::EvalState;

pub(super) fn init() -> EvalState {
    // Embed the weights so the engine also works in Fastchess's match directory.
    let inputs = [
        include_str!("../../../config/hce/09-10-gap0-1.toml"),
        include_str!("../../../config/hce/11-12-gap0-1.toml"),
        include_str!("../../../config/hce/13-14-gap0-1.toml"),
        include_str!("../../../config/hce/15-16-gap0-1.toml"),
        include_str!("../../../config/hce/09-16-gap2plus-even.toml"),
        include_str!("../../../config/hce/09-16-gap2plus-odd.toml"),
        include_str!("../../../config/hce/17-18-gap0-1.toml"),
        include_str!("../../../config/hce/19-20-gap0-1.toml"),
        include_str!("../../../config/hce/21-22-gap0-1.toml"),
        include_str!("../../../config/hce/23-24-gap0-1.toml"),
        include_str!("../../../config/hce/17-20-gap2plus.toml"),
        include_str!("../../../config/hce/21-24-gap2plus.toml"),
        include_str!("../../../config/hce/17-24-gap0-1-flanks.toml"),
        include_str!("../../../config/hce/25-32-unequal-material.toml"),
        include_str!("../../../config/hce/25-32-equal-material.toml"),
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
        .map(|s| toml::from_str(s).expect("invalid endgame weights")),
        minors: [
            include_str!("../../../config/bvb-same.toml"),
            include_str!("../../../config/bvb-opposite.toml"),
            include_str!("../../../config/bvn.toml"),
            include_str!("../../../config/nvn.toml"),
        ]
        .map(|s| toml::from_str(s).expect("invalid minor piece weights")),
        opening: toml::from_str(include_str!("../../../config/opening.toml"))
            .expect("invalid opening weights"),
        rooks: toml::from_str(include_str!("../../../config/rooks.toml"))
            .expect("invalid rook weights"),
        pawns: toml::from_str(include_str!("../../../config/pawns.toml"))
            .expect("invalid pawn weights"),
        buckets: inputs.map(|s| toml::from_str(s).expect("invalid HCE weights")),
    }
}
