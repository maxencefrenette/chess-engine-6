//! Omit unreachable feature rows when writing a checkpoint. The full
//! lookup table and feature IDs stay unchanged at evaluation time.
use crate::EvaluatorId;
use crate::activity::{Profile, layout::*};
use crate::registry::king_buckets::{HOME, HOME_OPPOSITE};

// Folding coarse features can populate impossible pawn states. Keep
// the direct row IDs, omitting just their payloads.
fn possible_pawn_state(index: usize, max_pawns: u32) -> bool {
    let rank = index / (64 * 8);
    let passed = index & 1 != 0;
    let supported = index & 2 != 0;
    let blocked = index & 8 != 0;
    let unsafe_push = index & 16 != 0;
    let blocked_by_pawn = index & 32 != 0;
    // Support behind and a neighbor abreast require distinct friendly
    // pawns. An enemy blocking the push can't also attack that square.
    let friendly = 1 + (index & 6).count_ones();
    let enemy = (index & 48).count_ones().max(u32::from(!passed));
    friendly + enemy <= max_pawns
        && (1..=6).contains(&rank)
        && !(rank == 1 && supported)
        && !(rank >= 5 && unsafe_push)
        && (rank != 6 || passed)
        && !(passed && (unsafe_push || blocked_by_pawn))
        && (!blocked_by_pawn || blocked)
}

// Checkpoint order is six friendly then six enemy targets. Count the
// second piece explicitly when a piece protects one of its own kind.
fn material_contacts(keys: &[u32]) -> [[bool; 6]; 12] {
    let mut available = [[false; 6]; 12];
    // Keys store QRBN counts per side. Pawns have no restriction here.
    let counts = |k: u32| [8, k & 15, (k >> 4) & 15, (k >> 8) & 15, (k >> 12) & 15, 1];
    for &key in keys {
        let a = counts(key);
        let b = counts(key >> 16);
        for (us, them) in [(a, b), (b, a)] {
            for (from, n) in us.into_iter().enumerate() {
                if n == 0 {
                    continue;
                }
                for to in 0..6 {
                    available[to][from] |= us[to] > u32::from(from == to);
                    available[to + 6][from] |= them[to] > 0;
                }
            }
        }
    }
    available
}

// Files are reflected around our king. It lies on a–d, or a1–c1 on
// routes requiring both kings on their home flanks.
fn restrict_contacts(keep: &mut [bool], mask: u32) {
    let home = matches!(mask, HOME | HOME_OPPOSITE);
    for (i, row) in keep[CONTACTS.start..CONTACTS.end].iter_mut().enumerate() {
        let to = i % 64;
        let attacker = i / 64 % 6;
        let target = i / (6 * 64);
        *row &= match attacker {
            0 => to >= 16,
            5 if home => to < 16 && to % 8 < 4,
            5 => to % 8 < 5,
            _ => true,
        };
        *row &= match target {
            0 | 6 => (8..56).contains(&to),
            5 if home => to <= 2,
            5 => to % 8 < 4,
            11 if home => to >= 56 && mask & (1 << (to % 8)) != 0,
            _ => true,
        };
    }
}

fn filter_attack_rows(keep: &mut [bool], profile: Profile, id: EvaluatorId, max_pawns: u32) {
    // Double attacks are a subset of attacks. Every escape is unattacked.
    for (i, row) in keep[KING_ZONE.start..KING_ZONE.end].iter_mut().enumerate() {
        let (attacked, twice, escapes) = (i / 81, i / 9 % 9, i % 9);
        *row = twice <= attacked && attacked + escapes <= 8;
    }
    let mask = id.king_buckets();
    if profile.has_links() {
        restrict_contacts(keep, mask);
        for (i, row) in keep[QUEEN_MOBILITY.start..QUEEN_MOBILITY.end]
            .iter_mut()
            .enumerate()
        {
            // Safe queen moves in the king zone cannot exceed all safe moves.
            *row = i / 32 <= i % 32;
        }
        for (i, row) in keep[PAWN_BALANCE.start..PAWN_BALANCE.end]
            .iter_mut()
            .enumerate()
        {
            *row = (i / 16 / 9 + i / 16 % 9) <= max_pawns as usize;
        }
    }
    for (i, flag) in keep[SHELTER.start..SHELTER.end].iter_mut().enumerate() {
        *flag = (i % 512).count_ones() <= max_pawns;
    }
    let pst = if profile == Profile::Opening {
        OPENING_SQUARE
    } else {
        KING_PIECE_SQUARE
    };
    if matches!(mask, HOME | HOME_OPPOSITE) {
        keep[SHELTER.start + 3 * 512..SHELTER.end].fill(false);
    }
    for (bucket, rows) in keep[pst.start..pst.end]
        .chunks_exact_mut(5 * 64)
        .enumerate()
    {
        if mask & (1 << bucket) == 0 {
            rows.fill(false);
        } else {
            // The first role in every king bucket is a pawn.
            rows[..8].fill(false);
            rows[56..64].fill(false);
        }
    }
}

// Related routes can start from the same network. Filter unreachable
// rows on save without adding a separate runtime layout for every key.
pub(super) fn checkpoint_rows(profile: Profile, route: Option<EvaluatorId>) -> Vec<bool> {
    let mut keep = vec![true; profile.full_rows()];
    if matches!(profile, Profile::Pawns | Profile::RookPawns) {
        return keep;
    }
    // A material key has a four-bit count for each non-pawn role and color.
    let max_pawns = route
        .and_then(|id| {
            id.material_keys()
                .iter()
                .map(|key| {
                    let pieces: u32 = (0..8).map(|i| (key >> (4 * i)) & 15).sum();
                    id.piece_range().1.saturating_sub(2 + pieces)
                })
                .max()
        })
        .unwrap_or(16);
    for (i, flag) in keep[PAWN_STATE.start..PAWN_STATE.end]
        .iter_mut()
        .enumerate()
    {
        *flag = possible_pawn_state(i, max_pawns);
    }
    let Some(id) = route else { return keep };
    if profile == Profile::Opening || profile.has_links() {
        filter_attack_rows(&mut keep, profile, id, max_pawns);
    }
    let keys = id.material_keys();
    if keys.is_empty() {
        return keep;
    }
    let possible = material_contacts(keys);
    let mut omit = |range: std::ops::Range<usize>| keep[range].fill(false);
    for role in [1, 2, 3, 4] {
        // Every present role can have a friendly king as a target.
        if possible[5][role] {
            continue;
        }
        let pst = PIECE_SQUARE.row(role * 128);
        omit(pst..pst + 128);
        let mobility = MOBILITY.row((role - 1) * 64);
        omit(mobility..mobility + 64);
        if profile.has_links() {
            for bucket in 0..24 {
                let start = KING_PIECE_SQUARE.row((5 * bucket + role) * 64);
                omit(start..start + 64);
            }
        }
    }
    if profile.has_links() {
        let mut row = CONTACTS.start;
        for target in possible {
            for present in target {
                if !present {
                    omit(row..row + 64);
                }
                row += 64;
            }
        }
    } else if profile.full_rows() == TARGETS.end {
        // Keep every reachable combination of queenless attackers.
        let roles = [0, 1, 2, 3, 5]; // Pawn, knight, bishop, rook, king.
        let codes = [0b0011, 0b0101, 0b1001, 0b0110, 0b1100];
        for side in 0..2 {
            for (target, role) in roles.into_iter().enumerate() {
                let mut active = [false; 16];
                active[0] = true;
                for (attacker, code) in roles.into_iter().zip(codes) {
                    if possible[side * 6 + role][attacker] {
                        for i in 0..16 {
                            active[i | code] |= active[i];
                        }
                    }
                }
                for (i, present) in active.into_iter().enumerate() {
                    if !present {
                        let row = TARGETS.row(((side * 8 + target) * 16 + i) * 32);
                        omit(row..row + 32);
                    }
                }
            }
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activity::{Activity, Rows, WIDTH};

    #[test]
    fn pawn_states_need_enough_distinct_pawns() {
        let e4 = 28 * 64;
        // Even an unsupported pawn needs an enemy pawn to stop it passing.
        assert!(possible_pawn_state(e4 + 1, 1));
        assert!(!possible_pawn_state(e4, 1));
        assert!(possible_pawn_state(e4, 2));
        let supported_neighbor = 2 | 4;
        let unsafe_and_blocked_by_pawn = 8 | 16 | 32;
        let row = e4 + supported_neighbor + unsafe_and_blocked_by_pawn;
        assert!(!possible_pawn_state(row, 4));
        assert!(possible_pawn_state(row, 5));
        let route = EvaluatorId::General(crate::GeneralId::KRPvKB);
        let rows = checkpoint_rows(Profile::Queenless, Some(route));
        assert!(rows[PAWN_STATE.row(e4 + 1)]);
        assert!(!rows[PAWN_STATE.row(e4)]);
    }

    #[test]
    fn saved_king_zone_counts_obey_the_eight_square_limit() {
        let id = EvaluatorId::General(crate::GeneralId::Mid17To20FlanksClose2Q2R);
        let rows = checkpoint_rows(Profile::Attack, Some(id));
        let saved = |attacked: usize, twice: usize, free: usize| {
            rows[KING_ZONE.row((attacked * 9 + twice) * 9 + free)]
        };
        assert!(saved(4, 4, 4));
        assert!(saved(8, 0, 0));
        assert!(!saved(4, 5, 0));
        assert!(!saved(5, 0, 4));
    }

    #[test]
    fn home_king_restrictions_apply_to_both_ends_of_a_contact() {
        use crate::GeneralId::*;
        use shakmaty::Square::*;
        let contact = |target: usize, role: usize, to: shakmaty::Square| {
            CONTACTS.row((target * 6 + role) * 64 + to as usize)
        };
        for (route, target, excluded) in [
            (Mid17To20FlanksClose2Q2R, A8, H8),
            (MidOppositeFlanksCloseTwoQueens, H8, A8),
        ] {
            let rows = checkpoint_rows(Profile::Attack, Some(EvaluatorId::General(route)));
            assert!(rows[contact(11, 3, target)]);
            assert!(!rows[contact(11, 3, excluded)]);
            assert!(rows[contact(5, 3, C1)]);
            assert!(!rows[contact(5, 3, E1)]);
            assert!(rows[contact(6, 5, D2)]);
            assert!(!rows[contact(6, 5, E2)]);
            assert!(!rows[SHELTER.row(3 * 512)]);
        }
    }

    #[test]
    fn pawn_and_king_contacts_stop_at_their_relative_boundaries() {
        use shakmaty::Square::*;
        let mut rows = vec![true; CONTACTS.end];
        restrict_contacts(&mut rows, u32::MAX);
        let saved = |target: usize, attacker: usize, square| {
            rows[CONTACTS.row((target * 6 + attacker) * 64 + square as usize)]
        };
        assert!(saved(6, 0, C3));
        assert!(!saved(6, 0, C2));
        assert!(!saved(0, 3, B1));
        assert!(!saved(6, 3, B8));
        assert!(saved(3, 5, E5));
        assert!(!saved(3, 5, F5));
        assert!(saved(5, 3, D4));
        assert!(!saved(5, 3, E4));
    }

    #[test]
    fn saved_contacts_respect_both_colors_and_piece_multiplicity() {
        let rook_vs_bishop = 0x0100_0010;
        let contacts = material_contacts(&[rook_vs_bishop]);
        assert!(contacts[6 + 2][3] && contacts[6 + 3][2]);
        assert!(!contacts[2][3] && !contacts[3][3]);
        let union = material_contacts(&[rook_vs_bishop, 0x0210_0000]);
        assert!(union[2][3] && union[3][3] && union[6 + 2][3]);
        assert!(!union[2][2]);
    }

    #[test]
    fn unfiltered_encoding_keeps_rows_omitted_from_a_specialist() {
        let profile = Profile::Queenless;
        let mut model = Activity::new(profile);
        model.table = Rows::zeroed(profile.rows()).unwrap();
        let bishop = MOBILITY.row(64);
        let rook = MOBILITY.row(128);
        let bishop_defends_rook = TARGETS.row((3 * 16 + 9) * 32);
        let rook_takes_bishop = TARGETS.row(((8 + 2) * 16 + 6) * 32);
        for row in [bishop, rook, bishop_defends_rook, rook_takes_bishop] {
            model.table[row].0[0] = 1;
        }
        let bytes = model.encode_for(Some(EvaluatorId::General(crate::GeneralId::KRPvKB)));
        let filtered = Activity::decode(profile, &bytes).unwrap();
        assert_eq!(filtered.table[bishop].0[0], 1);
        assert_eq!(filtered.table[rook].0[0], 1);
        assert_eq!(filtered.table[bishop_defends_rook].0[0], 0);
        assert_eq!(filtered.table[rook_takes_bishop].0[0], 1);
        assert_eq!(model.encode().len(), bytes.len() + WIDTH);
        let rooks = Activity::decode(
            profile,
            &model.encode_for(Some(EvaluatorId::Queenless(crate::QueenlessId::KRPPvKR))),
        )
        .unwrap();
        assert_eq!(rooks.table[bishop].0[0], 0);
        assert_eq!(rooks.table[rook].0[0], 1);
    }

    #[test]
    fn specialist_keeps_only_reachable_king_buckets() {
        use crate::GeneralId::*;

        let profile = Profile::Opening;
        let mut model = Activity::new(profile);
        model.table = Rows::zeroed(profile.rows()).unwrap();
        let row = |bucket: usize| OPENING_SQUARE.row(bucket * 5 * 64 + 8);
        for bucket in 0..24 {
            model.table[row(bucket)].0[0] = 1;
        }
        let saved = |route: Option<crate::GeneralId>| {
            let bytes = model.encode_for(route.map(EvaluatorId::General));
            let restored = Activity::decode(profile, &bytes).unwrap();
            (0..24)
                .filter(|&b| restored.table[row(b)].0[0] == 1)
                .collect::<Vec<_>>()
        };
        assert_eq!(saved(None), (0..24).collect::<Vec<_>>());
        assert_eq!(saved(Some(OpeningEqualMaterialQueenless)), saved(None));
        assert_eq!(saved(Some(EqualMaterialFlankKingsFull)), [0, 1, 2]);
        assert_eq!(
            saved(Some(OpeningEqualMaterial)),
            (0..24).filter(|b| b % 8 < 4).collect::<Vec<_>>()
        );
        assert_eq!(
            saved(Some(OpeningEqualMaterialOppositeFlanks)),
            (0..24).filter(|b| b % 8 >= 4).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pawn_rows_omit_impossible_states_only() {
        let mut model = Activity::new(Profile::Rooks);
        model.table = Rows::zeroed(model.profile.rows()).unwrap();
        let e4 = |flags| pawn_state(28, flags);
        let passed = 1;
        let blocked = 8;
        let enemy = 32;
        for flags in [passed, blocked | enemy, passed | enemy | blocked, enemy] {
            model.table[e4(flags)].0[0] = 9;
        }
        let bytes = model.encode();
        let restored = Activity::decode(Profile::Rooks, &bytes).unwrap();
        assert_eq!(restored.table[e4(passed)].0[0], 9);
        assert_eq!(restored.table[e4(blocked | enemy)].0[0], 9);
        assert_eq!(restored.table[e4(passed | blocked | enemy)].0[0], 0);
        assert_eq!(restored.table[e4(enemy)].0[0], 0);
    }
}
