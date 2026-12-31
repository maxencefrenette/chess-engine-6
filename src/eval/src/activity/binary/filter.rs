//! Omit unreachable feature rows when writing a checkpoint. The full
//! lookup table and feature IDs stay unchanged at evaluation time.
use crate::EvaluatorId;
use crate::activity::{Profile, layout::*};
use crate::registry::king_buckets::{HOME, HOME_OPPOSITE};

// Some older and cold-start tables contain weights even for impossible
// pawn states. Keep the direct row IDs, omitting just their payloads.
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

// When both kings are on their home flanks, reflection puts ours on
// a1–c1. Omit contacts with either king on an unreachable square.
fn restrict_home_kings(keep: &mut [bool], mask: u32) {
    keep[SHELTER.start + 3 * 512..SHELTER.end].fill(false);
    if keep.len() != KING_PIECE_SQUARE.end {
        return;
    }
    let mut link = 0;
    for (role, origins) in LINK_INDEX.iter().enumerate() {
        for (from, targets) in origins.iter().enumerate() {
            for (to, &id) in targets.iter().enumerate() {
                if id == u16::MAX {
                    continue;
                }
                if role == 5 && from > 2 {
                    for target in 0..12 {
                        keep[CONTACTS.row(target * LINKS + link)] = false;
                    }
                }
                keep[CONTACTS.row(5 * LINKS + link)] &= to <= 2;
                keep[CONTACTS.row(11 * LINKS + link)] &= to >= 56 && (mask & (1 << (to % 8))) != 0;
                link += 1;
            }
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
        for (i, flag) in keep[SHELTER.start..SHELTER.end].iter_mut().enumerate() {
            *flag = (i % 512).count_ones() <= max_pawns;
        }
        let pst = if profile == Profile::Opening {
            OPENING_SQUARE
        } else {
            KING_PIECE_SQUARE
        };
        let mask = id.king_buckets();
        if matches!(mask, HOME | HOME_OPPOSITE) {
            restrict_home_kings(&mut keep, mask);
        }
        for (bucket, rows) in keep[pst.start..pst.end]
            .chunks_exact_mut(5 * 64)
            .enumerate()
        {
            if mask & (1 << bucket) == 0 {
                rows.fill(false);
            }
        }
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
    // In the queenless target table, the king follows the rook.
    let links = profile.has_links();
    let (mut row, roles): (usize, &[usize]) = if links {
        (CONTACTS.start, &[0, 1, 2, 3, 4, 5])
    } else if profile.full_rows() == TARGETS.end {
        (TARGETS.start, &[0, 1, 2, 3, 5])
    } else {
        return keep;
    };
    for offset in [0, 6] {
        for &to in roles {
            for &from in roles {
                let width = if links { LINK_COUNTS[from] } else { 64 };
                if !possible[offset + to][from] {
                    omit(row..row + width);
                }
                row += width;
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
    fn home_king_restrictions_apply_to_both_ends_of_a_contact() {
        use crate::GeneralId::*;
        use shakmaty::Square::*;
        let contact = |target: usize, role: usize, from: shakmaty::Square, to: shakmaty::Square| {
            let slot = LINK_INDEX[role][from as usize][to as usize];
            let index = CHECKPOINT_LINKS.iter().position(|&i| i == slot).unwrap();
            CONTACTS.row(target * LINKS + index)
        };
        for (route, target, excluded) in [
            (Mid17To20FlanksClose2Q2R, A8, H8),
            (MidOppositeFlanksCloseTwoQueens, H8, A8),
        ] {
            let rows = checkpoint_rows(Profile::Attack, Some(EvaluatorId::General(route)));
            assert!(rows[contact(11, 3, D8, target)]);
            assert!(!rows[contact(11, 3, D8, excluded)]);
            assert!(rows[contact(5, 3, D1, C1)]);
            assert!(!rows[contact(5, 3, D1, E1)]);
            assert!(rows[contact(6, 5, C1, D2)]);
            assert!(!rows[contact(6, 5, D1, D2)]);
            assert!(!rows[SHELTER.row(3 * 512)]);
        }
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
    fn a_pooled_seed_keeps_rows_omitted_from_a_specialist() {
        let profile = Profile::Queenless;
        let mut model = Activity::new(profile);
        model.table = Rows::zeroed(profile.rows()).unwrap();
        let bishop = MOBILITY.row(64);
        let rook = MOBILITY.row(128);
        let bishop_defends_rook = TARGETS.row((3 * 5 + 2) * 64);
        let rook_takes_bishop = TARGETS.row(((5 + 2) * 5 + 3) * 64);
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
        let row = |bucket: usize| OPENING_SQUARE.row(bucket * 5 * 64);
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
