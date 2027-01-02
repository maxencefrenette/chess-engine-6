//! During training, a rare feature also updates a few coarser versions of
//! itself. Fold those rows into the original table once before quantizing.
//! Different evaluators never share parameters.
use super::{Network, Profile};
use crate::activity::features::{pawns, piece_pawns};
use crate::activity::layout::*;
use std::sync::LazyLock;

const PROFILES: [Profile; 7] = [
    Profile::Opening,
    Profile::Attack,
    Profile::Queenless,
    Profile::Minors,
    Profile::Rooks,
    Profile::Pawns,
    Profile::PiecePawns,
];
static FACTORS: LazyLock<[Factors; PROFILES.len()]> = LazyLock::new(|| PROFILES.map(Factors::new));

const NONE: u16 = u16::MAX;
const MAX_PARENTS: usize = 3;

pub(super) struct Factors {
    pub(super) rows: usize,
    parents: Vec<[u16; MAX_PARENTS]>,
}

impl Factors {
    pub(super) fn get(profile: Profile) -> &'static Self {
        // Imbalanced middlegames use the same row IDs, without activating contacts.
        let profile = if profile == Profile::Imbalanced {
            Profile::Attack
        } else {
            profile
        };
        let index = PROFILES.iter().position(|&p| p == profile).unwrap();
        &FACTORS[index]
    }

    pub(super) fn max_rows() -> usize {
        FACTORS.iter().map(|f| f.rows).max().unwrap()
    }

    fn new(profile: Profile) -> Self {
        let mut f = Self {
            rows: profile.rows(),
            parents: vec![[NONE; MAX_PARENTS]; profile.rows()],
        };
        match profile {
            Profile::Pawns => {
                f.add(pawns::STATE, 6 * 64, |i| i / 512 * 64 + i % 64);
                f.add(pawns::STATE, 48, |i| i / 64);
                f.add(pawns::STATE, 64, |i| i % 64);
                f.add(pawns::RACE, 32, |i| i % 32);
                // Keep passed status, pool over king attacks on the pawn.
                // The lead in a race also transfers across ranks.
                let d = pawns::DISTANCES;
                f.add(d, 2 * 15, |i| i / 256 % 2 * 15 + i / 8 % 8 + 7 - i % 8);
                f.add(d, 6 * 2 * 8, |i| i / 256 * 8 + i / 8 % 8);
                f.add(d, 6 * 2 * 8, |i| i / 256 * 8 + i % 8);
                return f;
            }
            Profile::PiecePawns => {
                f.piece_pawns();
                return f;
            }
            Profile::Opening => {
                // The second table always puts the opposing king on files a–d.
                f.add(OPENING_SQUARE, 5 * 64, |i| i % (5 * 64));
                f.add(OPENING_SQUARE, 5 * 64, |i| {
                    let bucket = i / (5 * 64);
                    (i % (5 * 64)) ^ if bucket & 4 != 0 { 7 } else { 0 }
                });
            }
            Profile::Attack => {
                // Piece placement independent of the enemy king bucket,
                // contacts independent of the target square.
                f.add(KING_PIECE_SQUARE, 5 * 64, |i| i % (5 * 64));
                // The same attack can occur on many files. Learn its
                // horizontal and vertical distances from the enemy king.
                f.add(KING_PIECE_SQUARE, 5 * 64, |i| {
                    let bucket = i / (5 * 64);
                    let file = (i % 8).abs_diff(bucket % 8);
                    let rank = (i / 8 % 8).abs_diff(7 - bucket / 8);
                    i / 64 % 5 * 64 + rank * 8 + file
                });
                f.distances(PUSH_DISTANCE);
                f.distances(FINISH_DISTANCE);
                f.add(PASSER_CONTROL, 64, |i| i % 64);
                f.add(PAWN_BALANCE, 9 * 9, |i| i / 16);
                f.add(PAWN_BALANCE, 17 * 16, |i| {
                    (i / 16 / 9 + i / 16 % 9) * 16 + i % 16
                });
                f.add(KING_COVER, 9, |i| i % 9);
                f.add(KING_COVER, 32, |i| i / 9);
                // Share the ordinary exchange with its x-ray variants.
                f.add(EXCHANGES, 5 * 5 * 6 * 8, |i| i / 32 * 8 + i % 8);
                f.add(EXCHANGES, 5 * 5 * 6, |i| i / 32);
                f.add(CONTACTS, 12 * 6, |i| i / 64);
                f.add(EXCHANGES, 5 * 5, |i| i / 192);
            }
            _ => {
                f.add(PIECE_SQUARE, 6 * 64, |i| i / 128 * 64 + i % 64);
                // Keep rank and passed status, then just one king's distance.
                f.axes(PAWN_RANK_DISTANCE);
                if profile == Profile::Queenless {
                    f.add(TARGETS, 13 * 16, |i| i / 32);
                }
            }
        }
        if matches!(profile, Profile::Opening | Profile::Attack) {
            // Fold the individual counts into the joint king-zone feature.
            for divisor in [1, 9, 81] {
                f.add(KING_ZONE, 9, |i| i / divisor % 9);
            }
            // Pool mobility by role and its high bit (structure or long queen range).
            f.add(MOBILITY, 8, |i| i / 64 * 2 + ((i >> 4) & 1));
        }
        // Pawn flags by rank, irrespective of file.
        f.add(PAWN_STATE, 8 * 64, |i| i / 512 * 64 + i % 64);
        if !matches!(profile, Profile::Opening | Profile::Attack) {
            // The pawn state already encodes its square. Learn both axes
            // independently during training and fold them into that row.
            f.add(PAWN_STATE, 64, |i| i / 64);
            f.add(PAWN_STATE, 64, |i| i % 64);
        }
        // Learn each adjacent file pair even when the full wing is rare.
        for file in 0..3 {
            f.add(PAWN_WING, 16, |wing| {
                let pair = wing >> file;
                (pair & 3) | ((pair >> 4 & 3) << 2)
            });
        }
        for table in [MATERIAL_GAP, GAP_AFTER_CAPTURE] {
            f.add(table, 5, |i| i.clamp(8, 12) - 8);
            f.add(table, 5, |i| (i.clamp(4, 16) - 4) / 3);
        }
        f.add(CAPTURE_GAIN, 4, |i| i.min(3));
        f.add(CAPTURE_GAIN, 4, |i| (i / 2).min(3));
        f
    }

    // Learn either coordinate of a pair independently of the other.
    fn axes(&mut self, table: Table) {
        let size = (table.end - table.start) / 8;
        self.add(table, size, |i| i / 8);
        self.add(table, size, |i| i / 64 * 8 + i % 8);
    }

    fn distances(&mut self, table: Table) {
        self.axes(table);
        // The lead in a race matters even when both kings are far away.
        let groups = (table.end - table.start) / 64;
        self.add(table, groups * 15, |i| i / 64 * 15 + i / 8 % 8 + 7 - i % 8);
    }

    fn piece_pawns(&mut self) {
        use piece_pawns::*;
        self.add(STRUCTURE, 6 * 32, |i| i / 128 * 32 + i % 32);
        self.add(STRUCTURE, 24, |i| i / 32);
        self.add(STRUCTURE, 32, |i| i % 32);
        for table in [DISTANCES, PROMOTION, PIECE_DISTANCE] {
            self.distances(table);
        }
        for table in [OWN_KING, DEFENDER, SUPPORT, BLOCKADE] {
            self.axes(table);
            // Transfer piece and king placement across files. Keep both
            // ranks and the lateral distance from the pawn's file.
            self.add(table, 6 * 64, |i| {
                let file = i / 64 % 4;
                i / 256 * 64 + (i & 56) + file.abs_diff(i % 8)
            });
        }
        self.add(STATE, 6 * 64, |i| i / 256 * 64 + i % 64);
        for table in [STATE, PRESSURE, ROUTE] {
            self.add(table, 64, |i| i % 64);
        }
        self.add(PATH, 32, |i| i % 32);
    }

    fn add(&mut self, table: Table, size: usize, index: impl Fn(usize) -> usize) {
        assert!(self.rows + size <= usize::from(NONE));
        for (i, parents) in self.parents[table.start..table.end].iter_mut().enumerate() {
            let row = index(i);
            assert!(row < size);
            let slot = parents.iter_mut().find(|id| **id == NONE).unwrap();
            *slot = (self.rows + row) as u16;
        }
        self.rows += size;
    }

    fn extra(&self, row: usize) -> impl Iterator<Item = u16> + '_ {
        self.parents[row]
            .iter()
            .copied()
            .take_while(|&id| id != NONE)
    }

    pub(super) fn append(&self, ids: &mut Vec<u16>, side: &[u16]) -> u16 {
        let start = ids.len();
        ids.extend_from_slice(side);
        for &id in side {
            ids.extend(self.extra(usize::from(id)));
        }
        (ids.len() - start).try_into().unwrap()
    }

    pub(super) fn fold<const W: usize, const H: usize>(&self, net: &mut Network<W, H>) {
        let n = self.parents.len();
        let (table, extra) = net.table.split_at_mut(n);
        for (i, row) in table.iter_mut().enumerate() {
            for id in self.extra(i) {
                for (x, y) in row.iter_mut().zip(&extra[usize::from(id) - n]) {
                    *x += y;
                }
            }
        }
        net.table.truncate(n);
    }
}

#[test]
fn pawn_races_share_a_lead_across_ranks_but_keep_passers_separate() {
    let factors = Factors::get(Profile::Pawns);
    let race = |rank: usize, flags: usize, own: usize, enemy: usize| {
        let row = pawns::DISTANCES.row(((rank - 1) * 8 + flags) * 64 + own * 8 + enemy);
        factors.extra(row).collect::<Vec<_>>()
    };
    let pawn = race(2, 0, 2, 4);
    assert_eq!(pawn, race(2, 3, 2, 4));
    assert_eq!(pawn[0], race(5, 0, 1, 3)[0]);
    assert_ne!(pawn[0], race(2, 4, 2, 4)[0]);
    assert_ne!(pawn[0], race(2, 0, 4, 2)[0]);
}

#[test]
fn piece_square_factors_transfer_across_king_placements() {
    use shakmaty::Square;

    for (profile, table) in [
        (Profile::Opening, OPENING_SQUARE),
        (Profile::Attack, KING_PIECE_SQUARE),
    ] {
        let factors = Factors::get(profile);
        let knight = |king_file: usize, sq: Square| {
            let row = table.row((5 * king_file + 1) * 64 + sq as usize);
            factors.extra(row).collect::<Vec<_>>()
        };
        // Ne5 against Kg8 and Nd5 against Kb8 are mirror images.
        let a = knight(6, Square::E5);
        let b = knight(1, Square::D5);
        assert_ne!(a[0], b[0]);
        assert_eq!(a[1], b[1]);
        assert_ne!(a[1], knight(6, Square::E4)[1]);
    }
}

#[test]
fn folding_preserves_sums_including_repeated_features() {
    for profile in PROFILES {
        let factors = Factors::get(profile);
        let mut net = Network::<32, 8>::zero(factors.rows);
        for (i, row) in net.table.iter_mut().enumerate() {
            row.fill(((i % 31) as f32 - 15.) / 128.);
        }
        let mut rows = Vec::new();
        let mut expected = Vec::new();
        for id in 0..profile.rows() as u16 {
            rows.clear();
            let count = factors.append(&mut rows, &[id, id]);
            assert_eq!(usize::from(count), rows.len());
            expected.push(
                rows.iter()
                    .map(|&r| net.table[usize::from(r)][0])
                    .sum::<f32>(),
            );
        }
        factors.fold(&mut net);
        assert_eq!(net.table.len(), profile.rows());
        for (row, sum) in net.table.iter().zip(expected) {
            assert!(row.iter().all(|&x| x * 2. == sum));
        }
    }
}
