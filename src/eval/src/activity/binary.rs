//! Little-endian quantized tables followed by the floating-point readout.
//! Change the version when changing feature order, scales or activations.
use super::layout::{
    ALL, CHECKPOINT_LINKS, CONTACTS, KING_PIECE_SQUARE, LINK_COUNTS, LINKS, PAWN_DISTANCE_ROWS,
    PAWN_FILE_DISTANCE, PAWN_RANK_DISTANCE, PAWN_STATE, pawn_state,
};
use super::{COMPACT, FeatureRow, HIDDEN, Head, Model, Profile, Readout, Row, Rows};
#[cfg(any(test, feature = "training"))]
use crate::EvaluatorId;
use anyhow::{Result, ensure};

#[cfg(any(test, feature = "training"))]
mod filter;

// Each pawn uses both distance rows with the same passed flag and king
// distances. Keep the original rows for any model whose sum would overflow.
fn cache_pawn_distances<const W: usize>(table: &mut [FeatureRow<W>], start: usize) -> bool {
    let (weights, cache) = table.split_at_mut(start);
    for (bucket, rows) in cache.chunks_exact_mut(128).enumerate() {
        let rank = 1 + bucket / 4;
        let edge = bucket % 4;
        for (offset, row) in rows.iter_mut().enumerate() {
            let a = &weights[PAWN_RANK_DISTANCE.row(rank * 128 + offset)];
            let b = &weights[PAWN_FILE_DISTANCE.row(edge * 128 + offset)];
            for ((dst, &x), &y) in row.0.iter_mut().zip(&a.0).zip(&b.0) {
                let Some(sum) = x.checked_add(y) else {
                    return false;
                };
                *dst = sum;
            }
        }
    }
    true
}

impl Profile {
    // Checkpoints use the original feature IDs so a full model can seed a
    // specialist. Skip impossible contact and piece-square rows.
    pub(super) fn row_ids(self) -> impl Iterator<Item = usize> {
        let mask = self.roles();
        let mut spans = Vec::new();
        if mask == ALL {
            spans.push(0..self.full_rows());
        } else {
            spans.push(0..CONTACTS.start);
            let mut start = CONTACTS.start;
            for target in 0..12 {
                for (attacker, len) in LINK_COUNTS.into_iter().enumerate() {
                    if mask & (1 << (target % 6)) != 0 && mask & (1 << attacker) != 0 {
                        spans.push(start..start + len);
                    }
                    start += len;
                }
            }
            for bucket in 0..24 {
                for role in 0..5 {
                    if mask & (1 << role) != 0 {
                        let start = KING_PIECE_SQUARE.row((bucket * 5 + role) * 64);
                        spans.push(start..start + 64);
                    }
                }
            }
            spans.push(KING_PIECE_SQUARE.end..self.full_rows());
        }
        spans.into_iter().flatten()
    }

    // A profile omits whole attacker blocks. Within each retained block the
    // same permutation applies, regardless of the preceding omitted blocks.
    fn slots(self) -> impl Iterator<Item = (usize, usize)> {
        self.row_ids().enumerate().map(move |(slot, id)| {
            if !matches!(self, Self::Pawns | Self::RookPawns)
                && (PAWN_STATE.start..PAWN_STATE.end).contains(&id)
            {
                let i = id - PAWN_STATE.start;
                (id, pawn_state(i / 64, i % 64))
            } else if self.has_links() && (CONTACTS.start..CONTACTS.end).contains(&id) {
                let link = (id - CONTACTS.start) % LINKS;
                (id, slot + usize::from(CHECKPOINT_LINKS[link]) - link)
            } else {
                (id, slot)
            }
        })
    }

    // Both sides have equal non-pawn material. Cache its contribution for
    // each possible pair of pawn counts, keeping the original rows for training.
    fn cache_duels<const W: usize>(self, table: &[FeatureRow<W>]) -> Box<[Row<W>]> {
        use super::layout::*;
        let Some(pieces) = self.cached_pieces() else {
            return Box::default();
        };
        let mut cache = Vec::with_capacity(81);
        for us in 0..=8 {
            for them in 0..=8 {
                let gap = us as i32 - them as i32;
                let mut sum = Row([0; W]);
                let mut add = |i: usize| {
                    for (x, w) in sum.0.iter_mut().zip(table[i].0) {
                        *x += i16::from(w);
                    }
                };
                for index in material_rows(us, them, pieces, pieces, gap) {
                    add(index);
                }
                if self == Self::Rooks {
                    add(BISHOPS.row(0));
                    add(SAFE_MINOR_MOVES.row(0));
                }
                if self == Self::Minors {
                    add(SAFE_ROOK_MOVES.row(0));
                }
                cache.push(sum);
            }
        }
        cache.into_boxed_slice()
    }

    fn header<const W: usize>(self, units: usize) -> [u8; 8] {
        let kind = match self {
            Self::Pawns => b'P',
            Self::RookPawns => b'D',
            Self::Opening => b'O',
            Self::Minors => b'M',
            Self::TwoEach | Self::ThreeEach | Self::Queenless => b'E',
            Self::Rooks => b'R',
            _ => b'A',
        };
        [
            b'A',
            b'C',
            b'T',
            b'4',
            kind,
            W as u8,
            units as u8,
            super::INPUT_SCALE as u8,
        ]
    }
}

impl<const W: usize> Model<W> {
    pub(crate) fn decode(profile: Profile, bytes: &[u8]) -> Result<Self> {
        let units = usize::from(bytes.get(6).copied().unwrap_or(0));
        ensure!(
            matches!(units, COMPACT | HIDDEN) && bytes.starts_with(&profile.header::<W>(units)),
            "incompatible activity weights"
        );
        let bitmap_len = profile.full_rows().div_ceil(8);
        ensure!(bytes.len() >= 8 + bitmap_len, "truncated activity bitmap");
        let (bitmap, data) = bytes[8..].split_at(bitmap_len);
        let count: usize = bitmap.iter().map(|v| v.count_ones() as usize).sum();
        let row_bytes = count * size_of::<FeatureRow<W>>();
        let fixed_bytes = row_bytes + (2 + 2 * units) * size_of::<[i16; W]>();
        let size = fixed_bytes + 4 * (2 * units + 3);
        ensure!(data.len() == size, "incorrect activity weights length");
        let (fixed, floats) = data.split_at(fixed_bytes);
        let (rows, fixed) = fixed.split_at(row_bytes);
        let mut rows = rows.chunks_exact(size_of::<FeatureRow<W>>());
        let cache = !cfg!(feature = "training")
            && matches!(
                profile,
                Profile::Queenless
                    | Profile::TwoEach
                    | Profile::ThreeEach
                    | Profile::Minors
                    | Profile::Rooks
            );
        let mut table = Rows::zeroed(profile.rows() + if cache { PAWN_DISTANCE_ROWS } else { 0 })?;
        let mut slots = profile.slots().peekable();
        for i in 0..profile.full_rows() {
            let present = bitmap[i / 8] & (1 << (i % 8)) != 0;
            let row = present.then(|| rows.next().unwrap());
            let slot = slots.next_if(|&(id, _)| id == i);
            if let (Some(bytes), Some((_, index))) = (row, slot) {
                table[index] = bytemuck::pod_read_unaligned(bytes);
            }
        }
        ensure!(
            rows.len() == 0 && slots.next().is_none(),
            "invalid activity layout"
        );
        if cache && !cache_pawn_distances(&mut table, profile.rows()) {
            table = Rows::from_rows(table[..profile.rows()].iter().copied())?;
        }
        let material = profile.cache_duels(&table);
        let mut fixed = fixed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| i16::from_le_bytes(v));
        let mut row = || Row(std::array::from_fn(|_| fixed.next().unwrap()));
        let bias = row();
        let cross = row();
        let mut floats = floats
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v));
        ensure!(
            floats.clone().all(f32::is_finite),
            "non-finite activity weights"
        );
        let mut read = || floats.next().unwrap();
        fn head<const W: usize, const H: usize>(
            fixed: &mut impl Iterator<Item = i16>,
            read: &mut impl FnMut() -> f32,
        ) -> Box<Head<W, H>> {
            Box::new(Head {
                weights: std::array::from_fn(|_| {
                    std::array::from_fn(|_| std::array::from_fn(|_| fixed.next().unwrap()))
                }),
                bias: std::array::from_fn(|_| read()),
                output: std::array::from_fn(|_| read()),
            })
        }
        let head = if units == COMPACT {
            Readout::Compact(head(&mut fixed, &mut read))
        } else {
            Readout::Full(head(&mut fixed, &mut read))
        };
        Ok(Self {
            profile,
            table,
            material,
            bias,
            cross,
            head,
            offset: read(),
            base: [read(), read()],
        })
    }

    #[cfg(any(test, feature = "training"))]
    pub(crate) fn encode(&self) -> Vec<u8> {
        self.encode_for(None)
    }

    #[cfg(any(test, feature = "training"))]
    pub(super) fn encode_for(&self, route: Option<EvaluatorId>) -> Vec<u8> {
        match &self.head {
            Readout::Full(head) => self.encode_head(head, route),
            Readout::Compact(head) => self.encode_head(head, route),
        }
    }

    #[cfg(any(test, feature = "training"))]
    fn encode_head<const H: usize>(
        &self,
        head: &Head<W, H>,
        route: Option<EvaluatorId>,
    ) -> Vec<u8> {
        let mut bytes = self.profile.header::<W>(H).to_vec();
        bytes.resize(8 + self.profile.full_rows().div_ceil(8), 0);
        let keep = filter::checkpoint_rows(self.profile, route);
        for (id, slot) in self.profile.slots().take(self.table.len()) {
            if !keep[id] {
                continue;
            }
            let row = &self.table[slot];
            if row.0 == [0; W] {
                continue;
            }
            bytes[8 + id / 8] |= 1 << (id % 8);
            bytes.extend_from_slice(bytemuck::bytes_of(row));
        }
        for row in [&self.bias, &self.cross] {
            bytes.extend(row.0.into_iter().flat_map(i16::to_le_bytes));
        }
        let hidden = head.weights.as_flattened().as_flattened();
        bytes.extend(hidden.iter().flat_map(|v| v.to_le_bytes()));
        for vector in [&head.bias[..], &head.output, &[self.offset], &self.base] {
            bytes.extend(vector.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activity::{Activity, WIDTH};

    #[test]
    fn pawn_distance_sums_must_fit_without_clipping() {
        let profile = Profile::Queenless;
        let mut model = Activity::new(profile);
        model.table = Rows::zeroed(profile.rows()).unwrap();
        for (x, y) in [(127, 1), (-128, -1)] {
            model.table[PAWN_RANK_DISTANCE.row(128)].0[0] = x;
            model.table[PAWN_FILE_DISTANCE.row(0)].0[0] = y;
            let bytes = model.encode();
            let loaded = Activity::decode(profile, &bytes).unwrap();
            assert_eq!(loaded.table.len(), profile.rows());
            assert_eq!(loaded.encode(), bytes);
        }
    }

    #[test]
    fn round_trips_learned_coefficients() {
        let profile = Profile::Queenless;
        let mut model = Activity::new(profile);
        model.base = [0.82, 0.43];
        let mut bytes = model.encode();
        assert_eq!(Activity::decode(profile, &bytes).unwrap().base, model.base);
        bytes.truncate(bytes.len() - 8);
        assert!(Activity::decode(profile, &bytes).is_err());
    }

    #[test]
    fn specialist_loads_contacts_in_checkpoint_order() {
        use crate::activity::layout::LINK_INDEX;
        use shakmaty::Square;

        // In the file, a rook on a1 reaches b1 through h1 before a2.
        let rook = LINK_COUNTS[..3].iter().sum::<usize>();
        let id = CONTACTS.row(rook + 7);
        let mut bytes = Activity::new(Profile::Attack).encode();
        bytes[8 + id / 8] |= 1 << (id % 8);
        let start = 8 + Profile::Attack.full_rows().div_ceil(8);
        bytes.splice(start..start, [1; size_of::<FeatureRow>()]);

        // A queen-and-rook model has no knight or bishop rows.
        let model = Activity::decode(Profile::QueenRook, &bytes).unwrap();
        let link = LINK_INDEX[3][Square::A1 as usize][Square::A2 as usize];
        let slot = CONTACTS.row(usize::from(link) - LINK_COUNTS[1] - LINK_COUNTS[2]);
        assert_eq!(model.table[slot].0, [1; WIDTH]);
        assert_eq!(model.encode(), bytes);
    }

    #[test]
    fn each_profile_maps_checkpoint_rows_to_distinct_slots() {
        use Profile::*;
        for profile in [
            Pawns, RookPawns, Opening, Attack, NoQueen, Queens, QueenRook, QueenMinor, RookBishop,
            RookKnight, Queenless, Minors, TwoEach, ThreeEach, Rooks,
        ] {
            let mut used = vec![false; profile.rows()];
            for (id, slot) in profile.slots() {
                if cfg!(feature = "training") && profile.roles() == ALL {
                    assert_eq!(id, slot);
                }
                assert!(!used[slot], "{profile:?} duplicate slot {slot}");
                used[slot] = true;
            }
            assert!(used.into_iter().all(|b| b));
        }
    }

    #[test]
    fn only_nonzero_rows_are_written() {
        let profile = Profile::Attack;
        let mut model = Activity::new(profile);
        let empty = model.encode().len();
        model.table = Rows::zeroed(profile.rows()).unwrap();
        let ids = [0, CONTACTS.start, CONTACTS.end - 1, KING_PIECE_SQUARE.start];
        for (id, value) in ids.into_iter().zip([1, -1, i8::MIN, i8::MAX]) {
            model.table[id].0[0] = value;
        }
        let bytes = model.encode();
        assert_eq!(bytes.len(), empty + 4 * size_of::<FeatureRow>());
        assert_eq!(Activity::decode(profile, &bytes).unwrap().encode(), bytes);
        for child in [Profile::Queens, Profile::RookBishop, Profile::RookKnight] {
            let specialized = Activity::decode(child, &bytes).unwrap();
            assert_eq!(specialized.table.len(), child.rows());
            assert_eq!(specialized.encode(), bytes);
        }
    }

    #[test]
    fn rejects_corrupt_or_mismatched_weights() {
        let mut bytes = Activity::new(Profile::Attack).encode();
        bytes[8] = 1;
        assert!(Activity::decode(Profile::Attack, &bytes).is_err());
        bytes[8] = 0;
        assert_eq!(
            Activity::decode(Profile::Attack, &bytes).unwrap().encode(),
            bytes
        );
        assert!(Activity::decode(Profile::Queenless, &bytes).is_err());
        for i in 0..8 {
            bytes[i] ^= 1;
            assert!(Activity::decode(Profile::Attack, &bytes).is_err());
            bytes[i] ^= 1;
        }
        let end = bytes.len() - 4;
        bytes[end..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Activity::decode(Profile::Attack, &bytes).is_err());
        bytes.pop();
        assert!(Activity::decode(Profile::Attack, &bytes).is_err());
    }
}
