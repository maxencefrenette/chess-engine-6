//! Little-endian quantized tables followed by the floating-point readout.
//! Change the version when changing feature order, scales or activations.
use super::layout::{ALL, CONTACTS, KING_PIECE_SQUARE, LINK_COUNTS};
use super::{Activity, HIDDEN, Profile, Row, WIDTH};
use anyhow::{Result, ensure};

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

    // Both sides have equal non-pawn material. Cache its contribution for
    // each possible pair of pawn counts, keeping the original rows for training.
    fn cache_duels(self, table: &mut Vec<Row>) {
        use super::layout::*;
        let Some(pieces) = self.cached_pieces() else {
            return;
        };
        for us in 0..=8 {
            for them in 0..=8 {
                let gap = us as i32 - them as i32;
                let mut sum = Row([0; WIDTH]);
                let mut add = |i: usize| {
                    for (x, w) in sum.0.iter_mut().zip(table[i].0) {
                        *x = x.saturating_add(w);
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
                table.push(sum);
            }
        }
    }

    fn header(self) -> [u8; 8] {
        let kind = match self {
            Self::Minors | Self::TwoEach | Self::ThreeEach | Self::Queenless => b'E',
            Self::Rooks => b'R',
            _ => b'A',
        };
        [b'A', b'C', b'T', b'3', kind, WIDTH as u8, HIDDEN as u8, 2]
    }
}

impl Activity {
    pub(crate) fn decode(profile: Profile, bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.starts_with(&profile.header()),
            "incompatible activity weights"
        );
        let bitmap_len = profile.full_rows().div_ceil(8);
        ensure!(bytes.len() >= 8 + bitmap_len, "truncated activity bitmap");
        let (bitmap, data) = bytes[8..].split_at(bitmap_len);
        let count: usize = bitmap.iter().map(|v| v.count_ones() as usize).sum();
        let words = WIDTH * (count + 2 + HIDDEN * 2);
        let size = 2 * words + 4 * (2 * HIDDEN + 3);
        ensure!(data.len() == size, "incorrect activity weights length");
        let (fixed, floats) = data.split_at(2 * words);
        let (rows, fixed) = fixed.split_at(count * size_of::<Row>());
        let mut rows = rows.chunks_exact(size_of::<Row>());
        let mut table = Vec::with_capacity(profile.table_len());
        let mut ids = profile.row_ids().peekable();
        for i in 0..profile.full_rows() {
            let present = bitmap[i / 8] & (1 << (i % 8)) != 0;
            let row = present.then(|| rows.next().unwrap());
            if ids.next_if_eq(&i).is_some() {
                table.push(match row {
                    Some(bytes) => Row(bytemuck::pod_read_unaligned::<Row>(bytes)
                        .0
                        .map(i16::from_le)),
                    None => Row([0; WIDTH]),
                });
            }
        }
        ensure!(
            rows.len() == 0 && table.len() == profile.rows(),
            "invalid activity layout"
        );
        profile.cache_duels(&mut table);
        debug_assert_eq!(table.len(), profile.table_len());
        let table = table.into_boxed_slice();
        let mut fixed = fixed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| i16::from_le_bytes(v));
        let mut row = || Row(std::array::from_fn(|_| fixed.next().unwrap()));
        let bias = row();
        let cross = row();
        let hidden = std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| fixed.next().unwrap()))
        });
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
        Ok(Self {
            profile,
            table,
            bias,
            cross,
            hidden,
            hidden_bias: std::array::from_fn(|_| read()),
            output: std::array::from_fn(|_| read()),
            offset: read(),
            base: [read(), read()],
        })
    }

    #[cfg(any(test, feature = "training"))]
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut bytes = self.profile.header().to_vec();
        bytes.resize(8 + self.profile.full_rows().div_ceil(8), 0);
        for (id, row) in self.profile.row_ids().zip(&self.table) {
            if row.0 == [0; WIDTH] {
                continue;
            }
            bytes[8 + id / 8] |= 1 << (id % 8);
            #[cfg(target_endian = "little")]
            bytes.extend_from_slice(bytemuck::bytes_of(row));
            #[cfg(target_endian = "big")]
            bytes.extend(row.0.into_iter().flat_map(i16::to_le_bytes));
        }
        for row in [&self.bias, &self.cross] {
            bytes.extend(row.0.into_iter().flat_map(i16::to_le_bytes));
        }
        let hidden = self.hidden.as_flattened().as_flattened();
        bytes.extend(hidden.iter().flat_map(|v| v.to_le_bytes()));
        for vector in [
            &self.hidden_bias[..],
            &self.output,
            &[self.offset],
            &self.base,
        ] {
            bytes.extend(vector.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn only_nonzero_rows_are_written() {
        let profile = Profile::Attack;
        let mut model = Activity::new(profile);
        let empty = model.encode().len();
        model.table = vec![Row([0; WIDTH]); profile.rows()].into();
        for id in [0, CONTACTS.start, CONTACTS.end - 1, profile.rows() - 1] {
            model.table[id].0[0] = id as i16 + 1;
        }
        let bytes = model.encode();
        assert_eq!(bytes.len(), empty + 4 * size_of::<Row>());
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
