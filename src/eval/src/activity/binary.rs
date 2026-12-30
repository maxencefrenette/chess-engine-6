//! Little-endian quantized tables followed by the floating-point readout.
//! Change the version when changing feature order, scales or activations.
use super::layout::{ALL, CONTACTS, LINK_COUNTS};
use super::{Activity, HIDDEN, INITIAL_BASE, Profile, Row, WIDTH};
use anyhow::{Result, ensure};

impl Profile {
    // Checkpoints use the original feature IDs so a full model can seed a
    // specialist. Only keep contacts whose target and attacker can occur.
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
            spans.push(CONTACTS.end..self.full_rows());
        }
        spans.into_iter().flatten()
    }

    fn sparse_header(self) -> [u8; 8] {
        let mut header = self.header(2);
        header[3] = b'3';
        header
    }

    fn header(self, base_terms: u8) -> [u8; 8] {
        let (version, kind) = match self {
            Self::Attack | Self::Queens | Self::RookBishop | Self::RookKnight => (b'2', b'A'),
            Self::Queenless => (b'1', b'E'),
            Self::Rooks => (b'1', b'R'),
        };
        [
            b'A',
            b'C',
            b'T',
            version,
            kind,
            WIDTH as u8,
            HIDDEN as u8,
            base_terms,
        ]
    }
}

impl Activity {
    pub(crate) fn decode(profile: Profile, bytes: &[u8]) -> Result<Self> {
        // Older checkpoints used fixed material and capture coefficients.
        let legacy = bytes.starts_with(&profile.header(0));
        let sparse = bytes.starts_with(&profile.sparse_header());
        ensure!(
            legacy || sparse || bytes.starts_with(&profile.header(2)),
            "incompatible activity weights"
        );
        let bitmap_len = if sparse {
            profile.full_rows().div_ceil(8)
        } else {
            0
        };
        ensure!(bytes.len() >= 8 + bitmap_len, "truncated activity bitmap");
        let (bitmap, data) = bytes[8..].split_at(bitmap_len);
        let count = if sparse {
            bitmap.iter().map(|v| v.count_ones() as usize).sum()
        } else {
            profile.full_rows()
        };
        let words = WIDTH * (count + 2 + HIDDEN * 2);
        let size = 2 * words + 4 * (2 * HIDDEN + 1 + if legacy { 0 } else { 2 });
        ensure!(data.len() == size, "incorrect activity weights length");
        let (fixed, floats) = data.split_at(2 * words);
        let (rows, fixed) = fixed.split_at(count * size_of::<Row>());
        let mut rows = rows.chunks_exact(size_of::<Row>());
        let mut table = Vec::with_capacity(profile.rows());
        let mut ids = profile.row_ids().peekable();
        for i in 0..profile.full_rows() {
            let present = !sparse || bitmap[i / 8] & (1 << (i % 8)) != 0;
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
            base: if legacy {
                INITIAL_BASE
            } else {
                [read(), read()]
            },
        })
    }

    #[cfg(any(test, feature = "training"))]
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut bytes = self.profile.sparse_header().to_vec();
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
    fn warm_start_reads_old_coefficients_and_round_trips_learned_ones() {
        let profile = Profile::Queenless;
        let mut model = Activity::new(profile);
        model.base = [0.82, 0.43];
        let mut bytes = model.encode();
        assert_eq!(Activity::decode(profile, &bytes).unwrap().base, model.base);
        bytes.truncate(bytes.len() - 8);
        assert!(Activity::decode(profile, &bytes).is_err());
        bytes = profile.header(0).to_vec();
        bytes.resize(
            8 + 2 * WIDTH * (profile.rows() + 2 + 2 * HIDDEN) + 4 * (2 * HIDDEN + 1),
            0,
        );
        let original = Activity::decode(profile, &bytes).unwrap();
        assert_eq!(original.base, INITIAL_BASE);
        assert_eq!(original.encode(), Activity::new(profile).encode());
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
