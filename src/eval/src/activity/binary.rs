//! Little-endian quantized tables followed by the floating-point readout.
//! Change the version when changing feature order, scales or activations.
use super::{Activity, HIDDEN, INITIAL_BASE, Profile, Row, WIDTH};
use anyhow::{Result, ensure};

impl Profile {
    fn header(self, base_terms: u8) -> [u8; 8] {
        let (version, kind) = match self {
            Self::Attack => (b'2', b'A'),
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
    pub(crate) fn decode(
        profile: Profile,
        #[cfg(any(test, feature = "runtime-weights", target_endian = "big"))] bytes: &[u8],
        #[cfg(not(any(test, feature = "runtime-weights", target_endian = "big")))]
        bytes: &'static [u8],
    ) -> Result<Self> {
        // Older checkpoints used fixed material and capture coefficients.
        let legacy = bytes.starts_with(&profile.header(0));
        let header = profile.header(2);
        ensure!(
            legacy || bytes.starts_with(&header),
            "incompatible activity weights"
        );
        let words = WIDTH * (profile.rows() + 2 + HIDDEN * 2);
        let size = header.len() + 2 * words + 4 * (2 * HIDDEN + 1 + if legacy { 0 } else { 2 });
        ensure!(
            bytes.len() == size,
            "expected {size} bytes, got {}",
            bytes.len()
        );
        let (fixed, floats) = bytes[header.len()..].split_at(2 * words);
        let (rows, fixed) = fixed.split_at(profile.rows() * size_of::<Row>());
        #[cfg(not(any(test, feature = "runtime-weights", target_endian = "big")))]
        let table = bytemuck::try_cast_slice(rows)
            .map_err(|_| anyhow::anyhow!("unaligned embedded activity table"))?;
        #[cfg(any(test, feature = "runtime-weights", target_endian = "big"))]
        let table = rows
            .chunks_exact(size_of::<Row>())
            .map(|bytes| {
                let row = bytemuck::pod_read_unaligned::<Row>(bytes);
                Row(row.0.map(i16::from_le))
            })
            .collect();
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
        let base: &[f32] = if self.base == INITIAL_BASE {
            &[]
        } else {
            &self.base
        };
        let mut bytes = self.profile.header(base.len() as u8).to_vec();
        #[cfg(target_endian = "little")]
        bytes.extend_from_slice(bytemuck::cast_slice(&self.table));
        #[cfg(target_endian = "big")]
        for row in &self.table {
            bytes.extend(row.0.into_iter().flat_map(i16::to_le_bytes));
        }
        if self.table.is_empty() {
            bytes.resize(bytes.len() + self.profile.rows() * size_of::<Row>(), 0);
        }
        for row in [&self.bias, &self.cross] {
            bytes.extend(row.0.into_iter().flat_map(i16::to_le_bytes));
        }
        let hidden = self.hidden.as_flattened().as_flattened();
        bytes.extend(hidden.iter().flat_map(|v| v.to_le_bytes()));
        for vector in [&self.hidden_bias[..], &self.output, &[self.offset], base] {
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
        bytes[..8].copy_from_slice(&profile.header(0));
        let original = Activity::decode(profile, &bytes).unwrap();
        assert_eq!(original.base, INITIAL_BASE);
        assert_eq!(original.encode(), bytes);
    }

    #[test]
    fn rejects_corrupt_or_mismatched_weights() {
        let mut bytes = Profile::Attack.header(2).to_vec();
        let words = WIDTH * (Profile::Attack.rows() + 2 + HIDDEN * 2);
        bytes.resize(bytes.len() + words * 2 + 4 * (2 * HIDDEN + 3), 0);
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
