use super::*;

impl<const N: usize, const TREES: usize> Ensemble<N, TREES> {
    pub(crate) fn decode(tag: &[u8; 4], bytes: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes.starts_with(tag) && bytes.len() == 4 + BINS * 2 + TREES * (DEPTH + LEAVES) * 2,
            "invalid tree weights"
        );
        let mut words = bytes[4..].as_chunks::<2>().0.iter().copied();
        let mut model = Self {
            curve: std::array::from_fn(|_| i16::from_le_bytes(words.next().unwrap())),
            ..Self::default()
        };
        for tree in &mut model.trees {
            for (feature, cut) in &mut tree.splits {
                let [i, t] = words.next().unwrap();
                anyhow::ensure!((i as usize) < N, "invalid tree feature");
                *feature = i;
                *cut = t as i8;
            }
            tree.values = std::array::from_fn(|_| i16::from_le_bytes(words.next().unwrap()));
        }
        model.pack_splits();
        Ok(model)
    }

    #[cfg(any(test, feature = "training"))]
    pub(crate) fn encode(&self, tag: &[u8; 4]) -> Vec<u8> {
        let mut bytes = tag.to_vec();
        bytes.extend(self.curve.iter().flat_map(|v| v.to_le_bytes()));
        for tree in &self.trees {
            bytes.extend(tree.splits.iter().flat_map(|&(f, t)| [f, t as u8]));
            bytes.extend(tree.values.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_format_invalid_indices_and_truncated_weights() {
        type Model = Ensemble<3, 2>;
        let mut bytes = Model::default().encode(b"TEST");
        assert!(Model::decode(b"TEST", &bytes).is_ok());
        assert!(Model::decode(b"NEXT", &bytes).is_err());
        assert!(Model::decode(b"TEST", &bytes[..bytes.len() - 1]).is_err());
        bytes[4 + 2 * BINS] = 3;
        assert!(Model::decode(b"TEST", &bytes).is_err());
    }
}
