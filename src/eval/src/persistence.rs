//! Filesystem policy shared by all trainable evaluators.
use crate::EvaluatorId;
#[cfg(feature = "training")]
use anyhow::Result;
use std::path::{Path, PathBuf};
#[cfg(feature = "training")]
use {
    std::{fs, io::Write},
    tempfile::NamedTempFile,
};

impl EvaluatorId {
    pub fn weight_path(self, directory: &Path) -> PathBuf {
        directory.join(format!("{}.bin", self.name()))
    }
}

// Each evaluator supplies only its own encode and decode functions.
macro_rules! weight_io {
    () => {
        fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
            let payload = $crate::packed::unpack(bytes)?;
            *self = Self::decode(&payload)?;
            Ok(())
        }

        #[cfg(feature = "training")]
        fn prepare(
            &self,
            path: &std::path::Path,
            _route: Option<crate::EvaluatorId>,
        ) -> anyhow::Result<$crate::Checkpoint> {
            $crate::Checkpoint::prepare(&self.encode(), path)
        }
    };
}
pub(super) use weight_io;

#[cfg(feature = "training")]
pub struct Checkpoint {
    temp: NamedTempFile,
    hash: blake3::Hash,
    path: PathBuf,
}

#[cfg(feature = "training")]
impl Checkpoint {
    pub(crate) fn prepare(bytes: &[u8], path: &Path) -> Result<Self> {
        let dir = path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(dir)?;
        let mut temp = NamedTempFile::new_in(dir)?;
        let mut compressor = zstd::bulk::Compressor::new(3)?;
        compressor.include_checksum(true)?;
        let packed = compressor.compress(bytes)?;
        temp.write_all(&packed)?;
        Ok(Self {
            temp,
            hash: blake3::hash(&packed),
            path: path.to_owned(),
        })
    }

    // Publish the binary last so a visible checkpoint always has its history.
    pub fn publish(self, mut artifact: crate::Artifact) -> Result<crate::TrainingMetadata> {
        artifact.hash = self.hash.to_hex().to_string();
        let summary = artifact.training()?;
        let sidecar = self.path.with_extension("toml");
        let mut file = NamedTempFile::new_in(self.path.parent().unwrap())?;
        file.write_all(toml::to_string(&artifact)?.as_bytes())?;
        file.persist_noclobber(&sidecar)?;
        if let Err(err) = self.temp.persist_noclobber(self.path) {
            fs::remove_file(sidecar)?;
            return Err(err.into());
        }
        Ok(summary)
    }
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;
    use crate::{
        Evaluator,
        activity::{Activity, Narrow, Profile},
        rook_minor::RookMinor,
    };

    const META: crate::TrainingMetadata = crate::TrainingMetadata {
        warm: false,
        positions: 200,
        elapsed_ns: 123456789,
    };

    fn artifact() -> crate::Artifact {
        let step = crate::TrainingStep {
            data: crate::TrainingData {
                source: "test".into(),
                samples_blake3: blake3::hash(b"test").to_string(),
                group_positions: None,
                selection: Default::default(),
            },
            parameters: Default::default(),
        };
        crate::Artifact::fit(
            None,
            EvaluatorId::KRvKB,
            step,
            META.positions,
            META.elapsed_ns,
        )
    }

    #[test]
    fn creates_nested_paths_and_refuses_replacements_without_leaving_temps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("endgame/model.bin");
        let first = Activity::new(Profile::Attack);
        first
            .prepare(&path, None)
            .unwrap()
            .publish(artifact())
            .unwrap();
        let original = fs::read(&path).unwrap();
        assert!(original.len() < first.encode().len());
        assert_eq!(
            crate::uncompressed_weight_bytes(&original).unwrap(),
            first.encode().len() as u64
        );
        assert!(crate::uncompressed_weight_bytes(&original[..3]).is_err());
        assert_eq!(crate::packed::unpack(&original).unwrap(), first.encode());

        let next = Narrow::new(Profile::Pawns);
        assert!(
            next.prepare(&path, None)
                .unwrap()
                .publish(artifact())
                .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 2);
    }

    #[test]
    fn refuses_orphaned_files_without_destroying_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        let meta = path.with_extension("toml");
        for (present, missing) in [(&path, &meta), (&meta, &path)] {
            fs::write(present, b"keep").unwrap();
            assert!(
                Checkpoint::prepare(b"new", &path)
                    .unwrap()
                    .publish(artifact())
                    .is_err()
            );
            assert_eq!(fs::read(present).unwrap(), b"keep");
            assert!(!missing.exists());
            fs::remove_file(present).unwrap();
        }
    }

    #[test]
    fn concurrent_saves_publish_only_one_complete_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        let results = std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                Checkpoint::prepare(b"first", &path)
                    .unwrap()
                    .publish(artifact())
            });
            let b = scope.spawn(|| {
                Checkpoint::prepare(b"second", &path)
                    .unwrap()
                    .publish(artifact())
            });
            (a.join().unwrap().is_ok(), b.join().unwrap().is_ok())
        });
        assert_ne!(results.0, results.1);
        crate::Artifact::read(&path, &fs::read(&path).unwrap()).unwrap();
        let winner: &[u8] = if results.0 { b"first" } else { b"second" };
        assert_eq!(
            crate::packed::unpack(&fs::read(path).unwrap()).unwrap(),
            winner
        );
    }

    #[test]
    fn standalone_checkpoint_checks_integrity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rook.bin");
        let mut model = RookMinor::default();
        let raw = model.encode();
        model
            .prepare(&path, None)
            .unwrap()
            .publish(artifact())
            .unwrap();
        let mut packed = fs::read(&path).unwrap();
        assert_eq!(
            crate::Artifact::read(&path, &packed)
                .unwrap()
                .training()
                .unwrap(),
            META
        );
        assert!(crate::Artifact::read(&path, &packed[..20]).is_err());
        assert!(model.load_bytes(&packed[4..]).is_err());
        model.load_bytes(&packed).unwrap();
        assert_eq!(model.encode(), raw);

        // The last four bytes of the frame contain the checksum.
        *packed.last_mut().unwrap() ^= 1;
        assert!(model.load_bytes(&packed).is_err());
        assert!(model.load_bytes(&packed[..packed.len() - 1]).is_err());
        assert_eq!(model.encode(), raw);
    }

    #[test]
    fn malformed_weights_leave_the_existing_model_intact() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("invalid.bin");
        fs::write(&path, b"RVM1").unwrap();
        let mut model = RookMinor::default();
        let before = model.encode();
        assert!(model.load(&path).is_err());
        assert_eq!(model.encode(), before);
    }
}
