//! Filesystem policy shared by all trainable evaluators.
use crate::EvaluatorId;
#[cfg(feature = "training")]
use anyhow::Result;
use std::path::{Path, PathBuf};
#[cfg(feature = "training")]
use {
    std::{
        fs,
        io::{Seek, Write},
    },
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
        fn load_bytes(&mut self, bytes: &[u8]) -> anyhow::Result<$crate::TrainingMetadata> {
            let (metadata, payload) = $crate::packed::unpack(bytes)?;
            *self = Self::decode(&payload)?;
            Ok(metadata)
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
        temp.write_all(&[0; crate::packed::HEADER])?;
        temp.write_all(&compressor.compress(bytes)?)?;
        Ok(Self {
            temp,
            path: path.to_owned(),
        })
    }

    // The wall time is known only after all workers have written their weights.
    pub fn publish(mut self, metadata: crate::TrainingMetadata) -> Result<()> {
        self.temp.rewind()?;
        self.temp.write_all(&metadata.encode())?;
        self.temp.persist_noclobber(self.path)?;
        Ok(())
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
        warm: true,
        positions: 200,
        elapsed_ns: 123456789,
    };

    #[test]
    fn creates_nested_paths_and_refuses_replacements_without_leaving_temps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("endgame/model.bin");
        let first = Activity::new(Profile::Attack);
        first.prepare(&path, None).unwrap().publish(META).unwrap();
        let original = fs::read(&path).unwrap();
        assert!(original.len() < first.encode().len());
        assert_eq!(
            crate::uncompressed_weight_bytes(&original).unwrap(),
            first.encode().len() as u64
        );
        assert!(crate::uncompressed_weight_bytes(&original[..20]).is_err());
        assert_eq!(
            crate::packed::unpack(&original).unwrap(),
            (META, first.encode())
        );

        let next = Narrow::new(Profile::Pawns);
        assert!(next.prepare(&path, None).unwrap().publish(META).is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn concurrent_saves_publish_only_one_complete_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        let results = std::thread::scope(|scope| {
            let a = scope.spawn(|| Checkpoint::prepare(b"first", &path).unwrap().publish(META));
            let b = scope.spawn(|| Checkpoint::prepare(b"second", &path).unwrap().publish(META));
            (a.join().unwrap().is_ok(), b.join().unwrap().is_ok())
        });
        assert_ne!(results.0, results.1);
        let winner: &[u8] = if results.0 { b"first" } else { b"second" };
        assert_eq!(
            crate::packed::unpack(&fs::read(path).unwrap()).unwrap().1,
            winner
        );
    }

    #[test]
    fn standalone_checkpoint_checks_integrity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rook.bin");
        let mut model = RookMinor::default();
        let raw = model.encode();
        model.prepare(&path, None).unwrap().publish(META).unwrap();
        let mut packed = fs::read(path).unwrap();
        assert_eq!(crate::TrainingMetadata::read(&packed).unwrap(), META);
        assert!(crate::TrainingMetadata::read(&packed[..20]).is_err());
        assert!(model.load_bytes(&packed[crate::packed::HEADER..]).is_err());
        assert_eq!(model.load_bytes(&packed).unwrap(), META);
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
