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
            *self = Self::decode(&$crate::packed::unpack(bytes)?)?;
            Ok(())
        }

        #[cfg(feature = "training")]
        fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
            $crate::persistence::save(&self.encode(), path)
        }
    };
}
pub(super) use weight_io;

#[cfg(feature = "training")]
pub(super) fn save(bytes: &[u8], path: &Path) -> Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut temp = NamedTempFile::new_in(dir)?;
    let mut compressor = zstd::bulk::Compressor::new(3)?;
    compressor.include_checksum(true)?;
    temp.write_all(&compressor.compress(bytes)?)?;
    temp.persist_noclobber(path)?;
    Ok(())
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;
    use crate::{
        Evaluator,
        activity::{Activity, Profile},
        pawns::Pawns,
        rook_minor::RookMinor,
    };

    #[test]
    fn creates_nested_paths_and_refuses_replacements_without_leaving_temps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("endgame/model.bin");
        let first = Activity::new(Profile::Attack);
        first.save(&path).unwrap();
        let original = fs::read(&path).unwrap();
        assert!(original.len() < first.encode().len());
        assert_eq!(crate::packed::unpack(&original).unwrap(), first.encode());

        let next = Pawns::default();
        assert!(next.save(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn concurrent_saves_publish_only_one_complete_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.bin");
        let results = std::thread::scope(|scope| {
            let a = scope.spawn(|| save(b"first", &path));
            let b = scope.spawn(|| save(b"second", &path));
            (a.join().unwrap().is_ok(), b.join().unwrap().is_ok())
        });
        assert_ne!(results.0, results.1);
        let winner: &[u8] = if results.0 { b"first" } else { b"second" };
        assert_eq!(
            crate::packed::unpack(&fs::read(path).unwrap()).unwrap(),
            winner
        );
    }

    #[test]
    fn standalone_checkpoint_accepts_legacy_bytes_and_checks_integrity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rook.bin");
        let mut model = RookMinor::default();
        let raw = model.encode();
        model.load_bytes(&raw).unwrap();
        model.save(&path).unwrap();
        let mut packed = fs::read(path).unwrap();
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
