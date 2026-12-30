//! Filesystem policy shared by all trainable evaluators.
use crate::EvaluatorId;
use anyhow::{Context, Result};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

impl EvaluatorId {
    pub fn weight_path(self) -> PathBuf {
        Path::new("weights").join(format!("{}.bin", self.name()))
    }
}

// Each evaluator supplies only its own encode and decode functions.
macro_rules! weight_io {
    () => {
        fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
            *self = $crate::persistence::load(path, Self::decode)?;
            Ok(())
        }

        fn save(&self, path: &std::path::Path) -> anyhow::Result<()> {
            $crate::persistence::save(&self.encode(), path)
        }
    };
}
pub(super) use weight_io;

pub(super) fn load<T>(path: &Path, decode: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode(&bytes).with_context(|| format!("decoding {}", path.display()))
}

pub(super) fn save(bytes: &[u8], path: &Path) -> Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut temp = NamedTempFile::new_in(dir)?;
    temp.write_all(bytes)?;
    temp.persist(path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Evaluator,
        activity::{Activity, Profile},
        pawns::Pawns,
        rook_minor::RookMinor,
    };

    #[test]
    fn initializes_nested_paths_and_replaces_files_without_leaving_temps() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("endgame/model.bin");
        let first = Activity::new(Profile::Attack);
        first.save(&path).unwrap();
        assert_eq!(fs::read(&path).unwrap(), first.encode());

        let next = Pawns::default();
        next.save(&path).unwrap();
        assert_eq!(fs::read(&path).unwrap(), next.encode());
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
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
