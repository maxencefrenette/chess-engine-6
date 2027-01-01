use anyhow::Result;
use chess_match::digest;
use std::path::Path;

pub mod generate;

pub fn weights_hash(dir: &Path) -> Result<String> {
    let mut hash = blake3::Hasher::new();
    for id in chess_eval::EvaluatorId::trainable() {
        hash.update(id.name().as_bytes());
        hash.update(digest(&id.weight_path(dir))?.as_bytes());
    }
    Ok(hash.finalize().to_hex().to_string())
}
