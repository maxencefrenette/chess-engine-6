//! Static evaluation in Stockfish internal units, from the side to move.

mod activity;
#[cfg(feature = "training")]
pub use activity::Pretraining;
#[cfg(feature = "metadata")]
mod artifact;
mod bitboard;
mod draw;
mod endgame;
#[cfg(feature = "experiment")]
pub mod experiment;
mod kpk;
mod orchestrator;
mod packed;
#[cfg(feature = "metadata")]
pub use artifact::{Artifact, TrainingMetadata};
#[cfg(feature = "training")]
pub use artifact::{TrainingData, TrainingStep};
#[cfg(any(test, feature = "runtime-weights"))]
pub use packed::uncompressed_weight_bytes;
#[cfg(feature = "training")]
pub use persistence::Checkpoint;
mod persistence;
mod registry;
mod rook_minor;
#[cfg(feature = "scoring")]
mod sample;
mod see;
mod single_pawn;
#[cfg(feature = "training")]
mod training;
mod trees;
#[cfg(feature = "training")]
pub use training::TrainingConfig;

pub use bitboard::EvalBoard;
#[cfg(feature = "training")]
pub use sample::total_error;
#[cfg(feature = "scoring")]
pub use sample::{Sample, wdl_cross_entropy, win_rate_params};
#[cfg(feature = "frames")]
pub use sample::{boards, samples};

use activity::Activity;
pub use registry::{EvaluatorId, GeneralId, NarrowId, QueenlessId, SinglePawnId};
use std::sync::LazyLock;

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    general: Box<[Activity]>,
    queenless: Box<[Activity]>,
    rvb: rook_minor::RookMinor,
    rvn: rook_minor::RookMinor,
    narrow: Box<[activity::Narrow]>,
    single_pawn: Box<[single_pawn::SinglePawn]>,
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(registry::init);
    &STATE
}

#[cfg(feature = "training")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingLoss {
    pub before: f64,
    pub after: f64,
}

pub trait Evaluator: Send + Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn training_parameters(
        &self,
        _config: &TrainingConfig,
        _positions: usize,
        _distill: bool,
    ) -> anyhow::Result<toml::Table> {
        anyhow::bail!("evaluator has no training recipe")
    }

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &polars_core::prelude::DataFrame,
        limit: i32,
        _config: &TrainingConfig,
    ) -> anyhow::Result<TrainingLoss> {
        let before = total_error(self, samples, limit)?;
        Ok(TrainingLoss {
            before,
            after: before,
        })
    }

    #[cfg(feature = "training")]
    fn distill(
        &mut self,
        _samples: &polars_core::prelude::DataFrame,
        _limit: i32,
    ) -> anyhow::Result<TrainingLoss> {
        anyhow::bail!("distillation requires an activity evaluator")
    }

    #[cfg(any(test, feature = "runtime-weights"))]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        use anyhow::Context;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        self.load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))
    }

    fn load_bytes(&mut self, _bytes: &[u8]) -> anyhow::Result<()> {
        anyhow::bail!("evaluator has no weights")
    }

    /// Restrict a final checkpoint to its route. Pooled pretraining seeds
    /// pass None so all members can still use their original features.
    #[cfg(feature = "training")]
    fn prepare(
        &self,
        _path: &std::path::Path,
        _route: Option<crate::EvaluatorId>,
    ) -> anyhow::Result<Checkpoint> {
        anyhow::bail!("evaluator has no weights")
    }
}

impl EvalState {
    pub fn evaluator(&self, id: EvaluatorId) -> &dyn Evaluator {
        match id {
            EvaluatorId::Queenless(id) => &self.queenless[id as usize],
            EvaluatorId::General(id) => &self.general[id as usize],
            EvaluatorId::KRvKB => &self.rvb,
            EvaluatorId::KRvKN => &self.rvn,
            EvaluatorId::SinglePawn(id) => &self.single_pawn[id as usize],
            EvaluatorId::Narrow(id) => &self.narrow[id as usize],
            EvaluatorId::KRvK => &endgame::LoneMajor::<false>,
            EvaluatorId::KQvK => &endgame::LoneMajor::<true>,
            EvaluatorId::KRvKR => &endgame::MajorDuel::<false>,
            EvaluatorId::KQvKQ => &endgame::MajorDuel::<true>,
            EvaluatorId::KRBvKR => &endgame::MajorPlusMinor::<false, true>,
            EvaluatorId::KRNvKR => &endgame::MajorPlusMinor::<false, false>,
            EvaluatorId::QueenConversion => &endgame::Conversion::<true>,
            EvaluatorId::RookConversion => &endgame::Conversion::<false>,
            EvaluatorId::KQBvKQ => &endgame::MajorPlusMinor::<true, true>,
            EvaluatorId::KQNvKQ => &endgame::MajorPlusMinor::<true, false>,
            EvaluatorId::KNNvK
            | EvaluatorId::KBBvKB
            | EvaluatorId::KBNvKN
            | EvaluatorId::KBNvKB
            | EvaluatorId::MinorDuel
            | EvaluatorId::QuietOppositeBishops
            | EvaluatorId::RookFortress => &endgame::LikelyDraw,
            EvaluatorId::KBPvKB => &endgame::OppositeBishopsPawn,
            EvaluatorId::Draw => &draw::Draw,
            EvaluatorId::KPvK => &*kpk::KPK,
        }
    }
}

impl Evaluator for EvalState {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32 {
        self.evaluator(board.evaluator_id())
            .eval(board, white_to_move)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_evaluate(state: &EvalState, board: &EvalBoard, white_to_move: bool) -> i32 {
    #[cfg(all(feature = "capture", not(feature = "runtime-weights")))]
    {
        use std::io::{BufWriter, Write};
        thread_local! {
            static TRACE: std::cell::RefCell<BufWriter<std::fs::File>> =
                std::cell::RefCell::new(BufWriter::new(std::fs::OpenOptions::new()
                    .append(true).open("search.trace").expect("open capture file")));
        }
        TRACE.with_borrow_mut(|out| {
            out.write_all(bytemuck::bytes_of(board))
                .expect("write board");
            out.write_all(&[white_to_move as u8]).expect("write turn");
        });
    }
    let score = state.eval(board, white_to_move);
    #[cfg(feature = "experiment")]
    let score = experiment::perturb(board, white_to_move, score);
    score
}

#[cfg(test)]
fn test_state() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(EvalState::empty);
    &STATE
}

#[cfg(test)]
mod tests;
