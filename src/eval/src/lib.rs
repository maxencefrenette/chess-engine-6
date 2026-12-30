//! Static evaluation in Stockfish internal units, from the side to move.

mod activity;
mod bitboard;
mod draw;
mod endgame;
#[cfg(feature = "experiment")]
pub mod experiment;
mod kpk;
mod orchestrator;
mod pawns;
#[cfg(any(test, feature = "runtime-weights"))]
mod persistence;
mod registry;
mod rook_minor;
#[cfg(feature = "scoring")]
mod sample;
mod see;
#[cfg(feature = "training")]
mod training;
mod trees;
#[cfg(feature = "training")]
pub use training::TrainingConfig;

pub use bitboard::EvalBoard;
#[cfg(feature = "scoring")]
pub use sample::{Sample, total_error};

use activity::Activity;
pub use registry::{EvaluatorId, GeneralId, MaterialFamily, PawnId, QueenlessId};
use std::sync::LazyLock;

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    general: Box<[Activity]>,
    queenless: Box<[Activity]>,
    rvb: rook_minor::RookMinor,
    rvn: rook_minor::RookMinor,
    pawns: Box<[pawns::Pawns]>,
}

#[unsafe(no_mangle)]
pub extern "C" fn chess_init() -> &'static EvalState {
    static STATE: LazyLock<EvalState> = LazyLock::new(registry::init);
    &STATE
}

#[cfg(feature = "training")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingLoss {
    pub before: u64,
    pub after: u64,
}

pub trait Evaluator: Send + Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn train(
        &mut self,
        samples: &[Sample],
        limit: i32,
        _config: &TrainingConfig,
    ) -> anyhow::Result<TrainingLoss> {
        let before = total_error(self, samples, limit);
        Ok(TrainingLoss {
            before,
            after: before,
        })
    }

    #[cfg(any(test, feature = "runtime-weights"))]
    fn load(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        use anyhow::Context;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        self.load_bytes(&bytes)
            .with_context(|| format!("decoding {}", path.display()))
    }

    #[cfg(any(test, feature = "runtime-weights"))]
    fn load_bytes(&mut self, _bytes: &[u8]) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "training")]
    fn save(&self, _path: &std::path::Path) -> anyhow::Result<()> {
        Ok(())
    }
}

impl EvalState {
    pub fn evaluator(&self, id: EvaluatorId) -> &dyn Evaluator {
        match id {
            EvaluatorId::Queenless(id) => &self.queenless[id as usize],
            EvaluatorId::General(id) => &self.general[id as usize],
            EvaluatorId::RookBishop => &self.rvb,
            EvaluatorId::RookKnight => &self.rvn,
            EvaluatorId::Pawns(id) => &self.pawns[id as usize],
            EvaluatorId::LoneRook => &endgame::LoneMajor::<false>,
            EvaluatorId::LoneQueen => &endgame::LoneMajor::<true>,
            EvaluatorId::RookDuel => &endgame::RookDuel,
            EvaluatorId::MinorDuel => &endgame::MinorDuel,
            EvaluatorId::OppositeBishopsPawn => &endgame::OppositeBishopsPawn,
            EvaluatorId::Draw => &draw::Draw,
            EvaluatorId::Kpk => &*kpk::KPK,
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
