//! Static evaluation in Stockfish internal units, from the side to move.

mod binary;
mod bitboard;
mod calibration;
mod draw;
mod endgame;
#[cfg(feature = "experiment")]
pub mod experiment;
mod features;
mod hce;
mod kpk;
mod orchestrator;
mod pawns;
#[cfg(feature = "training")]
mod persistence;
mod registry;
mod rook_minor;
#[cfg(feature = "scoring")]
mod sample;
mod see;
mod tables;
#[cfg(feature = "training")]
mod train;
mod trees;
mod weights;

pub use bitboard::EvalBoard;
#[cfg(feature = "scoring")]
pub use sample::{Sample, total_error};

use hce::Hce;
pub use registry::{EvaluatorId, HceId, MaterialFamily, PawnId, QueenlessId};
use std::sync::LazyLock;

/// Opaque to C++. Rust owns the evaluator instances for the process lifetime.
#[derive(Clone)]
pub struct EvalState {
    hce: Box<[Hce]>,
    queenless: Box<[hce::Queenless]>,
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

pub trait Evaluator: Sync {
    fn eval(&self, board: &EvalBoard, white_to_move: bool) -> i32;

    #[cfg(feature = "training")]
    fn train(&mut self, samples: &[Sample], limit: i32) -> anyhow::Result<TrainingLoss> {
        let before = total_error(self, samples, limit);
        Ok(TrainingLoss {
            before,
            after: before,
        })
    }

    #[cfg(feature = "training")]
    fn load(&mut self, _path: &std::path::Path) -> anyhow::Result<()> {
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
            EvaluatorId::Hce(id) => &self.hce[id as usize],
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

    #[cfg(feature = "training")]
    pub fn instances(&mut self) -> impl Iterator<Item = (EvaluatorId, &mut dyn Evaluator)> {
        EvaluatorId::trainable().zip(
            self.hce
                .iter_mut()
                .map(|h| h as &mut dyn Evaluator)
                .chain(self.queenless.iter_mut().map(|h| h as &mut dyn Evaluator))
                .chain([&mut self.rvb as &mut dyn Evaluator, &mut self.rvn])
                .chain(self.pawns.iter_mut().map(|p| p as &mut dyn Evaluator)),
        )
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
mod tests;
