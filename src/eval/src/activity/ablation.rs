//! Change weights once, before serialization. All variants keep the same
//! feature extraction, routing and inference code in a runtime-weights engine.
use super::{Model, Profile, layout::*};
use crate::{EvalState, EvaluatorId};

#[derive(Clone, Copy, Debug)]
pub enum Ablation {
    Squares,
    Pawns,
    Mobility,
    King,
    Contacts,
    Capture,
    Quantize,
    Scale,
    Attacked,
    Material,
    Counts,
    KingSquares,
}

impl EvalState {
    pub fn ablate(&mut self, id: EvaluatorId, how: Ablation, level: i32) {
        let model = match id {
            EvaluatorId::General(i) => &mut self.general[i as usize],
            EvaluatorId::Queenless(i) => &mut self.queenless[i as usize],
            _ => return,
        };
        model.change(how, level);
    }
}

impl<const W: usize> Model<W> {
    fn change(&mut self, how: Ablation, level: i32) {
        let factor = (100 - level) as f32 / 100.;
        let range = match how {
            Ablation::Squares => PIECE_SQUARE.start..PIECE_SQUARE.end,
            Ablation::Pawns => PAWN_STATE.start..PAWN_WING.end,
            Ablation::Mobility => MOBILITY.start..MOBILITY.end,
            Ablation::Attacked => ATTACKED.start..PINNED.end,
            Ablation::Material => MATERIAL_GAP.start..GAP_AFTER_CAPTURE.end,
            Ablation::Counts if self.profile.has_links() => PAWN_COUNTS.start..PAWN_BALANCE.end,
            Ablation::KingSquares if self.profile == Profile::Opening => {
                OPENING_SQUARE.start..OPENING_SQUARE.end
            }
            Ablation::KingSquares if self.profile.has_links() => {
                KING_PIECE_SQUARE.start..KING_PIECE_SQUARE.end
            }
            Ablation::Counts | Ablation::KingSquares => return,
            Ablation::King if self.profile.has_links() || self.profile == Profile::Opening => {
                SAFE_CHECKS.start..SHELTER.end
            }
            Ablation::King if self.profile.full_rows() == TARGETS.end => {
                SAFE_CHECKS.start..SAFE_CHECKS.end
            }
            Ablation::Contacts if self.profile.has_links() => CONTACTS.start..CONTACTS.end,
            Ablation::King | Ablation::Contacts => return,
            Ablation::Capture => {
                self.base[1] *= factor;
                return;
            }
            Ablation::Quantize => 0..self.profile.full_rows(),
            Ablation::Scale => {
                self.base.iter_mut().for_each(|x| *x *= factor);
                self.offset *= factor;
                let output: &mut [f32] = match &mut self.head {
                    super::Readout::Full(head) => &mut head.output,
                    super::Readout::Compact(head) => &mut head.output,
                };
                output.iter_mut().for_each(|x| *x *= factor);
                return;
            }
        };
        for (row, id) in self.table.iter_mut().zip(self.profile.row_ids()) {
            if !range.contains(&id) || row.0 == [0; W] {
                continue;
            }
            for w in &mut row.0 {
                let value = f32::from(*w);
                *w = if matches!(how, Ablation::Quantize) {
                    ((value / level as f32).round() * level as f32) as i8
                } else {
                    (value * factor).round() as i8
                };
            }
        }
    }
}
