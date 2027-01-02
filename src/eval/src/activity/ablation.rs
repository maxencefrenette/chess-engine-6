//! Change weights once, before serialization. All variants keep the same
//! feature extraction, routing and inference code in a runtime-weights engine.
use super::{Instance, Model, Profile, layout::*};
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
    pub fn ablate(&mut self, id: EvaluatorId, how: Ablation, level: i32) -> bool {
        let EvaluatorId::Activity(i) = id else {
            return false;
        };
        let model = &mut self.activity[i as usize];
        with_model!(model, m => m.change(how,level))
    }
}

impl<const W: usize, const H: usize> Model<W, H> {
    fn change(&mut self, how: Ablation, level: i32) -> bool {
        // Pawn races have a separate row layout.
        if matches!(self.profile, Profile::PiecePawns | Profile::Pawns)
            && !matches!(
                how,
                Ablation::Quantize | Ablation::Scale | Ablation::Capture
            )
        {
            return false;
        }
        let factor = (100 - level) as f32 / 100.;
        let range = match how {
            Ablation::Squares => PIECE_SQUARE.start..PIECE_SQUARE.end,
            Ablation::Pawns => PAWN_STATE.start..PAWN_WING.end,
            Ablation::Mobility => MOBILITY.start..MOBILITY.end,
            Ablation::Attacked => ATTACKED.start..PINNED.end,
            Ablation::Material => MATERIAL_GAP.start..GAP_AFTER_CAPTURE.end,
            Ablation::Counts if self.profile.has_exchanges() => {
                NON_PAWN_MATERIAL.start..PAWN_BALANCE.end
            }
            Ablation::KingSquares if self.profile == Profile::Opening => {
                OPENING_SQUARE.start..OPENING_SQUARE.end
            }
            Ablation::KingSquares if self.profile.has_exchanges() => {
                KING_PIECE_SQUARE.start..KING_PIECE_SQUARE.end
            }
            Ablation::Counts | Ablation::KingSquares => return false,
            Ablation::King if self.profile.has_exchanges() || self.profile == Profile::Opening => {
                SAFE_CHECKS.start..SHELTER.end
            }
            Ablation::King if self.profile.full_rows() == TARGETS.end => {
                SAFE_CHECKS.start..SAFE_CHECKS.end
            }
            Ablation::Contacts
                if self.profile.has_exchanges() && self.profile != Profile::Imbalanced =>
            {
                CONTACTS.start..CONTACTS.end
            }
            Ablation::King | Ablation::Contacts => return false,
            Ablation::Capture if self.profile == Profile::Pawns => return false,
            Ablation::Capture => {
                self.base[1] *= factor;
                return true;
            }
            Ablation::Quantize => 0..self.profile.full_rows(),
            Ablation::Scale => {
                self.base.iter_mut().for_each(|x| *x *= factor);
                self.offset *= factor;
                self.head.output.iter_mut().for_each(|x| *x *= factor);
                return true;
            }
        };
        // Exchange rows replace the ordinary attacked-piece rows on tactical profiles.
        let exchanges = matches!(how, Ablation::Attacked) && self.profile.has_exchanges();
        for (row, id) in self.table.iter_mut().zip(self.profile.row_ids()) {
            let exchange = exchanges && (EXCHANGES.start..EXCHANGES.end).contains(&id);
            if !(exchange || range.contains(&id)) || row.0 == [0; W] {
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
        true
    }
}

#[test]
fn ablation_skips_models_with_unrelated_feature_tables() {
    use crate::{ActivityId, EvaluatorId::Activity};
    let mut state = EvalState::empty();
    let race = Activity(ActivityId::KRPvKR);
    let base = Activity(ActivityId::MiddleQueensClose);
    assert!(!state.ablate(EvaluatorId::KPvK, Ablation::Scale, 25));
    assert!(!state.ablate(race, Ablation::Mobility, 25));
    assert!(state.ablate(race, Ablation::Scale, 25));
    assert!(state.ablate(base, Ablation::Mobility, 25));
    assert!(!state.ablate(Activity(ActivityId::Pawns), Ablation::Capture, 25));
    assert!(!state.ablate(
        Activity(ActivityId::MiddleQueensWide),
        Ablation::Contacts,
        25
    ));
}

#[test]
fn attacked_ablation_includes_exchanges_only_where_they_exist() {
    for profile in [Profile::Attack, Profile::Opening] {
        let mut model = Model::<64, 8>::new(profile);
        model.table = super::Rows::zeroed(profile.rows()).unwrap();
        // The same row number represents a piece square in the opening.
        model.table[EXCHANGES.start].0[0] = 80;
        model.change(Ablation::Attacked, 75);
        let expected = if profile == Profile::Attack { 20 } else { 80 };
        assert_eq!(model.table[EXCHANGES.start].0[0], expected);
    }
}
