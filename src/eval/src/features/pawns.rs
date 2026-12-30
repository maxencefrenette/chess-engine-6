use super::geometry::distance;
use super::*;
use crate::bitboard::{passed_pawns, pawn_attacks};
use shakmaty::Bitboard;

impl Side {
    #[inline(always)]
    pub(super) fn pawns(
        &self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        x: &mut Weights,
        pst: &PieceSquares,
    ) -> i32 {
        let rel = orient(white);
        let p = rel(self.pawns) & 0x00ff_ffff_ffff_ff00;
        x.king_pawn_attacks = count(self.zone & them.pawns);
        x.weak_targets = count(them.pawns & !them.all & self.moves[3]);
        x.king_forward = i32::from(self.king_rank >= 4);
        if p == 0 {
            x.bare = 1;
            x.few = 1;
            x.king_nearest = 7;
            x.own_nearest = 7;
            x.enemy_nearest = 7;
            return 0;
        }
        let foe = rel(them.pawns);
        let passed = passed_pawns(p, foe);
        let adjacent_pawns = adjacent(p);
        let friends = adjacent(self.pawn_files);
        let supported = rel(self.moves[0]);
        let us = if white {
            self.king
        } else {
            self.king.flip_vertical()
        };
        let enemy = if white {
            them.king
        } else {
            them.king.flip_vertical()
        };
        x.isolated = count(p & !friends);
        x.doubled = count(p & fill(p >> 8));
        x.defended = count(p & supported);
        x.phalanx = count(p & adjacent_pawns);
        x.blocked_pawn = count((p << 8) & rel(self.own | them.own));
        x.backward =
            count((p << 8) & rel(them.moves[0]) & !fill(adjacent_pawns.swap_bytes()).swap_bytes());
        let f = self.pawn_files & 255;
        x.pawn_islands = count(f & !(f << 1));
        x.pawn_space = count(fill(p) & 0xffff_ffff_ff00_0000);
        x.center_pawns = count(p & CENTER);
        x.passed_connected = count(passed & (adjacent_pawns | supported));
        x.king_pawn_defense = count(self.zone & self.pawns);
        x.both_wings = i32::from(p & 0x0f0f_0f0f_0f0f_0f0f != 0 && p & 0xf0f0_f0f0_f0f0_f0f0 != 0);
        x.split_passers =
            i32::from(passed & 0x0f0f_0f0f_0f0f_0f0f != 0 && passed & 0xf0f0_f0f0_f0f0_f0f0 != 0);
        x.connected_passers = count(passed & (adjacent(passed) | pawn_attacks(passed, true)));
        x.lone = i32::from(p.count_ones() == 1 && foe == 0);
        x.few = i32::from(p.count_ones() <= 1);
        x.two_up = i32::from(count(p) >= 2 + count(foe));
        x.extra_pieces = count(self.own & !(b.kings | b.pawns)) * count(p);

        let value = geometry::pawn_terms(x, p, us, enemy, pst);
        if passed != 0 {
            self.passers(b, them, white, passed, x);
        }
        value
    }

    // Keep the less common passed-pawn loop out of the main feature path.
    #[inline(never)]
    fn passers(&self, b: &EvalBoard, them: &Self, white: bool, passed: u64, x: &mut Weights) {
        let rel = orient(white);
        let occupied = rel(self.own | them.own);
        let their = rel(them.all);
        let ours = rel(self.all);
        let doubled = fill(rel(self.pawns) >> 8);
        let us = square(rel(self.own & b.kings));
        let enemy = square(rel(them.own & b.kings));
        let mut best = 0;
        let mut next = 0;
        for sq in Bitboard(passed) {
            let r = sq.rank() as usize;
            let file = sq.file() as i32;
            let target = Square::new(sq as u32 + 8);
            let du = distance(us, target) as i32;
            let de = distance(enemy, target) as i32;
            x.passed_pawn[r - 1] += 1;
            let step = 1u64 << target as u32;
            let bit = 1u64 << sq as u32;
            let path = (FILE_A << file) & !(step - 1);
            let behind = (FILE_A << file) & (bit - 1);
            let weight = (r as i32 - 1).max(1);
            x.passer_king += (de - du) * weight;
            x.passer_escort += i32::from(du <= 1) * weight;
            x.passer_enemy += i32::from(de <= 1) * weight;
            x.passer_edge += i32::from(file == 0 || file == 7) * weight;
            x.passed_block += i32::from(path & rel(them.own & b.kings) != 0) * weight;
            let rear = |s: &Self| rel(s.moves[3]) & bit != 0 && behind & rel(b.rooks & s.own) != 0;
            let support = rear(self);
            let danger = rear(them);
            x.passer_rook_behind += i32::from(support);
            x.passer_rook_attack += i32::from(danger);
            let clear = step & occupied == 0;
            let safe = step & their == 0 && !danger;
            x.passed_advance += i32::from(clear) * weight;
            x.passed_protected += i32::from(step & ours != 0 || support) * weight;
            x.passed_path += i32::from(path & occupied == 0) * weight;
            x.passed_free += i32::from(clear && safe) * weight;
            if r == 6 && clear {
                x.promotion += 1;
                x.promotion_safe += i32::from(safe);
            }
            if bit & doubled != 0 {
                continue;
            }
            let prom = Square::new(56 + file as u32);
            let clear = path & occupied == 0;
            let protected = (ours & step) != 0;
            let attacked = (their & step) != 0;
            let safe = clear && path & their == 0 && !danger;
            let immediate = occupied & step == 0 && (!attacked || protected || support) && !danger;
            let runner = distance(enemy, prom) as usize > 7 - r;
            x.king_prom += weight * (distance(enemy, prom) as i32 - distance(us, prom) as i32);
            x.prom_king += i32::from(distance(enemy, prom) <= 1) * weight;
            x.prom_us += i32::from(distance(us, prom) <= 1) * weight;
            x.passer_queens += i32::from(safe && r >= 5) * weight;
            x.unstoppable += i32::from(safe && runner) * weight;
            x.passer_safe += i32::from(safe) * weight;
            x.passer_delayed += i32::from(attacked && !protected) * weight;
            x.passer_attacked += i32::from(bit & their != 0) * weight;
            x.passer_weak += i32::from(bit & their & !ours != 0) * weight;
            x.passer_defended += i32::from(bit & ours != 0) * weight;
            x.passer_advance += i32::from(immediate) * weight;
            x.covered_path += i32::from(clear && path & their & !ours == 0 && !danger) * weight;
            x.defended_path += i32::from(clear && (path & !ours == 0 || support)) * weight;
            x.free_path += i32::from(clear && (!attacked || support) && !danger) * weight;
            x.king_race_win += i32::from(runner) * weight;
            x.passer_rank_square += weight * weight * i32::from(safe);
            x.edge_promotion += i32::from(file == 0 || file == 7) * weight * weight;
            x.blocked_by_enemy += i32::from(path & rel(them.own) != 0) * weight;
            x.passer_pawn_defense += i32::from(bit & rel(self.moves[0]) != 0) * weight;
            x.rook_protects += i32::from(bit & rel(self.moves[3]) != 0) * weight;
            x.rook_attacks += i32::from(bit & rel(them.moves[3]) != 0) * weight;
            let quality = weight * 2 + i32::from(clear) + i32::from(safe);
            next = next.max(best.min(quality));
            best = best.max(quality);
        }
        x.best_passer = best;
        x.next_passer = next;
    }
}
