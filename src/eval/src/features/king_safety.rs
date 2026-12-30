use super::*;
use crate::bitboard::pawn_attacks;
use shakmaty::{Bitboard, attacks};

impl Side {
    fn king_zone(&self, queens: u64, them: &Self, white: bool, x: &mut Weights) {
        let rel = orient(white);
        x.escapes = count(them.zone & !(them.own | self.all));
        x.king_pressure = count(self.all & them.zone);
        x.king_weak = count(self.all & them.zone & !them.twice);
        x.king_double = count(self.twice & them.zone);
        x.danger = x.attack_power * (x.king_pressure + x.king_weak);
        x.queen_danger = i32::from(self.own & queens != 0) * (x.king_pressure + x.king_weak);
        x.shelter = count(them.zone & them.pawns);
        x.open_file = count((them.zone & !them.pawn_files) & rel(0xff00_0000_0000_0000));
        x.storm = count(self.pawns & (them.zone | rel_shift(them.zone, !white)));
    }

    // Slider rays through the first blocker identify absolute pins and
    // discovered attacks. The pressure terms also account for defenders.
    pub(super) fn king_safety<const QUEENLESS: bool>(
        &self,
        b: &EvalBoard,
        them: &Self,
        white: bool,
        x: &mut Weights,
    ) -> (u64, u64) {
        let queens = if QUEENLESS { 0 } else { b.queens };
        self.king_zone(queens, them, white, x);
        let occ = Bitboard(self.own | them.own);
        let diag = attacks::bishop_attacks(them.king, occ).0;
        let straight = attacks::rook_attacks(them.king, occ).0;
        let lines = diag | straight;
        let diag2 = attacks::bishop_attacks(them.king, Bitboard(occ.0 & !diag)).0
            & self.own
            & (queens | b.bishops)
            & !diag;
        let straight2 = attacks::rook_attacks(them.king, Bitboard(occ.0 & !straight)).0
            & self.own
            & (queens | b.rooks)
            & !straight;
        let mut pinned = 0;
        for sq in Bitboard(diag2 | straight2) {
            pinned |= attacks::between(sq, them.king).0 & occ.0;
        }
        x.discovered = count(pinned & self.own);
        x.pinned = count(pinned & them.own);
        x.pinned_piece = count(pinned & them.own & !b.pawns);
        x.pinned_twice = count(pinned & them.own & self.twice);
        x.exposed = count(lines);
        x.queen_exposed = count(lines) * i32::from(self.own & queens != 0);
        let major = them.own & (queens | b.rooks);
        let undefended = them.own & !them.all;
        let minor = them.own & (b.knights | b.bishops);
        let vulnerable = (major | minor) & (!them.moves[0]);
        let zones = them.zone | rel_shift(them.zone, !white);
        let defense = them.all & (!them.zone | them.twice);
        let weak = !(them.twice | them.moves[0]);
        let safe = !self.own & (!them.all | (self.twice & weak));
        let knight = attacks::knight_attacks(them.king).0;
        let [p, n, m, r, q, _] = self.moves;
        let q = if QUEENLESS { 0 } else { q };
        let checks = (knight & n) | (diag & m) | (straight & r) | (lines & q);
        let rays = [knight, diag, straight, lines];
        for (i, &ray) in rays[..if QUEENLESS { 3 } else { 4 }].iter().enumerate() {
            let moves = self.moves[i + 1] & safe;
            x.safe_mobility[i + 1] = count(moves);
            x.checks[i] = count(moves & ray);
        }
        x.safe_checks = count(checks & safe);
        x.queen_contact = count(q & safe & them.zone);
        x.check_takes = count(checks & safe & them.own);
        x.contact_mate = i32::from(x.escapes == 0) * x.queen_contact;
        x.queen_check = i32::from(x.checks[3] > 0);
        x.double_loose = (x.hanging - 1).max(0);
        x.sell_check = x.threatened_pawns * i32::from(x.safe_checks > 0);
        x.unsafe_checks = count(checks & !self.own & !safe);
        x.holes = count(zones & !defense);
        x.zone_pressure = count(zones & self.all);
        x.safe_pressure = count(zones & self.all & !defense);
        x.non_queen_defense =
            count(zones & (them.moves[0] | them.moves[1] | them.moves[2] | them.moves[3]));
        x.rook_battery = count((r | q) & straight & self.twice);
        x.diag_battery = count((m | q) & diag & self.twice);
        x.major_safe_checks = count(((q & lines) | (r & straight)) & safe);
        x.check_types = i32::from(knight & n & safe != 0)
            + i32::from(diag & m & safe != 0)
            + i32::from(straight & r & safe != 0)
            + i32::from(lines & q & safe != 0);
        x.queen_target = count((n | m | r | p) & them.own & queens);
        x.under_attack = count(self.all & vulnerable);
        x.threats = count(
            (p & (minor | major))
                | (major & (n | m))
                | (r & them.own & queens)
                | (undefended & self.all & !b.pawns),
        );
        x.double_threat = i32::from(x.threats >= 2);
        x.pressure = count(vulnerable & self.twice);
        x.restricted = count(self.twice & !them.twice & them.all & !them.moves[0]);
        x.pressure_pawn = count(them.pawns & self.all & !them.moves[0]);
        let rel = orient(white);
        let kf = FILE_A << (them.king.file() as u32);
        let shelter = kf | adjacent(kf);
        x.flank = count(self.all & shelter & rel(0xffff_ffff_0000_0000));
        x.king_file = i32::from(kf & them.pawns == 0);
        x.king_files = count((!them.pawn_files & shelter) & 255);
        x.flank_files = count((!(them.pawn_files | self.pawn_files) & shelter) & 255);
        x.home_shelter = count(them.pawns & shelter & rel(0x00ff_0000_0000_0000));
        x.near_shelter = count(them.pawns & shelter & rel(0x0000_ff00_0000_0000));
        x.close_storm = count(self.pawns & shelter & rel(0x00ff_ffff_0000_0000));
        x.pawn_levers = count(p & them.pawns & shelter);
        x.advanced_king = i32::from(them.king_rank >= 2);
        x.king_in_middle = i32::from(them.king_center_file == 3);
        x.at_home = i32::from(them.king_center_file < 2 && them.king_rank == 0);
        x.queen_flank = x.flank * i32::from(self.own & queens != 0);
        x.defenders = count((b.knights | b.bishops | b.rooks) & them.own & zones);
        let checkers = self.own
            & ((diag & (queens | b.bishops))
                | (straight & (queens | b.rooks))
                | (knight & b.knights)
                | (pawn_attacks(b.kings & them.own, !white) & b.pawns));
        (pinned & them.own, checkers)
    }
}
