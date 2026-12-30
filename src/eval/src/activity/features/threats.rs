use super::*;

impl Side {
    // Look past the first blocker on each ray. A friendly blocker is pinned,
    // an enemy blocker is a potential discovered check.
    fn blockers(&self, board: &EvalBoard, them: &Side) -> u64 {
        let occupied = self.own | them.own;
        let diagonal = (board.bishops | board.queens) & them.own;
        let straight = (board.rooks | board.queens) & them.own;
        let behind = (attacks::bishop_attacks(self.king, Bitboard(occupied & !self.diagonal)).0
            & diagonal
            & !self.diagonal)
            | (attacks::rook_attacks(self.king, Bitboard(occupied & !self.straight)).0
                & straight
                & !self.straight);
        let mut mask = 0;
        for slider in Bitboard(behind) {
            mask |= attacks::between(self.king, slider).0 & occupied;
        }
        mask
    }

    fn checkers(&self, board: &EvalBoard, them: &Side) -> u64 {
        let attackers = self.diagonal & (board.bishops | board.queens)
            | self.straight & (board.rooks | board.queens)
            | attacks::knight_attacks(self.king).0 & board.knights
            | pawn_attacks(board.kings & self.own, self.white) & board.pawns;
        attackers & them.own
    }

    // Store the cheapest attacker and the defenders of each threatened piece.
    fn attacked(&self, board: &EvalBoard, them: &Side, pinned: u64, rows: &mut Indices) {
        let low = board.pawns | board.knights | board.rooks;
        let minor = board.bishops | board.knights;
        let major = board.queens | board.rooks;
        // Pawn=1, bishop=2, knight=3, queen=4, rook=5.
        let piece = |bit| {
            usize::from(bit & low != 0)
                + 2 * usize::from(bit & minor != 0)
                + 4 * usize::from(bit & major != 0)
        };
        let pawns = them.moves[0];
        let minors = pawns | them.moves[1] | them.moves[2];
        let rooks = minors | them.moves[3];
        for square in Bitboard(self.own & them.all & !board.kings) {
            let bit = 1u64 << square as u32;
            let flags = usize::from(bit & self.all != 0)
                | (usize::from(bit & self.twice != 0) << 1)
                | (usize::from(bit & them.twice != 0) << 2)
                | (usize::from(bit & self.moves[0] != 0) << 3);
            let attacker = usize::from(bit & pawns == 0)
                + usize::from(bit & minors == 0)
                + usize::from(bit & rooks == 0)
                + usize::from(bit & (rooks | them.moves[4]) == 0);
            rows.push(1152 + piece(bit) * 80 + attacker * 16 + flags);
        }
        for square in Bitboard(self.own & pinned) {
            let bit = 1u64 << square as u32;
            rows.push(1632 + piece(bit) + 8 * usize::from(bit & them.twice != 0));
        }
    }

    #[inline(never)]
    pub(super) fn threats(
        &self,
        board: &EvalBoard,
        them: &Side,
        profile: Profile,
        rows: &mut Indices,
    ) -> i32 {
        let pinned = self.blockers(board, them);
        let checkers = self.checkers(board, them);
        let [p, n, b, r, q, king] = self.moves;
        let mut targets = self.all & them.own & !board.kings;
        if checkers != 0 {
            // A double check leaves only king moves.
            targets &= (king & !them.all)
                | if checkers.is_power_of_two() {
                    checkers
                } else {
                    0
                };
        }
        let won = self.gain(board, them, targets);
        self.attacked(board, them, pinned, rows);
        let safe = !self.own & (!them.all | (self.twice & !them.twice & !them.moves[0]));
        let knight = n & attacks::knight_attacks(them.king).0;
        let bishop = b & them.diagonal;
        let rook = r & them.straight;
        let queen = q & (them.straight | them.diagonal);
        let checks = knight | bishop | rook | queen;
        let types = usize::from(knight & safe != 0)
            | (usize::from(bishop & safe != 0) << 1)
            | (usize::from(rook & safe != 0) << 2)
            | (usize::from(queen & safe != 0) << 3);
        rows.push(1648 + count(checkers).min(2) + 3 * usize::from(pinned & them.own != 0));
        if profile == Profile::Attack {
            let zone = them.moves[5];
            let expanded = zone | forward(zone, !self.white);
            rows.push(1656 + count(zone & self.all));
            rows.push(1672 + count(zone & !them.own & !self.all));
            rows.push(1688 + count(expanded & self.all & !them.twice & !them.moves[0]));
            rows.push(1704 + count(expanded & self.twice));
            rows.push(1720 + count(king & self.pawns));
            rows.push(1736 + count(self.diagonal | self.straight));
            let half = orient(self.white)(0xffff_ffff_0000_0000);
            rows.push(1768 + count(self.all & !them.all & half));
            rows.push(1808 + count(self.twice & !them.twice & !them.moves[0] & them.all).min(31));
            rows.push(2032 + count(safe & checks & them.own).min(7));
            rows.push(2040 + count(safe & q & zone).min(7));
            rows.push(2112 + count(safe & q).min(31));
        } else {
            self.ending(board, them, profile, rows);
        }
        let gap = self.material - them.material;
        rows.push(1840 + count(self.own & board.bishops));
        rows.push(1856 + (won as usize).min(15));
        rows.push((1882 + gap.clamp(-10, 10)) as usize);
        rows.push((1904 + (gap + won).clamp(-10, 10)) as usize);
        rows.push(1916 + types);
        rows.push(1932 + count(self.own & !self.all & !(board.pawns | board.kings)));
        rows.push(1948 + count(safe & checks).min(15));
        rows.push(1964 + count(self.pawns & !self.all));
        rows.push(1980 + count(self.pawns));
        rows.push(1996 + count(self.own | them.own));
        rows.push(2048 + count(safe & (n | b)).min(31));
        rows.push(2080 + count(safe & r).min(31));
        let free = forward(self.pawns, self.white) & !(self.own | them.own | them.all);
        rows.push(2144 + count(pawn_attacks(free, self.white) & them.own & !board.pawns).min(7));
        rows.push(2152 + count(p & them.pawns).min(7));
        won
    }

    // With no recapture sequence or promotion the cheapest attacker suffices.
    fn gain(&self, board: &EvalBoard, them: &Side, targets: u64) -> i32 {
        if targets == 0 {
            return 0;
        }
        let [pawn, knight, bishop, rook, _, _] = self.moves;
        let promotions = pawn & 0xff00_0000_0000_00ff;
        if targets & ((self.twice & them.all) | promotions) != 0 {
            return See([1, 3, 3, 5, 9]).capture_bonus(board, self.white, targets, them.all);
        }
        let queens = targets & board.queens;
        let minors = targets & (board.bishops | board.knights);
        let rooks = targets & board.rooks;
        let loose = !them.all;
        if queens & loose != 0 {
            return 9;
        }
        if queens & pawn != 0 {
            return 8;
        }
        if queens & (knight | bishop) != 0 {
            return 6;
        }
        if rooks & loose != 0 {
            return 5;
        }
        if (rooks & pawn) | (queens & rook) != 0 {
            return 4;
        }
        if minors & loose != 0 {
            return 3;
        }
        if (minors & pawn) | (rooks & (knight | bishop)) != 0 {
            return 2;
        }
        i32::from(targets & loose != 0)
    }
}
