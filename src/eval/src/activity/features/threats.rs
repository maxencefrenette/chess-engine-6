use super::*;

impl Side {
    // Look past the first blocker on each ray. A friendly blocker is pinned,
    // an enemy blocker is a potential discovered check.
    fn blockers(&self, board: &EvalBoard, them: &Side) -> u64 {
        let occupied = self.own | them.own;
        let diagonal = (board.bishops | board.queens) & them.own;
        let straight = (board.rooks | board.queens) & them.own;
        static RAYS: [(u64, u64); 64] = {
            let mut t = [(0, 0); 64];
            let mut i = 0;
            while i < 64 {
                let k = Square::ALL[i];
                t[i] = (
                    attacks::bishop_attacks(k, Bitboard::EMPTY).0,
                    attacks::rook_attacks(k, Bitboard::EMPTY).0,
                );
                i += 1;
            }
            t
        };
        let (diags, ranks) = RAYS[self.king as usize];
        let mut mask = 0;
        for slider in Bitboard((diagonal & diags) | (straight & ranks)) {
            let between = attacks::between(self.king, slider).0 & occupied;
            if between.is_power_of_two() {
                mask |= between;
            }
        }
        mask
    }

    fn checkers(&self, board: &EvalBoard, them: &Side) -> u64 {
        if them.all & self.own & board.kings == 0 {
            return 0;
        }
        let attackers = self.diagonal & (board.bishops | board.queens)
            | self.straight & (board.rooks | board.queens)
            | attacks::knight_attacks(self.king).0 & board.knights
            | pawn_attacks(board.kings & self.own, self.white) & board.pawns;
        attackers & them.own
    }

    // Store the cheapest attacker and the defenders of each threatened piece.
    #[inline(always)]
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
            rows.push(ATTACKED.row(piece(bit) * 80 + attacker * 16 + flags));
        }
        for square in Bitboard(self.own & pinned) {
            let bit = 1u64 << square as u32;
            rows.push(PINNED.row(piece(bit) + 8 * usize::from(bit & them.twice != 0)));
        }
    }

    #[inline(never)]
    pub(super) fn threats<L: Layout>(
        &self,
        board: &EvalBoard,
        them: &Side,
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
        let won = self.gain::<L>(board, them, targets);
        self.attacked(board, them, pinned, rows);
        let safe = !self.own & (!them.all | (self.twice & !them.twice & !them.moves[0]));
        let knight = n & attacks::knight_attacks(them.king).0;
        let bishop = b & them.diagonal;
        let rook = r & them.straight;
        let queen = q & (them.straight | them.diagonal);
        let checks = knight | bishop | rook | queen;
        if L::ATTACK {
            let zone = them.moves[5];
            rows.push(ZONE_ATTACKS.row(count(zone & self.all)));
            rows.push(ESCAPES.row(count(zone & !them.own & !self.all)));
            rows.push(ZONE_DOUBLE_ATTACKS.row(count(zone & self.twice)));
            rows.push(SHIELD.row(count(king & self.pawns)));
            rows.push(KING_RAYS.row(count(self.diagonal | self.straight)));
            rows.push(SAFE_CHECKS.row(count(safe & checks).min(15)));
            rows.push(QUEEN_CONTACT.row(count(safe & q & zone).min(7)));
        } else {
            rows.push(
                CHECKERS.row(count(checkers).min(2) + 3 * usize::from(pinned & them.own != 0)),
            );
            self.ending::<L>(board, them, rows);
        }
        let gap = self.material - them.material;
        if !(L::FOLD && L::ROOKS) {
            rows.push(BISHOPS.row(count(self.own & board.bishops)));
        }
        rows.push(CAPTURE_GAIN.row((won as usize).min(15)));
        if L::ATTACK {
            rows.push(MATERIAL_GAP.row((10 + gap.clamp(-10, 10)) as usize));
        }
        rows.push(GAP_AFTER_CAPTURE.row((10 + (gap + won).clamp(-10, 10)) as usize));
        if L::ATTACK {
            return won;
        }
        let types = usize::from(knight & safe != 0)
            | (usize::from(bishop & safe != 0) << 1)
            | (usize::from(rook & safe != 0) << 2)
            | (usize::from(queen & safe != 0) << 3);
        rows.push(CHECK_TYPES.row(types));
        rows.push(UNDEFENDED.row(count(self.own & !self.all & !(board.pawns | board.kings))));
        rows.push(SAFE_CHECKS.row(count(safe & checks).min(15)));
        rows.push(LOOSE_PAWNS.row(count(self.pawns & !self.all)));
        if !(L::FOLD && L::ROOKS) {
            rows.push(SAFE_MINOR_MOVES.row(count(safe & (n | b)).min(31)));
        }
        if !(L::FOLD && L::MINORS) {
            rows.push(SAFE_ROOK_MOVES.row(count(safe & r).min(31)));
        }
        let free = forward(self.pawns, self.white) & !(self.own | them.own | them.all);
        rows.push(
            PAWN_FORKS.row(count(pawn_attacks(free, self.white) & them.own & !board.pawns).min(7)),
        );
        rows.push(PAWN_CONTACT.row(count(p & them.pawns).min(7)));
        won
    }

    // The attack model sees the contacts directly. Only the endgame models
    // need exchange evaluation for contested targets. All handle promotions.
    fn gain<L: Layout>(&self, board: &EvalBoard, them: &Side, targets: u64) -> i32 {
        if targets == 0 {
            return 0;
        }
        let [pawn, knight, bishop, rook, _, _] = self.moves;
        let promotions = pawn & 0xff00_0000_0000_00ff;
        if targets & promotions != 0 || (!L::ATTACK && targets & self.twice & them.all != 0) {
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
