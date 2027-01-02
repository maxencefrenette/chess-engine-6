use super::*;

impl Side {
    // Look past the first blocker on each ray. A friendly blocker is pinned,
    // an enemy blocker is a potential discovered check.
    fn blockers<L: Layout>(&self, board: &EvalBoard, them: &Side) -> u64 {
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
        let sliders = (diagonal & diags) | (straight & ranks);
        if L::DUEL {
            // There is only one non-pawn piece. Avoid a branch on its alignment.
            let piece = square(them.own & !(board.kings | board.pawns));
            let between = attacks::between(self.king, piece).0 & occupied;
            return if sliders != 0 && between.is_power_of_two() {
                between
            } else {
                0
            };
        }
        let mut mask = 0;
        for slider in Bitboard(sliders) {
            let between = attacks::between(self.king, slider).0 & occupied;
            if between.is_power_of_two() {
                mask |= between;
            }
        }
        mask
    }

    fn checkers<L: Layout>(&self, board: &EvalBoard, them: &Side) -> u64 {
        if them.all & self.own & board.kings == 0 {
            return 0;
        }
        if L::DUEL {
            let king = board.kings & self.own;
            let mut attackers = pawn_attacks(king, self.white) & them.pawns;
            if king & (them.moves[1] | them.moves[2] | them.moves[3]) != 0 {
                attackers |= them.own & !(board.kings | board.pawns);
            }
            return attackers;
        }
        let occupied = Bitboard(self.own | them.own);
        let attackers = attacks::bishop_attacks(self.king, occupied).0
            & (board.bishops | board.queens)
            | attacks::rook_attacks(self.king, occupied).0 & (board.rooks | board.queens)
            | attacks::knight_attacks(self.king).0 & board.knights
            | pawn_attacks(board.kings & self.own, self.white) & board.pawns;
        attackers & them.own
    }

    // Store the cheapest attacker and the defenders of each threatened piece.
    fn attacked<L: Layout>(&self, board: &EvalBoard, them: &Side, pinned: u64, rows: &mut Indices) {
        let low = board.pawns | board.knights | board.rooks;
        let minor = board.bishops | board.knights;
        let major = board.queens | board.rooks;
        // Pawn=1, bishop=2, knight=3, queen=4, rook=5.
        let piece = |bit| {
            if L::ROOKS {
                return 1 + 4 * usize::from(bit & board.rooks != 0);
            }
            if L::MINORS {
                return 1 + usize::from(bit & minor != 0) + usize::from(bit & board.knights != 0);
            }
            usize::from(bit & low != 0)
                + 2 * usize::from(bit & minor != 0)
                + 4 * usize::from(bit & major != 0)
        };
        let victim = self.own & them.all & !board.kings;
        // A nibble holds pawn, minor, rook and queen attacks in order
        // of increasing value. The sentinel bit represents the king.
        let cheapest = |bits: usize| (bits | 16).trailing_zeros() as usize;
        let [p, n, b, r, q, _] = them.moves;
        for square in Bitboard(victim) {
            let bit = 1u64 << square as u32;
            if L::EXCHANGES {
                let [pawn, knight, bishop, rook, queen, _] = self.moves;
                let both = mask_bits(square, [p, n | b, r, q, pawn, knight | bishop, rook, queen]);
                let attacker = cheapest(both);
                let defender = cheapest(both >> 4) + usize::from(bit & self.all == 0);
                let flags = mask_bits(
                    square,
                    [
                        self.twice, them.twice, pinned, self.xray, them.xray, low, minor, major,
                    ],
                );
                let contest = flags & 31;
                let exchange = (((flags >> 5) - 1) * 5 + attacker) * 6 + defender;
                rows.push(EXCHANGES.row(exchange * 32 + contest));
            } else {
                // Pack attacker and defense flags into the same lookup.
                let bits = mask_bits(
                    square,
                    [
                        self.all,
                        self.twice,
                        them.twice,
                        self.moves[0],
                        p,
                        n | b,
                        r,
                        q,
                    ],
                );
                let flags = bits & 15;
                let attacker = cheapest(bits >> 4);
                rows.push(ATTACKED.row(piece(bit) * 80 + attacker * 16 + flags));
            }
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
        let pinned = if L::OPENING {
            0
        } else {
            self.blockers::<L>(board, them)
        };
        let checkers = self.checkers::<L>(board, them);
        let [_, n, b, r, q, king] = self.moves;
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
        self.attacked::<L>(board, them, pinned, rows);
        let safe = !self.own & (!them.all | (self.twice & !them.twice & !them.moves[0]));
        if L::CONTACTS {
            let knight = n & attacks::knight_attacks(them.king).0;
            let bishop = b & them.diagonal;
            let rook = r & them.straight;
            let queen = q & (them.straight | them.diagonal);
            let checks = knight | bishop | rook | queen;
            rows.push(SAFE_CHECKS.row(count(safe & checks).min(15)));
        }
        if L::ATTACK {
            let zone = them.moves[5];
            let attacked = count(zone & self.all);
            let twice = count(zone & self.twice);
            let escapes = count(zone & !them.own & !self.all);
            rows.push(KING_ZONE.row((attacked * 9 + twice) * 9 + escapes));
            let rays = count(self.diagonal | self.straight);
            rows.push(KING_COVER.row(rays * 9 + count(king & self.pawns)));
            if L::EXCHANGES {
                self.balance(them, rows);
            }
        } else {
            rows.push(
                CHECKERS.row(count(checkers).min(2) + 3 * usize::from(pinned & them.own != 0)),
            );
            self.ending::<L>(board, them, rows);
        }
        let gap = self.material - them.material;
        if !(L::FOLD && L::ROOKS) {
            // Normalize the two bishop colors with the same reflection as the piece squares.
            let light = Bitboard::LIGHT_SQUARES.0;
            let first = if self.white ^ (self.king as u32 & 4 != 0) {
                light
            } else {
                !light
            };
            let colors = |pieces: u64| {
                let bishops = pieces & board.bishops;
                usize::from(bishops & first != 0) + 2 * usize::from(bishops & !first != 0)
            };
            rows.push(BISHOP_COLORS.row(colors(self.own) * 4 + colors(them.own)));
        }
        rows.push(CAPTURE_GAIN.row((won as usize).min(15)));
        if L::ATTACK {
            rows.push(MATERIAL_GAP.row((10 + gap.clamp(-10, 10)) as usize));
        }
        rows.push(GAP_AFTER_CAPTURE.row((10 + (gap + won).clamp(-10, 10)) as usize));
        won
    }

    // Separate the non-pawn material from the pawn balance. The starting
    // pieces total 31 per side. Cap larger totals after promotions.
    fn balance(&self, them: &Side, rows: &mut Indices) {
        let pawns = count(self.pawns) * 9 + count(them.pawns);
        let material = |s: &Self| (s.material as usize - count(s.pawns)).min(31);
        rows.push(NON_PAWN_MATERIAL.row(material(self) * 32 + material(them)));
        let gap = (self.material - them.material + 8).clamp(0, 15) as usize;
        rows.push(PAWN_BALANCE.row(pawns * 16 + gap));
        let rel = orient(self.white);
        for square in Bitboard(self.passers) {
            let bit = 1u64 << square as u32;
            let path = (FILE_A << square.file() as usize) & !(bit | (bit - 1));
            let flags = usize::from(path & rel(self.own | them.own) == 0)
                | (usize::from(path & rel(them.all) == 0) << 1)
                | (usize::from((bit << 8) & rel(self.all) != 0) << 2);
            let rank = square.rank() as usize;
            rows.push(PASSER_PATH.row(rank * 8 + flags));
            // Compare the kings' arrival times at the push and promotion squares.
            let flip = if self.white { 0 } else { 56 };
            let distances = |to: u32| {
                let target = Square::new(to ^ flip);
                rank * 64 + distance(self.king, target) * 8 + distance(them.king, target)
            };
            rows.push(PUSH_DISTANCE.row(distances((square as u32 + 8).min(63))));
            rows.push(FINISH_DISTANCE.row(distances(56 + square.file() as u32)));
            let control = mask_bits(
                square,
                [
                    rel(them.all),
                    rel(self.all),
                    rel(them.all) >> 8,
                    rel(self.all) >> 8,
                    rel(self.own | them.own) >> 8,
                    rel(self.twice) >> 8,
                ],
            );
            rows.push(PASSER_CONTROL.row(rank * 64 + control));
        }
        let advanced = count(self.passers & 0x00ff_ff00_0000_0000).min(2);
        rows.push(ADVANCED_PASSERS.row(count(self.passers).min(7) + 8 * advanced));
    }

    // Approximate the best capture from the attack maps we already have.
    // A second attacker can win the target outright when the only
    // defender would lose at least as much material by recapturing.
    fn gain(&self, board: &EvalBoard, them: &Side, targets: u64) -> i32 {
        if targets == 0 {
            return 0;
        }
        let [pawn, knight, bishop, rook, _, _] = self.moves;
        let queens = targets & board.queens;
        let minors = targets & (board.bishops | board.knights);
        let rooks = targets & board.rooks;
        let safe_trade = pawn
            | ((knight | bishop) & !them.moves[0])
            | (rook & !(them.moves[0] | them.moves[1] | them.moves[2]));
        let loose = !them.all | (self.twice & !them.twice & safe_trade);
        // A loose promotion capture wins the victim plus eight pawns.
        let promotions = targets & pawn & !them.all & 0xff00_0000_0000_00ff;
        if promotions != 0 {
            if promotions & queens != 0 {
                return 17;
            }
            if promotions & rooks != 0 {
                return 13;
            }
            return 11;
        }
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
