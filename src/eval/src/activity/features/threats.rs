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

    // Pawn, minor, rook, queen, or king. Callers handle undefended squares.
    #[inline(always)]
    fn cheapest<L: Layout>(&self, sq: Square) -> usize {
        let [p, n, b, r, q, _] = self.moves;
        if L::DUEL {
            let bit = 1u64 << sq as u32;
            let piece = if L::MINORS { n | b } else { r };
            let value = 1 + usize::from(L::ROOKS);
            return value * usize::from(bit & p == 0)
                + (4 - value) * usize::from(bit & (piece | p) == 0);
        }
        mask_bits(sq, [p, n | b, r, q, u64::MAX, 0]).trailing_zeros() as usize
    }

    // Store the cheapest attacker and the defenders of each threatened piece.
    #[inline(always)]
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
        for square in Bitboard(self.own & them.all & !board.kings) {
            let bit = 1u64 << square as u32;
            let attacker = them.cheapest::<L>(square);
            if L::LINKS {
                let defender = self.cheapest::<L>(square) + usize::from(bit & self.all == 0);
                let flags = mask_bits(square, [self.twice, them.twice, pinned, low, minor, major]);
                let contest = flags & 7;
                let exchange = (((flags >> 3) - 1) * 5 + attacker) * 6 + defender;
                rows.push(EXCHANGES.row(exchange * 8 + contest));
            } else {
                let flags = mask_bits(
                    square,
                    [self.all, self.twice, them.twice, self.moves[0], 0, 0],
                );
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
        let won = self.gain::<L>(board, them, targets);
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
            rows.push(ZONE_ATTACKS.row(count(zone & self.all)));
            rows.push(ZONE_DOUBLE_ATTACKS.row(count(zone & self.twice)));
            rows.push(SHIELD.row(count(king & self.pawns)));
            if L::LINKS {
                rows.push(QUEEN_CONTACT.row(count(safe & q & zone).min(7)));
                rows.push(ESCAPES.row(count(zone & !them.own & !self.all)));
                rows.push(KING_RAYS.row(count(self.diagonal | self.straight)));
                rows.push(SAFE_QUEEN_MOVES.row(count(safe & q).min(31)));
                let escapes = count(king & !self.own & !them.all).min(3);
                let pressure = usize::from(checkers != 0)
                    | (usize::from(checkers & self.all != 0) << 1)
                    | (usize::from(pinned & them.own != 0) << 2)
                    | (escapes << 3)
                    | (usize::from(checkers & (board.queens | board.rooks) != 0) << 5);
                rows.push(KING_PRESSURE.row(pressure));
                self.balance(board, them, rows);
                self.pawn_threats(board, them, rows);
                self.piece_activity(board, them, rows);
            }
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
        if !(L::OPENING || L::FOLD && L::ROOKS) {
            rows.push(SAFE_MINOR_MOVES.row(count(safe & (n | b)).min(31)));
        }
        if !(L::OPENING || L::FOLD && L::MINORS) {
            rows.push(SAFE_ROOK_MOVES.row(count(safe & r).min(31)));
        }
        won
    }

    // A protected pawn push can attack a piece even when there is no
    // capture on this move. Include double pushes with a clear path.
    fn pawn_threats(&self, board: &EvalBoard, them: &Side, rows: &mut Indices) {
        let empty = !(self.own | them.own);
        let third = orient(self.white)(0xff_0000);
        let single = forward(self.pawns, self.white) & empty;
        let double = forward(single & third, self.white) & empty;
        let safe = (single | double) & !them.moves[0] & (!them.all | self.all);
        let targets = them.own & !board.pawns;
        let current = self.moves[0] & targets;
        let new = pawn_attacks(safe, self.white) & targets & !current;
        let major = new & (board.queens | board.rooks | board.kings);
        let index = count(new).min(3) * 16 + count(major).min(3) * 4 + count(current).min(3);
        rows.push(PAWN_THREATS.row(index));
    }

    fn piece_activity(&self, board: &EvalBoard, them: &Side, rows: &mut Indices) {
        let rel = orient(self.white);
        // Outposts already occupied or one move away. Exclude squares
        // an enemy pawn can challenge by advancing on its current file.
        let challenged = rel(south_fill(rel(them.moves[0])));
        let posts = self.moves[0] & !challenged & rel(0x0000_ffff_ff00_0000);
        let outposts = |pieces, moves| {
            count(posts & self.own & pieces).min(3) * 8 + count(posts & !self.own & moves).min(7)
        };
        rows.push(KNIGHT_POSTS.row(outposts(board.knights, self.moves[1])));
        rows.push(BISHOP_POSTS.row(outposts(board.bishops, self.moves[2])));

        let rooks = self.own & board.rooks;
        let clear = !(u64::from(self.files) * FILE_A);
        let open = rooks & clear & !(u64::from(them.files) * FILE_A);
        let semi_open = rooks & clear & !open;
        let seventh = rooks & rel(0x00ff_0000_0000_0000);
        let index = count(open).min(3) * 16 + count(semi_open).min(3) * 4 + count(seventh).min(3);
        rows.push(ROOK_FILES.row(index));
        let active = self.moves[3] & clear & rel(0xffff_ffff_0000_0000);
        let connected = rooks & self.moves[3];
        rows.push(ROOK_LINES.row(count(active).min(15) * 4 + count(connected).min(3)));
    }

    // Track imbalances that have the same nominal value and whether a passed
    // pawn has an unobstructed or unattacked path to promotion.
    fn balance(&self, board: &EvalBoard, them: &Side, rows: &mut Indices) {
        let pieces = !(board.kings | board.pawns);
        rows.push(PAWN_COUNTS.row(count(self.pawns) * 9 + count(them.pawns)));
        rows.push(PIECE_COUNTS.row(count(self.own & pieces) * 16 + count(them.own & pieces)));
        let gap = (self.material - them.material + 8).clamp(0, 15) as usize;
        rows.push(PAWN_BALANCE.row(count(board.pawns).min(15) * 16 + gap));
        let rel = orient(self.white);
        for square in Bitboard(self.passers) {
            let bit = 1u64 << square as u32;
            let path = (FILE_A << square.file() as usize) & !(bit | (bit - 1));
            let flags = usize::from(path & rel(self.own | them.own) == 0)
                | (usize::from(path & rel(them.all) == 0) << 1)
                | (usize::from((bit << 8) & rel(self.all) != 0) << 2);
            rows.push(PASSER_PATH.row(square.rank() as usize * 8 + flags));
        }
        let advanced = count(self.passers & 0x00ff_ff00_0000_0000).min(2);
        rows.push(ADVANCED_PASSERS.row(count(self.passers).min(7) + 8 * advanced));
    }

    // Resolve contested captures in full after the opening.
    fn gain<L: Layout>(&self, board: &EvalBoard, them: &Side, targets: u64) -> i32 {
        if targets == 0 {
            return 0;
        }
        let [pawn, knight, bishop, rook, _, _] = self.moves;
        let promotions = pawn & 0xff00_0000_0000_00ff;
        if targets & promotions != 0 || (!L::OPENING && targets & self.twice & them.all != 0) {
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
