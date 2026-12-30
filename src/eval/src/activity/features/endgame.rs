use super::*;

impl Side {
    // Coordinates face north for the pawn owner. Distances use king moves.
    pub(super) fn ending(
        &self,
        board: &EvalBoard,
        them: &Side,
        profile: Profile,
        rows: &mut Indices,
    ) {
        let relative = orient(self.white);
        let king = square(relative(self.own & board.kings));
        let enemy = square(relative(them.own & board.kings));
        let pawns = relative(self.pawns);
        let foes = relative(them.pawns);
        let passers = passed_pawns(pawns, foes);
        let attacked = relative(them.all);
        let defended = relative(self.all);
        let occupied = relative(self.own | them.own);
        for sq in Bitboard(pawns) {
            let bit = 1u64 << sq as u32;
            let rank = sq.rank() as usize;
            let file = sq.file() as usize;
            let edge = file.min(7 - file);
            let next = Square::new((sq as u32 + 8).min(63));
            let distances = king.distance(next) as usize * 8 + enemy.distance(next) as usize;
            let passed = bit & passers != 0;
            rows.push(2176 + rank * 128 + usize::from(passed) * 64 + distances);
            rows.push(3200 + edge * 128 + usize::from(passed) * 64 + distances);
            if !passed {
                continue;
            }

            let promotion = Square::new(56 + file as u32);
            let distances =
                king.distance(promotion) as usize * 8 + enemy.distance(promotion) as usize;
            let path = (FILE_A << file) & !(bit | (bit - 1));
            let behind = (FILE_A << file) & (bit - 1);
            let rook_behind = |side: &Self| {
                bit & relative(side.moves[3]) != 0 && behind & relative(side.own & board.rooks) != 0
            };
            let race = usize::from(path & occupied == 0)
                | (usize::from(path & attacked == 0) << 1)
                | (usize::from(path & attacked & !defended == 0) << 2)
                | (usize::from(rook_behind(self)) << 3)
                | (usize::from(rook_behind(them)) << 4);
            let step = bit << 8;
            let pressure = usize::from(attacked & bit != 0)
                | (usize::from(defended & bit != 0) << 1)
                | (usize::from(step & attacked != 0) << 2)
                | (usize::from(step & defended != 0) << 3)
                | (usize::from(step & occupied != 0) << 4);
            let blockade = usize::from(path & relative(them.own & board.kings) != 0)
                + 2 * usize::from(path & relative(self.own & board.kings) != 0);
            rows.push(3712 + rank * 32 + race);
            rows.push(3968 + rank * 64 + distances);
            rows.push(4480 + rank * 32 + pressure);
            rows.push(4736 + rank * 16 + edge * 4 + blockade);
        }

        rows.push(4864 + count(passers));
        rows.push(4880 + count(foes));
        rows.push(4896 + king.distance(enemy) as usize);
        rows.push(4904 + count(self.own & !(board.pawns | board.kings)));
        rows.push(4920 + count(them.own & !(board.pawns | board.kings)));
        let gap = (self.material - them.material).clamp(-5, 5);
        rows.push(4936 + (gap + 5) as usize * 16 + count(board.pawns).min(15));
        if profile == Profile::Rooks {
            self.rooks(board, them, king, enemy, rows);
        }
    }

    fn rooks(
        &self,
        board: &EvalBoard,
        them: &Side,
        king: Square,
        enemy: Square,
        rows: &mut Indices,
    ) {
        let relative = orient(self.white);
        let rook = square(relative(board.rooks & self.own));
        let other = square(relative(board.rooks & them.own));
        let file = rook.file();
        let rank = rook.rank();
        let reach = relative(self.moves[3]);
        let cuts = usize::from((king.file() > file) != (enemy.file() > file))
            | (usize::from((king.rank() > rank) != (enemy.rank() > rank)) << 1)
            | (usize::from(reach & relative(them.pawns) != 0) << 2)
            | (usize::from(reach & relative(self.pawns) != 0) << 3);
        let alignment = usize::from(file == other.file())
            | (usize::from(rank == other.rank()) << 1)
            | (usize::from(self.moves[3] & them.own & board.rooks != 0) << 2);
        rows.push(5120 + king.distance(rook) as usize * 8 + enemy.distance(rook) as usize);
        rows.push(5184 + 16 * rank as usize + cuts);
        rows.push(5312 + 8 * rook.distance(other) as usize + alignment);
        for sq in Bitboard(relative(self.pawns)) {
            let offset = sq.rank() as usize * 64;
            let distance = (file as usize).abs_diff(sq.file() as usize);
            let flags = usize::from(reach & (1u64 << sq as u32) != 0)
                | (usize::from(rank < sq.rank()) << 1)
                | (usize::from((enemy.file() > file) != (sq.file() > file)) << 2);
            rows.push(5376 + offset + distance * 8 + flags);
            rows.push(5888 + offset + rook.distance(sq) as usize * 8 + other.distance(sq) as usize);
        }
    }
}
