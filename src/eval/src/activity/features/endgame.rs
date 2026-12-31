use super::*;

impl Side {
    // Coordinates face north for the pawn owner. Distances use king moves.
    pub(super) fn ending<L: Layout>(&self, board: &EvalBoard, them: &Side, rows: &mut Indices) {
        let relative = orient(self.white);
        let king = square(relative(self.own & board.kings));
        let enemy = square(relative(them.own & board.kings));
        let pawns = relative(self.pawns);
        let foes = relative(them.pawns);
        let passers = self.passers;
        let attacked = relative(them.all);
        let defended = relative(self.all);
        let occupied = relative(self.own | them.own);
        for sq in Bitboard(passers) {
            let bit = 1u64 << sq as u32;
            let rank = sq.rank() as usize;
            let file = sq.file() as usize;
            let edge = file.min(7 - file);
            let promotion = Square::new(56 + file as u32);
            let distances = distance(king, promotion) * 8 + distance(enemy, promotion);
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
            rows.push(RACE.row(rank * 32 + race));
            rows.push(PROMOTION_DISTANCE.row(rank * 64 + distances));
            rows.push(PASSER_PRESSURE.row(rank * 32 + pressure));
            rows.push(BLOCKADE.row(rank * 16 + edge * 4 + blockade));
        }

        rows.push(PASSERS.row(count(passers)));
        rows.push(KING_DISTANCE.row(distance(king, enemy)));
        if L::FOLD {
            rows.material = count(pawns) * 9 + count(foes);
        } else {
            let pieces = !(board.pawns | board.kings);
            for row in material_rows(
                count(pawns),
                count(foes),
                count(self.own & pieces),
                count(them.own & pieces),
                self.material - them.material,
            ) {
                rows.push(row);
            }
        }
        if L::ROOKS {
            let rook = square(relative(board.rooks & self.own));
            let other = square(relative(board.rooks & them.own));
            for sq in Bitboard(pawns) {
                let offset = sq.rank() as usize * 64;
                rows.push(
                    ROOK_PAWN_DISTANCE.row(offset + distance(rook, sq) * 8 + distance(other, sq)),
                );
            }
        }
    }
}
