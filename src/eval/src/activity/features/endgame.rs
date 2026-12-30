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
        for sq in Bitboard(pawns) {
            let bit = 1u64 << sq as u32;
            let rank = sq.rank() as usize;
            let file = sq.file() as usize;
            let edge = file.min(7 - file);
            let next = Square::new((sq as u32 + 8).min(63));
            let distances = distance(king, next) * 8 + distance(enemy, next);
            let passed = bit & passers != 0;
            rows.push(PAWN_RANK_DISTANCE.row(rank * 128 + usize::from(passed) * 64 + distances));
            rows.push(PAWN_FILE_DISTANCE.row(edge * 128 + usize::from(passed) * 64 + distances));
            if !passed {
                continue;
            }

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
            rows.push(L::PROFILE.rows() + count(pawns) * 9 + count(foes));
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
        rows.push(ROOK_KING_DISTANCE.row(distance(king, rook) * 8 + distance(enemy, rook)));
        rows.push(ROOK_CUTS.row(16 * rank as usize + cuts));
        rows.push(ROOK_ALIGNMENT.row(8 * distance(rook, other) + alignment));
        for sq in Bitboard(relative(self.pawns)) {
            let offset = sq.rank() as usize * 64;
            let file_distance = (file as usize).abs_diff(sq.file() as usize);
            let flags = usize::from(reach & (1u64 << sq as u32) != 0)
                | (usize::from(rank < sq.rank()) << 1)
                | (usize::from((enemy.file() > file) != (sq.file() > file)) << 2);
            rows.push(ROOK_PAWN_FILE.row(offset + file_distance * 8 + flags));
            rows.push(
                ROOK_PAWN_DISTANCE.row(offset + distance(rook, sq) * 8 + distance(other, sq)),
            );
        }
    }
}

// Reuse the same two 64-byte rows for every pawn on the board.
#[inline]
fn distance(a: Square, b: Square) -> usize {
    static DISTANCE: [[u8; 64]; 64] = {
        let mut table = [[0; 64]; 64];
        let mut i = 0;
        while i < 64 {
            let mut j = 0;
            while j < 64 {
                table[i][j] = Square::ALL[i].distance(Square::ALL[j]) as u8;
                j += 1;
            }
            i += 1;
        }
        table
    };
    usize::from(DISTANCE[a as usize][b as usize])
}
