use crate::{
    EvalBoard,
    bitboard::{CENTRALITY, orient, passed_pawns, pawn_attacks},
    see::See,
    weights::{N, Weights},
};
use shakmaty::{Bitboard, Square, attacks};

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;
const CENTER: u64 = 0x0000_0018_1800_0000;
fn count(x: u64) -> i32 {
    x.count_ones() as i32
}
fn adjacent(bits: u64) -> u64 {
    ((bits & !FILE_A) >> 1) | ((bits & !FILE_H) << 1)
}
fn fill(mut bits: u64) -> u64 {
    bits |= bits >> 8;
    bits |= bits >> 16;
    bits |= bits >> 32;
    bits
}
fn files(bits: u64) -> u64 {
    (fill(bits) & 255) * FILE_A
}
fn square(bits: u64) -> Square {
    Square::new(bits.trailing_zeros())
}
fn king(b: &EvalBoard, side: u64) -> Square {
    square(b.kings & side)
}

fn rel_shift(b: u64, w: bool) -> u64 {
    if w { b << 8 } else { b >> 8 }
}
pub(super) struct Features {
    pub values: [i32; N],
    pub net: i32,
    pub pawns: usize,
}

impl Features {
    pub fn score(&self, weights: &[i32; N]) -> i32 {
        self.values.iter().zip(weights).map(|(x, w)| x * w).sum()
    }
}

// Attack maps use absolute squares. Only the pawn and advancement terms
// below flip the board so that the side being scored moves north.
struct Side {
    own: u64,
    pawns: u64,
    king: Square,
    moves: [u64; 6],
    all: u64,
    twice: u64,
    zone: u64,
    x: Weights,
}

impl Side {
    fn new(b: &EvalBoard, white: bool) -> Self {
        let (own, enemy) = if white {
            (b.white, b.black)
        } else {
            (b.black, b.white)
        };
        let occupied = Bitboard(own | enemy);
        let pawns = own & b.pawns;
        let their_pawns = enemy & b.pawns;
        let k = king(b, own);
        let foe = king(b, enemy);
        let zone = attacks::king_attacks(k).0;
        let ring = attacks::king_attacks(foe).0;
        let relative = orient(white);
        let mut x = Weights::default();
        let mut moves = [0; 6];
        let p = pawn_attacks(pawns, white);
        let ep = pawn_attacks(their_pawns, !white);
        moves[0] = p;
        moves[5] = zone;
        let mut all = p | zone;
        let north = relative(pawns);
        let mut twice = (p & zone) | relative(((north & !FILE_A) << 7) & ((north & !FILE_H) << 9));
        let open = !files(pawns);
        let semi = files(their_pawns);
        let outpost = p & relative(0x0000_ffff_ff00_0000 & !fill(relative(ep)));
        let home = relative(255);
        x.undeveloped = count(own & home & (b.bishops | b.knights));
        x.queen_early = i32::from(b.queens & own & !home != 0) * x.undeveloped;
        x.bishop_pair = i32::from(count(own & b.bishops) >= 2);
        x.knight_pair = i32::from(count(own & b.knights) >= 2);
        x.rook_pair = i32::from(count(own & b.rooks) >= 2);
        x.rook_open = count(own & b.rooks & open & !semi);
        x.rook_semi_open = count(own & b.rooks & open & semi);
        x.rook_seventh = count(own & b.rooks & relative(255 << 48));
        x.knight_outpost = count(own & b.knights & outpost);
        x.bishop_outpost = count(own & b.bishops & outpost);
        x.center[5] = CENTRALITY[k as usize];
        x.king_rank = if white {
            k.rank() as i32
        } else {
            7 - k.rank() as i32
        };
        x.king_center_file = (k.file() as i32).min(7 - k.file() as i32);
        x.mobility[0] = count(p & !own);
        x.mobility[5] = count(zone & !own);
        x.material[0] = count(pawns);
        let safe = !(own | ep);
        for (i, pieces) in [b.knights, b.bishops, b.rooks, b.queens]
            .into_iter()
            .enumerate()
        {
            let ours = own & pieces;
            x.material[i + 1] = count(ours);
            for sq in Bitboard(ours) {
                let a = match i {
                    0 => attacks::knight_attacks(sq).0,
                    1 => attacks::bishop_attacks(sq, occupied).0,
                    2 => attacks::rook_attacks(sq, occupied).0,
                    _ => attacks::queen_attacks(sq, occupied).0,
                };
                if i == 3 {
                    x.queen_distance += sq.distance(foe) as i32;
                }
                if i == 1 {
                    x.bishop_blocked += count(
                        pawns
                            & if (sq.file() as u32 + sq.rank() as u32).is_multiple_of(2) {
                                0xaa55_aa55_aa55_aa55
                            } else {
                                0x55aa_55aa_55aa_55aa
                            },
                    );
                }
                moves[i + 1] |= a;
                twice |= all & a;
                all |= a;
                x.center[i + 1] += CENTRALITY[sq as usize];
                let mobility = count(a & safe);
                x.mobility[i + 1] += mobility;
                x.trapped[i] += i32::from(mobility <= 1);
                if a & ring != 0 {
                    x.king_attackers += 1;
                    x.attacks[i] += count(a & ring);
                    x.attack_power += [2, 2, 3, 5][i];
                }
            }
        }
        x.connected_rooks = i32::from(moves[3] & own & b.rooks != 0);
        Self {
            own,
            pawns,
            king: k,
            moves,
            all,
            twice,
            zone,
            x,
        }
    }

    fn pawns(&self, b: &EvalBoard, them: &Self, white: bool, x: &mut Weights) {
        let rel = orient(white);
        let p = rel(self.pawns) & 0x00ff_ffff_ffff_ff00;
        let foe = rel(them.pawns);
        let passed = passed_pawns(p, foe);
        let adjacent_pawns = adjacent(p);
        let friends = files(adjacent_pawns);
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
        let f = files(p) & 255;
        x.pawn_islands = count(f & !(f << 1));
        x.pawn_space = count(fill(p) & 0xffff_ffff_ff00_0000);
        x.center_pawns = count(p & CENTER);
        x.passed_connected = count(passed & (adjacent_pawns | supported));
        x.king_pawn_attacks = count(self.zone & them.pawns);
        x.king_pawn_defense = count(self.zone & self.pawns);
        let mut nearest = 8;
        let mut closest = 8;
        let mut nearest_enemy = 8;
        x.both_wings = i32::from(p & 0x0f0f_0f0f_0f0f_0f0f != 0 && p & 0xf0f0_f0f0_f0f0_f0f0 != 0);
        x.split_passers =
            i32::from(passed & 0x0f0f_0f0f_0f0f_0f0f != 0 && passed & 0xf0f0_f0f0_f0f0_f0f0 != 0);
        x.connected_passers = count(passed & (adjacent(passed) | pawn_attacks(passed, true)));
        x.lone = i32::from(p.count_ones() == 1 && foe == 0);
        x.bare = i32::from(p == 0);
        x.few = i32::from(p.count_ones() <= 1);
        x.two_up = i32::from(count(p) >= 2 + count(foe));
        x.extra_pieces = count(self.own & !(b.kings | b.pawns)) * count(p);
        x.weak_targets = count(them.pawns & !them.all & self.moves[3]);
        x.king_forward = i32::from(rel(self.own & b.kings) & 0xffff_ffff_0000_0000 != 0);

        for sq in Bitboard(p) {
            let r = sq.rank() as usize;
            let file = sq.file() as i32;
            let center = file.min(7 - file);
            x.pawn_rank[r - 1] += 1;
            x.center[0] += CENTRALITY[sq as usize];
            x.pawn_center_file += center;
            let du = us.distance(sq) as i32;
            let de = enemy.distance(sq) as i32;
            nearest = nearest.min(du);
            x.king_near_pawns += du;
            x.king_near_enemy += de;
            let target = Square::new(sq as u32 + 8);
            let king_file = (enemy.file() as i32 - file).abs();
            let du = us.distance(target) as i32;
            let de = enemy.distance(target) as i32;
            x.king_race += de - du;
            nearest_enemy = nearest_enemy.min(de);
            closest = closest.min(du);
            x.king_files_near += king_file;
            x.king_near_push += i32::from(de <= 1);
            x.king_escorting += i32::from(du <= 1);
            x.weak_flank += i32::from(king_file > 3);
            x.relative_rank += r as i32 * de;
        }
        x.enemy_nearest = nearest_enemy.min(7);
        x.own_nearest = closest.min(7);
        x.king_nearest = nearest.min(7);
        if passed != 0 {
            self.passers(b, them, white, passed, x);
        }
    }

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
            let du = us.distance(target) as i32;
            let de = enemy.distance(target) as i32;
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
            let runner = enemy.distance(prom) as usize > 7 - r;
            x.king_prom += weight * (enemy.distance(prom) as i32 - us.distance(prom) as i32);
            x.prom_king += i32::from(enemy.distance(prom) <= 1) * weight;
            x.prom_us += i32::from(us.distance(prom) <= 1) * weight;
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

    // Slider rays through the first blocker identify absolute pins and
    // discovered attacks. The pressure terms also account for defenders.
    fn tactics(&self, b: &EvalBoard, them: &Self, white: bool, x: &mut Weights) {
        let occ = Bitboard(self.own | them.own);
        let diag = attacks::bishop_attacks(them.king, occ).0;
        let straight = attacks::rook_attacks(them.king, occ).0;
        let lines = diag | straight;
        let diag2 = attacks::bishop_attacks(them.king, Bitboard(occ.0 & !diag)).0
            & self.own
            & (b.queens | b.bishops)
            & !diag;
        let straight2 = attacks::rook_attacks(them.king, Bitboard(occ.0 & !straight)).0
            & self.own
            & (b.queens | b.rooks)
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
        x.queen_exposed = count(lines) * i32::from(self.own & b.queens != 0);
        let major = them.own & (b.queens | b.rooks);
        let undefended = them.own & !them.all;
        let minor = them.own & (b.knights | b.bishops);
        let vulnerable = (major | minor) & (!them.moves[0]);
        let zones = them.zone | rel_shift(them.zone, !white);
        let defense = them.all & (!them.zone | them.twice);
        let weak = !(them.twice | them.moves[0]);
        let safe = !self.own & (!them.all | (self.twice & weak));
        let knight = attacks::knight_attacks(them.king).0;
        let [p, n, m, r, q, _] = self.moves;
        let checks = (knight & n) | (diag & m) | (straight & r) | (lines & q);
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
        x.queen_target = count((n | m | r | p) & them.own & b.queens);
        x.under_attack = count(self.all & vulnerable);
        x.threats = count(
            (p & (minor | major))
                | (major & (n | m))
                | (r & them.own & b.queens)
                | (undefended & self.all & !b.pawns),
        );
        x.double_threat = i32::from(x.threats >= 2);
        x.pressure = count(vulnerable & self.twice);
        x.restricted = count(self.twice & !them.twice & them.all & !them.moves[0]);
        x.pressure_pawn = count(them.pawns & self.all & !them.moves[0]);
        let rel = orient(white);
        let zone = rel(them.zone);
        let kf = FILE_A << (them.king.file() as u32);
        let shelter = files(zone);
        x.flank = count(self.all & shelter & rel(0xffff_ffff_0000_0000));
        x.king_file = i32::from(kf & them.pawns == 0);
        x.king_files = count((!files(them.pawns) & shelter) & 255);
        x.flank_files = count((!files(b.pawns) & shelter) & 255);
        x.home_shelter = count(them.pawns & shelter & rel(0x00ff_0000_0000_0000));
        x.near_shelter = count(them.pawns & shelter & rel(0x0000_ff00_0000_0000));
        x.close_storm = count(self.pawns & shelter & rel(0x00ff_ffff_0000_0000));
        x.pawn_levers = count(p & them.pawns & shelter);
        x.advanced_king = i32::from(them.x.king_rank >= 2);
        x.king_in_middle = i32::from(them.x.king_center_file == 3);
        x.at_home = i32::from(them.x.king_center_file < 2 && them.x.king_rank == 0);
        x.queen_flank = x.flank * i32::from(self.own & b.queens != 0);
        for sq in Bitboard((b.knights | b.bishops | b.rooks) & self.own) {
            let dist = sq.distance(them.king) as i32;
            x.tropism += dist;
            x.near_king += i32::from(dist <= 3);
        }
        x.defenders = count((b.knights | b.bishops | b.rooks) & them.own & zones);
    }

    fn terms(&self, b: &EvalBoard, them: &Self, white: bool) -> Weights {
        let mut x = self.x;
        self.pawns(b, them, white, &mut x);
        self.tactics(b, them, white, &mut x);

        let [p, n, bish, r, _, _] = self.moves;
        let targets = them.own & !b.kings;
        let pieces = targets & !b.pawns;
        let weak = !them.all | (self.twice & !them.twice & !them.moves[0]);
        let loose = targets & !them.all;
        x.pawn_threat = count(p & pieces);
        x.minor_threat = count((n | bish) & (b.rooks | b.queens) & pieces);
        x.rook_threat = count(r & pieces & b.queens);
        x.loose_pieces = count(pieces & !them.all);
        x.hanging = count(self.all & loose & pieces);
        x.weak_pawns = count(weak & them.pawns);
        x.threatened_pawns = count(them.pawns & self.all);
        x.overloaded = count(self.all & weak & them.all & pieces);
        let rel = orient(white);
        let free = rel(rel(self.pawns) << 8)
            & !(self.own | them.own | them.moves[0])
            & (self.all | !them.all);
        x.pawn_push = count(pawn_attacks(free, white) & pieces);
        for (i, pieces) in [b.pawns, b.knights, b.bishops, b.rooks, b.queens]
            .into_iter()
            .enumerate()
        {
            x.undefended[i] = count(pieces & loose);
            x.weak[i] = count(pieces & targets & weak & self.all);
        }
        let occupied = Bitboard(self.own | them.own);
        let diag = attacks::bishop_attacks(them.king, occupied).0;
        let line = attacks::rook_attacks(them.king, occupied).0;
        let checks = [
            attacks::knight_attacks(them.king).0,
            diag,
            line,
            diag | line,
        ];
        let safe = !self.own & (!them.all | (self.twice & !them.twice & !them.moves[0]));
        let mut all_checks = 0;
        for (i, check) in checks.into_iter().enumerate() {
            let moves = self.moves[i + 1];
            x.safe_mobility[i + 1] = count(moves & safe);
            x.checks[i] = count(moves & check & safe);
            all_checks |= moves & check;
        }
        x.safe_mobility[0] = count(free);
        x.safe_mobility[5] = count(self.zone & !self.own & !them.all);
        x.safe_checks = count(all_checks & safe);
        x.queen_contact = count(self.moves[4] & safe & them.zone);
        x.escapes = count(them.zone & !(them.own | self.all));
        x.king_pressure = count(self.all & them.zone);
        x.king_weak = count(self.all & them.zone & !them.twice);
        x.king_double = count(self.twice & them.zone);
        x.danger = x.attack_power * (x.king_pressure + x.king_weak);
        x.queen_danger = i32::from(self.own & b.queens != 0) * (x.king_pressure + x.king_weak);
        x.shelter = count(them.zone & them.pawns);
        x.open_file = count((them.zone & !files(them.pawns)) & rel(0xff00_0000_0000_0000));
        x.storm = count(self.pawns & (them.zone | rel(rel(them.zone) >> 8)));
        x.center_control = count(self.all & CENTER);
        x.space = count(self.all & rel(0xffff_ffff_0000_0000) & !them.moves[0]);
        x
    }
}

pub(super) fn features(b: &EvalBoard, white: bool) -> Features {
    let us = Side::new(b, white);
    let them = Side::new(b, !white);
    let mut a = us.terms(b, &them, white);
    let d = them.terms(b, &us, !white);
    // SEE and the routing material gap both use nominal pawn units.
    let see = See([1, 3, 3, 5, 9]);
    let won = see.capture_bonus(b, white, them.own & us.all, them.all);
    let lost = see.capture_bonus(b, !white, us.own & them.all, us.all);
    a.tempo = 1;
    a.in_check = i32::from(them.all & us.own & b.kings != 0);
    a.capture = won;
    a.capture_two = i32::from(won >= 2);
    a.capture_three = i32::from(won >= 3);
    a.capture_five = i32::from(won >= 5);
    a.capture_queen = i32::from(won >= 8);
    a.reply = lost;
    a.reply_piece = i32::from(lost >= 2);
    a.trade = won.min(lost);
    a.multiple = (a.hanging - 1).max(0);
    a.check_capture = won * a.in_check;
    a.stm_check = i32::from(a.safe_checks > 0);
    a.stm_king = a.king_pressure;
    a.stm_passer = a.passed_free;
    a.stm_promotion = a.promotion_safe;
    let material = |s: &Weights| {
        s.material
            .into_iter()
            .zip([1, 3, 3, 5, 9])
            .map(|(v, w)| v * w)
            .sum::<i32>()
    };
    let gap = material(&a) - material(&d);
    a.mat_gap = gap.signum();
    a.pawn_gap = (a.material[0] - d.material[0]).signum();
    a.strong_pawns = gap.signum()
        * if gap > 0 {
            a.material[0]
        } else {
            d.material[0]
        };
    a.low_pawns = gap.signum()
        * i32::from(
            if gap > 0 {
                a.material[0]
            } else {
                d.material[0]
            } == 0,
        );
    a.stm_threat = a.threats;
    a.stm_weak = a.overloaded;
    a.stm_checks = a.safe_checks;
    a.stm_multiple = a.double_threat;
    a.stm_check_type = a.check_types;
    a.stm_passer_safe = a.passer_safe;
    a.stm_passer_threat = d.passer_weak;
    a.stm_hanging = d.hanging;
    a.stronger = i32::from(gap > 0);
    a.gap_two = gap.signum() * i32::from(gap.abs() >= 2);
    a.gap_three = gap.signum() * i32::from(gap.abs() >= 3);
    a.gap_five = gap.signum() * i32::from(gap.abs() >= 5);
    let net = gap + won;
    a.corrected = net.signum();
    a.even = i32::from(net == 0);
    a.close = i32::from(net.abs() <= 1);
    a.extra_queen = gap * (a.material[4] + d.material[4]);
    a.extra_rook = gap * (a.material[3] + d.material[3]);
    a.imbalance = gap * (a.material[0] + d.material[0]);
    a.end_gap = net * (a.material[4] + d.material[4]);
    a.end_margin = net * (a.material[0] + d.material[0]);
    a.takes_pawn = i32::from(won == 1);
    a.recapture = i32::from(won > 0 && gap < 0);
    a.still_winning = net.signum() * i32::from(net.abs() >= 2);
    a.bad_capture = i32::from(won > 0 && lost > 0);
    let x = a.vector();
    let y = d.vector();
    Features {
        values: std::array::from_fn(|i| x[i] - y[i]),
        net,
        pawns: b.pawns.count_ones().min(4) as usize,
    }
}
