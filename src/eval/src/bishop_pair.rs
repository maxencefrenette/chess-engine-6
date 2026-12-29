use super::EvalBoard;

// Only positions with one bishop pair need a lookup. The pair holder's bishop
// count is implicit, and the opponent has zero or one bishop.
const CONFIGS: usize = 9 * 3 * 3 * 2;

#[derive(Clone, Copy)]
struct Material {
    pawns: usize,
    knights: usize,
    rooks: usize,
    queens: usize,
}

impl Material {
    fn count(b: &EvalBoard, side: u64) -> Self {
        let count = |pieces: u64| (side & pieces).count_ones() as usize;
        Self {
            pawns: count(b.pawns),
            knights: count(b.knights),
            rooks: count(b.rooks),
            queens: count(b.queens),
        }
    }

    fn index(self) -> usize {
        self.pawns + 9 * (self.knights + 3 * (self.rooks + 3 * self.queens))
    }

    const fn decode(i: usize) -> Self {
        Self {
            pawns: i % 9,
            knights: i / 9 % 3,
            rooks: i / 27 % 3,
            queens: i / 81,
        }
    }

    fn promoted(self) -> bool {
        self.knights > 2 || self.rooks > 2 || self.queens > 1
    }
}

// Each material configuration selects a bonus from the active evaluator.
#[derive(Clone, Copy)]
pub(super) struct Bonuses {
    pub few_pawns: i32,
    pub no_rooks: i32,
    pub no_enemy_bishop: i32,
    pub one_rook_vs_two: i32,
    pub equal_pawns: [i32; 4],
    pub unequal_pawns: i32,
    pub other: i32,
}

pub(super) const DEFAULTS: Bonuses = Bonuses {
    few_pawns: 20,
    no_rooks: 60,
    no_enemy_bishop: 190,
    one_rook_vs_two: 210,
    equal_pawns: [200, 180, 150, 120], // up to five, six, seven, eight per side
    unequal_pawns: 65,
    other: 125,
};

#[derive(Clone, Copy)]
enum Class {
    FewPawns,
    NoRooks,
    NoEnemyBishop,
    OneRookVsTwo,
    EqualPawns(u8),
    UnequalPawns,
    Other,
}

const fn classify(us: Material, them: Material, bishops: usize) -> Class {
    if us.pawns + them.pawns <= 2 {
        return Class::FewPawns;
    }
    if us.rooks + them.rooks == 0 {
        return Class::NoRooks;
    }
    if bishops == 0 {
        return Class::NoEnemyBishop;
    }
    if us.rooks == 1 && them.rooks == 2 {
        return Class::OneRookVsTwo;
    }
    // With otherwise equal pieces, the pair faces a bishop and an extra knight.
    if us.knights + 1 == them.knights && us.rooks == them.rooks && us.queens == them.queens {
        return if us.pawns == them.pawns {
            Class::EqualPawns(us.pawns.saturating_sub(5) as u8)
        } else {
            Class::UnequalPawns
        };
    }
    Class::Other
}

static TABLE: [[Class; CONFIGS * 2]; CONFIGS] = {
    let mut table = [[Class::Other; CONFIGS * 2]; CONFIGS];
    let mut i = 0;
    while i < CONFIGS {
        let mut j = 0;
        while j < CONFIGS {
            let us = Material::decode(i);
            let them = Material::decode(j);
            table[i][j] = classify(us, them, 0);
            table[i][j + CONFIGS] = classify(us, them, 1);
            j += 1;
        }
        i += 1;
    }
    table
};

impl Bonuses {
    pub(super) fn evaluate(&self, b: &EvalBoard, us: u64, them: u64) -> i32 {
        let ours = (b.bishops & us).count_ones();
        let theirs = (b.bishops & them).count_ones();
        let (pair, other, bishops, sign) = match (ours, theirs) {
            (2.., 0..=1) => (us, them, theirs as usize, 1),
            (0..=1, 2..) => (them, us, ours as usize, -1),
            _ => return 0,
        };
        let a = Material::count(b, pair);
        let b = Material::count(b, other);
        let class = if a.promoted() || b.promoted() {
            classify(a, b, bishops)
        } else {
            TABLE[a.index()][b.index() + bishops * CONFIGS]
        };
        sign * match class {
            Class::FewPawns => self.few_pawns,
            Class::NoRooks => self.no_rooks,
            Class::NoEnemyBishop => self.no_enemy_bishop,
            Class::OneRookVsTwo => self.one_rook_vs_two,
            Class::EqualPawns(i) => self.equal_pawns[i as usize],
            Class::UnequalPawns => self.unequal_pawns,
            Class::Other => self.other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_normal_material_counts_round_trip() {
        for i in 0..CONFIGS {
            let material = Material::decode(i);
            assert!(!material.promoted());
            assert_eq!(material.index(), i);
        }
    }
}
