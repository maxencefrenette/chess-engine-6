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

// Hand-tuned against clipped search MAE, in Stockfish internal units.
const fn bonus(us: Material, them: Material, bishops: usize) -> i16 {
    if us.pawns + them.pawns <= 2 {
        return 20;
    }
    if us.rooks + them.rooks == 0 {
        return 60;
    }
    if bishops == 0 {
        return 190;
    }
    if us.rooks == 1 && them.rooks == 2 {
        return 210;
    }
    // With otherwise equal pieces, the pair faces a bishop and an extra knight.
    if us.knights + 1 == them.knights && us.rooks == them.rooks && us.queens == them.queens {
        return match (us.pawns, them.pawns) {
            (8, 8) => 120,
            (7, 7) => 150,
            (6, 6) => 180,
            (a, b) if a == b => 200,
            _ => 65,
        };
    }
    125
}

static TABLE: [[i16; CONFIGS * 2]; CONFIGS] = {
    let mut table = [[0; CONFIGS * 2]; CONFIGS];
    let mut i = 0;
    while i < CONFIGS {
        let mut j = 0;
        while j < CONFIGS {
            let us = Material::decode(i);
            let them = Material::decode(j);
            table[i][j] = bonus(us, them, 0);
            table[i][j + CONFIGS] = bonus(us, them, 1);
            j += 1;
        }
        i += 1;
    }
    table
};

pub(super) fn evaluate(b: &EvalBoard, us: u64, them: u64) -> i32 {
    let ours = (b.bishops & us).count_ones();
    let theirs = (b.bishops & them).count_ones();
    let (pair, other, bishops, sign) = match (ours, theirs) {
        (2.., 0..=1) => (us, them, theirs as usize, 1),
        (0..=1, 2..) => (them, us, ours as usize, -1),
        _ => return 0,
    };
    let a = Material::count(b, pair);
    let b = Material::count(b, other);
    let value = if a.promoted() || b.promoted() {
        bonus(a, b, bishops)
    } else {
        TABLE[a.index()][b.index() + bishops * CONFIGS]
    };
    sign * i32::from(value)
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
