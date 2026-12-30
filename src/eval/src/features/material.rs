use super::Weights;

#[inline(always)]
pub(super) fn balance(a: &mut Weights, d: &Weights, won: i32, lost: i32) -> i32 {
    let material = |s: &Weights| {
        s.material
            .into_iter()
            .zip([1, 3, 3, 5, 9])
            .map(|(v, w)| v * w)
            .sum::<i32>()
    };
    let gap = material(a) - material(d);
    a.mat_gap = gap.signum();
    a.pawn_gap = (a.material[0] - d.material[0]).signum();
    let strong_pawns = if gap > 0 {
        a.material[0]
    } else {
        d.material[0]
    };
    a.strong_pawns = gap.signum() * strong_pawns;
    a.low_pawns = gap.signum() * i32::from(strong_pawns == 0);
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
    net
}
