// These discriminants are part of the HCE1 weight format.
#[repr(usize)]
enum Tactic {
    Quiet = 0,
    InCheck = 1,
    WinPawn = 2,
    PawnThreat = 3,
    CanCheck = 4,
    CheckCapture = 5,
    WinPiece = 6,
    PieceThreat = 7,
}

#[repr(usize)]
enum Balance {
    Equal = 0,
    Ahead = 1,
    Behind = 2,
}

const TACTICS: usize = 8;
pub(crate) const EXPERTS: usize = 3 * TACTICS;

// SEE gains are in nominal pawn units. Check evasions take precedence
// over profitable captures, then threats, then available safe checks.
#[inline(always)]
pub(super) fn expert_index(in_check: bool, won: i32, lost: i32, checks: i32, net: i32) -> usize {
    use Tactic::*;
    let tactic = if in_check {
        if won > 0 { CheckCapture } else { InCheck }
    } else if won > 0 {
        if won >= 2 { WinPiece } else { WinPawn }
    } else if lost > 0 {
        if lost >= 2 { PieceThreat } else { PawnThreat }
    } else if checks > 0 {
        CanCheck
    } else {
        Quiet
    };
    let balance = match net.cmp(&0) {
        std::cmp::Ordering::Equal => Balance::Equal,
        std::cmp::Ordering::Greater => Balance::Ahead,
        std::cmp::Ordering::Less => Balance::Behind,
    };
    tactic as usize + TACTICS * balance as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_all_hce1_expert_slots() {
        let situations = [
            (false, 0, 0, 0),
            (true, 0, 3, 1),
            (false, 1, 3, 1),
            (false, 0, 1, 1),
            (false, 0, 0, 1),
            (true, 1, 3, 1),
            (false, 2, 3, 1),
            (false, 0, 2, 1),
        ];
        for (net, offset) in [(0, 0), (2, 8), (-1, 16)] {
            for (slot, (check, won, lost, checks)) in situations.into_iter().enumerate() {
                assert_eq!(expert_index(check, won, lost, checks, net), offset + slot);
            }
        }
    }
}
