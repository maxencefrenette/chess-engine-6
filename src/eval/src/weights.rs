// Feature values and weights have the same shape and order.
macro_rules! terms {
    ($($name:ident),* ; $($array:ident:$len:literal),* $(,)?) => {
        #[derive(Default, Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
        // Preserve declaration order for the array view. Pod rejects padding.
        #[repr(C)]
        pub(super) struct Weights {
            // HCE1 starts with development. QLE1 uses pawn conversion terms.
            pub phase: [i32; 2],
            $(pub $name: i32,)*
            $(pub $array: [i32; $len],)*
        }

        pub(super) const N: usize = 2 + [$(stringify!($name)),*].len() $(+ $len)*;

        impl Weights {
            pub fn as_array(&self) -> &[i32; N] {
                bytemuck::must_cast_slice(std::slice::from_ref(self)).try_into().unwrap()
            }

            #[cfg(feature = "training")]
            pub fn vector(&self) -> [i32; N] {
                *self.as_array()
            }

            #[cfg(feature = "training")]
            pub fn from_vector(x: &[i32; N]) -> Self {
                bytemuck::cast_slice(x)[0]
            }
        }
    }
}

// Arrays follow pawn, knight, bishop, rook, queen, king order. Four-element
// arrays run from knight to queen. Pawn ranks run from the second to seventh.
terms! {
    bishop_pair, knight_pair, rook_pair, rook_open, rook_semi_open,
    rook_seventh, knight_outpost, bishop_outpost, king_rank, king_center_file, queen_distance,
    bishop_blocked, king_attackers, attack_power, connected_rooks,

    isolated, doubled, defended, phalanx, blocked_pawn, backward, pawn_islands, pawn_space,
    center_pawns, passed_connected, king_pawn_attacks, king_pawn_defense, both_wings,
    split_passers, connected_passers, lone, bare, few, two_up, extra_pieces, weak_targets,
    king_forward, pawn_center_file, king_near_pawns, king_near_enemy, king_race,
    king_files_near, king_near_push, king_escorting, weak_flank, relative_rank, passer_king,
    passer_escort, passer_enemy, passer_edge, passed_block, passer_rook_behind,
    passer_rook_attack, passed_advance, passed_protected, passed_path, passed_free, promotion,
    promotion_safe, king_prom, prom_king, prom_us, unstoppable, passer_safe, passer_delayed,
    passer_attacked, passer_weak, passer_defended, passer_advance, covered_path, defended_path,
    free_path, king_race_win, passer_rank_square, edge_promotion, blocked_by_enemy,
    passer_pawn_defense, rook_protects, rook_attacks, best_passer, next_passer, enemy_nearest,
    own_nearest, king_nearest,

    discovered, pinned, pinned_piece, pinned_twice, exposed, queen_exposed, unsafe_checks,
    holes, zone_pressure, safe_pressure, non_queen_defense, rook_battery, diag_battery,
    major_safe_checks, check_types, queen_target, under_attack, threats, double_threat,
    pressure, restricted, pressure_pawn, flank, king_file, king_files, flank_files,
    home_shelter, near_shelter, close_storm, pawn_levers, advanced_king, king_in_middle,
    at_home, queen_flank, tropism, near_king, defenders,

    pawn_threat, minor_threat, rook_threat, loose_pieces, hanging, weak_pawns, threatened_pawns,
    overloaded, pawn_push, safe_checks, queen_contact, escapes, king_pressure, king_weak,
    king_double, danger, queen_danger, shelter, open_file, storm, center_control, space,

    tempo, in_check, capture, capture_two, capture_three, capture_five, capture_queen, reply,
    reply_piece, trade, multiple, check_capture, stm_check, stm_king, stm_passer, stm_promotion,
    mat_gap, pawn_gap, strong_pawns, low_pawns, stm_threat, stm_weak, stm_checks, stm_multiple,
    stm_check_type, stm_passer_safe, stm_passer_threat, stm_hanging, stronger, gap_two,
    gap_three, gap_five, corrected, even, close, extra_queen, extra_rook, imbalance, end_gap,
    end_margin, takes_pawn, recapture, still_winning, bad_capture,
    check_takes, contact_mate, stm_contact_mate, queen_check, stm_queen_check, sell_check, double_loose,
    stm_passed_push, passer_queens, stm_passer_queens;
    material: 5,center: 6, pawn_rank: 6,passed_pawn: 6, mobility: 6, safe_mobility: 6, trapped: 4, attacks: 4, checks: 4,
    undefended: 5, weak: 5
}
