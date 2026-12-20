"""live/unit_stabilizer.py: side fix, enemy-tower ghosts, class flicker, King jumps."""
from dataclasses import replace

from contracts import TowerObservation, UnitObservation
from live.unit_stabilizer import TowerJumpGuard, UnitStabilizer

ALLY = {"goblin", "spear_goblin", "knight", "princess", "ice_spirit", "inferno_tower"}


def _u(name, team, x, y, badge=None, conf=0.9):
    return UnitObservation(card_sim_id=-1, unit_name=name, team=team, tile_x=x, tile_y=y,
                           hp_fraction=1.0, hp_measured=False, confidence=conf,
                           team_from_badge=badge)


def _stab():
    return UnitStabilizer(ALLY, lambda name: -1)


def _names(units):
    return [(u.unit_name, u.team) for u in units]


def test_blue_badge_near_our_play_is_ours_even_if_detector_says_enemy_minipekka():
    s = _stab()
    s.note_placement(100.0, 2, 11, "goblin")
    out = s.apply([_u("minipekka", 1, 3, 8, badge=0)], 104.0)
    assert _names(out) == [("goblin", 0)]


def test_enemy_push_through_our_defenders_keeps_its_side():
    s = _stab()
    s.apply([_u("giant", 1, 4, 15)], 98.0)          # it walked in over the bridge
    s.apply([_u("giant", 1, 4, 12)], 101.0)
    s.note_placement(100.0, 2, 11, "goblin")
    out = s.apply([_u("giant", 1, 4, 9), _u("balloon", 1, 2, 11, badge=1)], 104.0)
    assert sorted(_names(out)) == [("balloon", 1), ("giant", 1)]


def test_static_phantom_beside_enemy_tower_is_dropped_after_six_seconds():
    s = _stab()
    seen = [len(s.apply([_u("archer", 1, 12, 25)], float(t))) for t in (0, 1, 4, 5, 7, 9)]
    assert seen[:4] == [1, 1, 1, 1] and seen[-1] == 0


def test_a_unit_walking_past_the_enemy_tower_is_not_a_ghost():
    s = _stab()
    assert all(s.apply([_u("hog_rider", 1, 11, 27 - t)], float(t)) for t in range(8))


def test_class_flicker_is_voted_out_but_a_neighbour_keeps_its_class():
    s = _stab()
    for t, name in enumerate(["giant", "giant", "giant", "minipekka", "prince"]):
        out = s.apply([_u(name, 1, 4, 12 - t // 2), _u("balloon", 1, 2, 14 - t // 2)], float(t))
    assert sorted(_names(out)) == [("balloon", 1), ("giant", 1)]


def test_king_must_read_low_twice():
    g = TowerJumpGuard()
    full, low = TowerObservation(1.0, hp_measured=True), TowerObservation(0.02, hp_measured=True)

    class GS:  # the guard reads and replaces only the two King fields
        def __init__(self, k):
            self.own_king = k
            self.opp_king = full

    import live.unit_stabilizer as m
    real = m.replace
    m.replace = lambda gs, **kw: type("R", (), {**vars(gs), **kw})()
    try:
        assert g.apply(GS(full)).own_king.hp_fraction == 1.0
        assert g.apply(GS(low)).own_king.hp_fraction == 1.0          # one frame: held
        assert g.apply(GS(full)).own_king.hp_fraction == 1.0
        g.apply(GS(low))
        assert g.apply(GS(low)).own_king.hp_fraction == 0.02         # twice: real
    finally:
        m.replace = real
    assert replace  # imported for symmetry with the module under test


def test_an_enemy_that_appears_in_the_middle_of_our_half_is_not_shown_until_it_moves():
    s = _stab()
    assert s.apply([_u("minipekka", 1, 5, 8)], 0.0) == ()           # live_195132: a dropped mace
    assert s.apply([_u("minipekka", 1, 5, 8)], 1.0) == ()
    assert _names(s.apply([_u("minipekka", 1, 5, 10)], 2.0)) == [("minipekka", 1)]   # it walked


def test_an_enemy_walking_in_from_the_bridge_is_kept_on_our_half():
    s = _stab()
    for t, y in enumerate((17, 15, 13, 11, 9)):
        assert _names(s.apply([_u("giant", 1, 3, y)], float(t))) == [("giant", 1)]


def test_a_red_badge_or_a_fallen_lane_tower_or_a_flier_lets_it_appear():
    assert _stab().apply([_u("knight", 1, 5, 8, badge=1)], 0.0)
    assert _stab().apply([_u("bat", 1, 13, 10)], 0.0)
    pocket = {(3.0, 6.0): False}
    # minipekka, not knight: a badgeless knight born on our half is ours (closed world)
    assert _stab().apply([_u("minipekka", 1, 4, 12)], 0.0, pocket)
    assert _stab().apply([_u("minipekka", 1, 4, 8)], 0.0, pocket) == ()  # below the pocket


def test_a_still_melee_enemy_with_no_badge_and_no_one_to_fight_is_debris():
    s = _stab()
    for t, y in enumerate((17, 15, 13)):
        s.apply([_u("minipekka", 1, 7, y)], float(t))
    assert s.apply([_u("minipekka", 1, 7, 13)], 5.0) == ()           # still 3 s: debris
    s2 = _stab()
    for t, y in enumerate((17, 15, 13)):
        s2.apply([_u("minipekka", 1, 7, y)], float(t))
    assert s2.apply([_u("minipekka", 1, 7, 13), _u("knight", 0, 7, 12)], 5.0)   # fighting


def test_nothing_but_a_building_stands_inside_a_living_tower():
    s = _stab()
    assert s.apply([_u("minipekka", 1, 3, 26)], 0.0) == ()           # the enemy tower itself
    assert s.apply([_u("knight", 1, 14, 7)], 0.0) == ()              # our own tower
    assert _stab().apply([_u("knight", 1, 14, 26)], 0.0, {(14.0, 27.0): False})


def test_a_static_read_on_our_own_tower_top_is_a_ghost_unless_it_has_a_red_badge():
    s = _stab()
    s.apply([_u("archer", 1, 14, 11)], -1.0)                         # walked in, so not a phantom
    seen = [len(s.apply([_u("archer", 1, 14, 8)], float(t))) for t in (0, 1, 4, 5, 7, 9)]
    assert seen[-1] == 0
    s2 = _stab()
    s2.apply([_u("archer", 1, 14, 11)], -1.0)
    seen = [len(s2.apply([_u("archer", 1, 14, 8, badge=1)], float(t))) for t in (0, 1, 4, 5, 7, 9)]
    assert all(seen)


def _c(name, team, x, y, colour):
    return replace(_u(name, team, x, y), team_from_color=colour)


def test_a_side_flip_continues_the_track_and_the_colour_holds_its_side():
    s = _stab()
    for t in range(3):
        assert _names(s.apply([_c("goblin", 0, 3, 9, 0)], float(t))) == [("goblin", 0)]
    out = s.apply([_c("minipekka", 1, 3, 9, None)], 3.0)    # detector flips side and class
    assert _names(out) == [("goblin", 0)]


def test_closed_world_an_ally_track_never_carries_an_enemy_class():
    s = _stab()
    assert s.apply([_c("minipekka", 0, 5, 8, None)], 0.0) == ()   # an enemy now, so a phantom
    assert s.stats["closed_world_to_enemy"] == 1
    s2 = _stab()                                             # blue above it, no play of ours near
    assert s2.apply([_c("minipekka", 0, 5, 8, 0)], 0.0) == ()
    s3 = _stab()
    s3.note_placement(0.0, 5, 8, "spear_goblin")
    assert _names(s3.apply([_c("minipekka", 0, 5, 8, 0)], 0.5)) == [("spear_goblin", 0)]


def test_red_above_the_box_makes_an_enemy_on_our_half():
    s = _stab()                                  # one red read only ties prior + detector
    s.apply([_c("knight", 0, 6, 9, 1)], 0.0)
    assert _names(s.apply([_c("knight", 0, 6, 9, 1)], 1.0)) == [("knight", 1)]


def test_minipekka_on_our_barrel_wreck_is_dropped_but_a_real_one_is_kept():
    """tickab_1204: the wreck where our Barrel landed read 'minipekka 0.51'."""
    s = _stab()
    s.apply([_u("giant", 1, 9, 22)], 99.0)                            # a parent nearby: not a phantom
    s.note_impact(100.0, 9, 21)
    assert _names(s.apply([_u("minipekka", 1, 10, 21, conf=0.8)], 101.0)) == []    # on the wreck
    s = _stab()
    s.apply([_u("giant", 1, 9, 22)], 99.0)
    assert _names(s.apply([_u("minipekka", 1, 9, 20, conf=0.5)], 101.0)) == []     # weak, no badge
    s = _stab()
    s.apply([_u("giant", 1, 9, 22)], 99.0)
    out = s.apply([_u("minipekka", 1, 9, 20, conf=0.5, badge=1)], 101.0)          # red badge: real
    assert ("minipekka", 1) in _names(out)


def test_king_reading_higher_is_held_until_it_repeats():
    """A hit flash whitens the bar for a frame or two and reads as "no bar" = full
    (argmax_1434_g2 t185). A King never heals, so a rise must hold KING_RISE_READS."""
    from live.unit_stabilizer import KING_RISE_READS
    g = TowerJumpGuard()
    low, full = TowerObservation(0.6, hp_measured=True), TowerObservation(1.0, hp_measured=True)

    class GS:
        def __init__(self, k):
            self.own_king = full
            self.opp_king = k

    import live.unit_stabilizer as m
    real = m.replace
    m.replace = lambda gs, **kw: type("R", (), {**vars(gs), **kw})()
    try:
        g.apply(GS(low))
        for _ in range(KING_RISE_READS - 1):
            assert g.apply(GS(full)).opp_king.hp_fraction == 0.6
        assert g.apply(GS(low)).opp_king.hp_fraction == 0.6   # the count restarts
        for _ in range(KING_RISE_READS - 1):
            g.apply(GS(full))
        assert g.apply(GS(full)).opp_king.hp_fraction == 1.0  # held that long: real (a new match)
    finally:
        m.replace = real


def test_low_confidence_reading_only_continues_a_track_or_our_fresh_play():
    """2026-12-16: with CRBAB_LOW_CONF the detector emits boxes under 0.3; one may not start a unit."""
    s = _stab()
    assert s.apply([_u("giant", 1, 4, 20, conf=0.2)], 100.0) == ()          # nothing to continue
    s.apply([_u("giant", 1, 4, 20)], 101.0)
    assert _names(s.apply([_u("giant", 1, 4, 19, conf=0.2)], 102.0)) == [("giant", 1)]
    s.note_placement(103.0, 3, 8, "knight")
    assert _names(s.apply([_u("knight", 0, 3, 8, conf=0.2)], 104.0)) == [("knight", 0)]
    assert s.apply([_u("knight", 0, 12, 4, conf=0.2)], 104.0) == ()        # ours but nowhere near a play


def test_coasting_reports_a_seen_unit_through_a_short_detector_gap_only():
    s = UnitStabilizer(ALLY, lambda name: -1, coast_s=1.0)
    s.apply([_u("giant", 1, 4, 20)], 100.0)
    s.apply([_u("giant", 1, 4, 19)], 100.2)
    assert _names(s.apply([], 100.8)) == [("giant", 1)]                    # gap of 0.6 s
    assert s.apply([], 101.4) == ()                                         # 1.2 s since last seen
    one = UnitStabilizer(ALLY, lambda name: -1, coast_s=1.0)
    one.apply([_u("giant", 1, 4, 20)], 100.0)
    assert one.apply([], 100.4) == ()                                       # seen once: no coasting
    off = _stab()                                                           # default: off
    off.apply([_u("giant", 1, 4, 20)], 100.0)
    off.apply([_u("giant", 1, 4, 19)], 100.2)
    assert off.apply([], 100.8) == ()
