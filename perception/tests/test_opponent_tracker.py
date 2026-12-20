"""live/opponent_tracker.py: which enemy appearances are plays, and the bar they leave."""
from contracts import UnitObservation
from live.opponent_tracker import CONFIRM_FRAMES, OpponentTracker

COST = {"giant": 5.0, "witch": 5.0, "skeleton": 1.0, "goblin": 2.0, "spear_goblin": 2.0,
        "goblin_gang": 3.0, "pekka": 7.0, "minipekka": 4.0}
DT = 0.3     # frames this close keep every test inside the 1.5 s cluster window


def _u(name, x, y, team=1):
    return UnitObservation(card_sim_id=-1, unit_name=name, team=team, tile_x=x, tile_y=y,
                           hp_fraction=1.0, hp_measured=False)


def _tr():
    return OpponentTracker(COST.get)


def _seen(o, units, t):
    """The same frame CONFIRM_FRAMES times, so it counts."""
    for i in range(CONFIRM_FRAMES):
        v = o.update(units, t + i * DT)
    return v


def test_a_one_frame_misread_is_not_a_play():
    o = _tr()
    o.update([_u("pekka", 4, 10)], 0.0)
    o.update([], DT)
    assert o.plays == [] and o.value >= 5.0


def test_a_walking_giant_is_one_play_and_the_bar_regenerates():
    o = _tr()
    _seen(o, [_u("giant", 3, 28)], 0.0)
    for t in range(1, 5):
        o.update([_u("giant", 3, 28 - t)], float(t))
    assert len(o.plays) == 1
    assert abs(o.value - 4 / 2.8) < 0.05


def test_a_witchs_skeletons_and_our_own_units_are_free():
    o = _tr()
    _seen(o, [_u("witch", 8, 25), _u("knight", 4, 8, team=0)], 0.0)
    _seen(o, [_u("witch", 8, 24), _u("skeleton", 7, 23), _u("skeleton", 9, 23)], 3.0)
    assert [p[1] for p in o.plays] == ["witch"] and o.stats["spawned"] == 2


def test_goblins_and_spear_goblins_together_are_one_goblin_gang():
    o = _tr()
    _seen(o, [_u("goblin", 3, 20), _u("goblin", 4, 20), _u("spear_goblin", 3, 22)], 0.0)
    assert [p[1:] for p in o.plays] == [["goblin_gang", 3.0]]
    assert abs(o.value - (5 - 3 + 2 * DT / 2.8)) < 0.05


def test_a_renamed_body_is_not_a_second_play():
    o = _tr()
    _seen(o, [_u("giant", 3, 22)], 0.0)
    _seen(o, [_u("minipekka", 3, 21)], 1.0)                    # the detector renamed it
    assert len(o.plays) == 1 and o.stats["relabel"] == 1


def test_a_big_card_after_silence_resyncs_to_a_full_bar():
    o = _tr()
    _seen(o, [_u("goblin", 3, 22)], 0.0)
    o.update([], 6.0)
    v = _seen(o, [_u("pekka", 14, 25)], 6.5)
    assert abs(v - 3.0) < 0.05                                 # 10 - 7, at the confirming frame
    assert o.stats["resync"] == 1


def test_a_new_card_dropped_beside_a_live_one_is_booked():
    # One-pass matching let the new Mini P.E.K.K.A take the live Giant's track
    # as a "relabel", so it was never debited.
    o = _tr()
    _seen(o, [_u("giant", 3, 22)], 0.0)
    _seen(o, [_u("minipekka", 3, 21), _u("giant", 3, 22)], 1.0)
    assert [p[1] for p in o.plays] == ["giant", "minipekka"]


def test_a_play_confirmed_late_on_a_full_bar_gets_its_capped_regen_back():
    o = _tr()
    o.update([], 0.0)
    o.update([], 20.0)                                    # sat on 10
    _seen(o, [_u("minipekka", 8, 25)], 20.0)              # booked 2 frames after it landed
    assert abs(o.value - (10 - 4 + 2 * DT / 2.8)) < 0.05


def test_the_match_clock_sets_the_start_of_regen():
    o = _tr()
    assert abs(o.update([], 100.0, elapsed=2.8) - 6.0) < 0.01
