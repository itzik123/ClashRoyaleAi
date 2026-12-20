"""live/finisher.py: Log / Rocket on a confirmed nearly-dead enemy Princess Tower."""
from __future__ import annotations

from contracts import GameState, Phase, TowerObservation, UnitObservation
from live.finisher import LOG_ID, ROCKET_ID, Finisher

FULL = TowerObservation(1.0, True)
HAND = (LOG_ID, ROCKET_ID, 1, 2)


def tower(frac, measured=True):
    return TowerObservation(frac, measured)


def board(*units, hand=HAND, elixir=7.0, **towers) -> GameState:
    t = dict(own_king=FULL, own_princess_left=FULL, own_princess_right=FULL,
             opp_king=FULL, opp_princess_left=FULL, opp_princess_right=FULL)
    t.update(towers)
    return GameState(units=tuple(units), my_elixir=elixir, my_hand=tuple(hand),
                     seconds_elapsed=60.0, phase=Phase.SINGLE, **t)


def enemy(x, y):
    return UnitObservation(card_sim_id=1, unit_name="", team=1, tile_x=x, tile_y=y,
                           hp_fraction=1.0, hp_measured=True)


ALL = [0, 1, 2, 3]


def test_log_finishes_at_the_tower_centre():
    d = Finisher().decide(board(opp_princess_right=tower(0.011)), ALL, 0.0)
    assert d.slot == 0 and d.tile == (14, 27)


def test_rocket_finishes_inside_its_window_only():
    f = Finisher()
    d = f.decide(board(opp_princess_left=tower(0.10)), ALL, 0.0)
    assert d.slot == 1 and d.tile == (3, 27)
    assert Finisher().decide(board(opp_princess_left=tower(0.12)), ALL, 0.0) is None


def test_elixir_and_readiness_gate_each_spell():
    low = board(opp_princess_left=tower(0.10), elixir=5.9)
    d = Finisher().decide(low, ALL, 0.0)            # t1s_1243 g1: save the bar for the Rocket
    assert d.slot is None and "saving for Rocket" in d.why
    assert Finisher().decide(low, [0, 2, 3], 0.0) is None    # Rocket not ready: no hold
    assert Finisher().decide(board(opp_princess_left=tower(0.01), elixir=1.9), ALL, 0.0).slot is None
    # Log not ready (greyed): the Rocket still finishes a 1% tower.
    d = Finisher().decide(board(opp_princess_left=tower(0.01)), [1, 2, 3], 0.0)
    assert d.slot == 1


def test_unconfirmed_or_destroyed_towers_are_ignored():
    assert Finisher().decide(board(opp_princess_left=tower(0.01, measured=False)), ALL, 0.0) is None
    dead = TowerObservation(0.0, True, destroyed=True)
    assert Finisher().decide(board(opp_princess_left=dead), ALL, 0.0) is None


def test_emergency_blocks_rocket_but_not_log():
    danger = dict(own_princess_left=tower(0.10))
    rocket = board(enemy(4, 7), opp_princess_right=tower(0.10), **danger)
    assert Finisher().decide(rocket, ALL, 0.0) is None
    log = board(enemy(4, 7), opp_princess_right=tower(0.01), **danger)
    assert Finisher().decide(log, ALL, 0.0).slot == 0
    # Same low tower, no enemy near it: not an emergency.
    calm = board(enemy(14, 20), opp_princess_right=tower(0.10), **danger)
    assert Finisher().decide(calm, ALL, 0.0).slot == 1


def test_one_spell_per_tower_until_retarget():
    f = Finisher()
    gs = board(opp_princess_left=tower(0.01))
    assert f.decide(gs, ALL, 0.0).slot == 0
    assert f.decide(gs, ALL, 1.0) is None
    assert f.decide(gs, ALL, 6.0) is not None
    f.reset()
    assert f.decide(gs, ALL, 6.5) is not None
