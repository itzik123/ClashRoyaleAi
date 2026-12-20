"""Fixes from the live_hybrid_1220 loss (MuMu Training Camp, --policy hybrid).

1. The match clock: elixir phase from the engine's own schedule, never a copy.
2. HybridPolicy: the card head's log-prob is in the search prior, `overrides`
   counts only real overrides, `last_probs` is logged, Rocket reaches search.
3. One-frame enemy misreads neither release the bank nor fill the mirror's
   opponent deck; the deck is the confirmed, recent top 8.

Each case carries the control that the old behaviour fails.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from contracts import GameState, Phase, TowerObservation, UnitObservation

ASSETS = Path(__file__).parent / "assets"
FULL = TowerObservation(hp_fraction=1.0, hp_measured=True)
LOGBAIT = [132, 166, 145, 112, 72, 28, 30, 33]
ROCKET = 30


def board(*units, hand=(72, 30, 166, 28), elixir=9.0) -> GameState:
    t = dict(own_king=FULL, own_princess_left=FULL, own_princess_right=FULL,
             opp_king=FULL, opp_princess_left=FULL, opp_princess_right=FULL)
    return GameState(units=tuple(units), my_elixir=elixir, my_hand=tuple(hand),
                     seconds_elapsed=30.0, phase=Phase.SINGLE, **t)


def enemy(x, y, card=0, name="knight") -> UnitObservation:
    return UnitObservation(card_sim_id=card, unit_name=name, team=1, tile_x=x,
                           tile_y=y, hp_fraction=1.0, hp_measured=True)


# --- 1. match clock -------------------------------------------------------

def test_phase_schedule_is_the_engines(engine):
    from clock.match_clock import MatchClock, engine_phase_schedule
    from timebase import seconds_to_ticks
    sched = engine_phase_schedule(engine.elixir_multiplier_at_tick)
    for s in (0.0, 60.0, 119.9, 120.0, 150.0, 179.9, 180.0, 240.0):
        want = int(engine.elixir_multiplier_at_tick(seconds_to_ticks(s)))
        assert sched.phase_at(s).value == want, s
    clock = MatchClock(schedule=sched)
    clock.start_at(5_000.0)
    assert clock.phase(5_000.0 + 119_000) is Phase.SINGLE
    assert clock.phase(5_000.0 + 121_000) is Phase.DOUBLE
    assert clock.phase(5_000.0 + 181_000) is Phase.TRIPLE
    assert clock.elapsed_s(5_000.0 + 150_000) == pytest.approx(150.0)


def test_phase_schedule_follows_the_function_not_a_constant():
    from clock.match_clock import engine_phase_schedule
    sched = engine_phase_schedule(lambda t: 1.0 if t < 900 else (2.0 if t < 1500 else 3.0))
    assert (sched.double_elixir_at_s, sched.triple_elixir_at_s) == (90.0, 150.0)


# --- 3. persistence and the opponent deck -----------------------------------

def test_a_one_frame_enemy_is_dropped_and_a_persisting_one_kept():
    from live.hybrid_policy import PersistentEnemies
    p = PersistentEnemies()
    assert p.filter([enemy(14, 12)]) == []          # first sighting: not yet
    assert p.filter([]) == []                        # gone: was a misread
    assert p.filter([enemy(14, 12)]) == []
    kept = p.filter([enemy(14, 13)])                 # moved 1 tile: real
    assert len(kept) == 1


def _replay_1220(engine):
    from live.hybrid_policy import OpponentCards, PersistentEnemies
    from live.unit_to_card import card_id_for
    rows = json.loads((ASSETS / "live_hybrid_1220_enemies.json").read_text())["decisions"]
    persist, cards = PersistentEnemies(), OpponentCards()
    tops = {}
    for t, raw in rows:
        units = [enemy(x, y, card_id_for(n), n) for n, x, y in raw]
        cards.update(persist.filter(units), t)
        tops[t] = cards.top(t)
    return rows, tops


def test_1220_late_opponent_cards_enter_the_mirror_deck(engine):
    from live.unit_to_card import card_id_for
    rows, tops = _replay_1220(engine)
    ids = {n: card_id_for(n) for n in ("electro_wizard", "night_witch", "balloon",
                                       "minipekka", "musketeer", "firecracker",
                                       "battle_ram", "giant")}
    final = tops[rows[-1][0]]
    assert len(final) == 8
    for n in ("electro_wizard", "night_witch", "balloon", "minipekka", "giant"):
        assert ids[n] in final, n
    # Early one-off misreads never make it.
    for n in ("musketeer", "firecracker", "battle_ram"):
        assert all(ids[n] not in top for top in tops.values()), n
    # Night Witch and Balloon are in by 2:00, while it mattered.
    at_120 = tops[min(t for t, _ in rows if t >= 120.0)]
    assert ids["night_witch"] in at_120 and ids["balloon"] in at_120

    # Control: the old rule, the first 8 classes ever seen, misses all four.
    first8 = []
    for _t, raw in rows:
        for n, _x, _y in raw:
            if card_id_for(n) not in first8 and len(first8) < 8:
                first8.append(card_id_for(n))
    for n in ("electro_wizard", "night_witch", "balloon", "minipekka"):
        assert ids[n] not in first8, n


# --- 2. HybridPolicy priors, overrides, probs, Rocket ------------------------

class _Net:
    hand_size, board_width, board_height = 4, 18, 34

    def __init__(self, logits):
        import torch
        self.logits = torch.tensor([logits], dtype=torch.float32)

    def extract_features(self, obs):
        return None, None, None

    def step_lstm_and_card(self, feats, hc, mask):
        return self.logits, None, None, None, hc

    def affordability_mask(self, obs):
        return None


class _Neural:
    def __init__(self, logits, peak_cell=10 * 18 + 9):
        import torch
        self.torch = torch
        self.net = _Net(logits)
        self.encoder = SimpleNamespace(encode=lambda gs: np.zeros(4, np.float32))
        self.peak = peak_cell
        self.reset_hidden()

    def reset_hidden(self):
        self._hx = self.torch.zeros(1, 2)
        self._cx = self.torch.zeros(1, 2)

    def masked_placement(self, gs, obs, slot, card, embeds, smap):
        out = self.torch.zeros(1, 18 * 34)
        out[0, self.peak] = 5.0
        return out


class _Builder:
    def __init__(self, deck, opp_deck=None, **_kw):
        self.opp_deck = list(opp_deck or deck)
        env = SimpleNamespace(is_valid_placement=lambda *a: True)
        self._out = (env, SimpleNamespace(hand_set=True, hand_reason=""))

    def build(self, gs):
        return self._out


def _policy(engine, logits, scores_for):
    """A HybridPolicy whose search returns scores_for(cand) and records cands."""
    from live.hybrid_policy import HybridPolicy
    pol = HybridPolicy(_Neural(logits), LOGBAIT, builder_factory=_Builder,
                       tappable=lambda y: True)
    pol.seen_cands = []

    def search(env, cands, opp, t0):
        pol.seen_cands.append(list(cands))
        return [scores_for(c) for c in cands]
    pol._search = search
    return pol


def test_the_net_wanting_to_wait_is_not_overruled_by_rollout_noise(engine):
    # Net: no-op 95%. Search: the card looks 0.3 better. Old prior (0 for both)
    # played it; the card term (log 0.05/0.95 * 0.5 = -1.5) holds.
    noop_heavy = [0.0, -9.0, -9.0, -9.0, 2.95]
    pol = _policy(engine, noop_heavy, lambda c: 0.3 if c[1] is not None else 0.0)
    d = pol.decide(board(), None, 100.0)
    assert d.slot is None and "no-op" in d.why
    assert pol.stats.overrides == 0
    assert len(pol.last_probs) == 5 and sum(pol.last_probs) == pytest.approx(1.0)
    assert pol.last_probs[4] > 0.9


def test_overrides_count_only_a_changed_net_choice(engine):
    card0 = [3.0, -9.0, -9.0, -9.0, 0.0]
    agree = _policy(engine, card0, lambda c: 0.5 if c[0] == 0 else 0.0)
    d = agree.decide(board(), None, 100.0)
    assert d.slot == 0 and agree.stats.overrides == 0   # old code: 1

    disagree = _policy(engine, card0, lambda c: -5.0 if c[0] == 0 else 0.0)
    d = disagree.decide(board(), None, 100.0)
    assert d.slot is None and disagree.stats.overrides == 1


def _cluster(x=9, y=24):
    return [enemy(x, y), enemy(x + 1, y), enemy(x, y + 1)]


def test_rocket_reaches_search_only_with_a_target(engine):
    # Rocket (slot 1) is the net's least liked card: outside top_cards=3? Make
    # the top 3 the other three, so only the new rule can add it.
    logits = [2.0, -8.0, 1.5, 1.0, 0.0]

    with_target = _policy(engine, logits, lambda c: 0.0)
    with_target.decide(board(*_cluster()), None, 100.0)       # first sighting
    with_target._last_play = (-1e9, 0.0, 0.0)
    with_target.decide(board(*_cluster()), None, 101.5)       # persisted
    assert any(c[0] == 1 for c in with_target.seen_cands[-1])

    no_target = _policy(engine, logits, lambda c: 0.0)
    no_target.decide(board(), None, 100.0)
    no_target.decide(board(), None, 101.5)
    assert all(c[0] != 1 for cands in no_target.seen_cands for c in cands)

    poor = _policy(engine, logits, lambda c: 0.0)
    poor.decide(board(*_cluster(), elixir=5.0), None, 100.0)
    poor.decide(board(*_cluster(), elixir=5.0), None, 101.5)
    assert all(c[0] != 1 for cands in poor.seen_cands for c in cands)


def test_a_one_frame_enemy_does_not_release_the_bank(engine):
    logits = [3.0, -9.0, -9.0, -9.0, 0.0]
    pol = _policy(engine, logits, lambda c: 0.0)
    d = pol.decide(board(enemy(14, 12, name="goblin"), elixir=4.0), None, 100.0)
    assert "banking" in d.why                     # old code: threat -> searched
    d = pol.decide(board(enemy(14, 12, name="goblin"), elixir=4.0), None, 101.5)
    assert "banking" not in d.why                 # it persisted: a real threat


# --- the forced-card floor (Inferno under a heavy push, Rocket with a target) --

# BEST_A-like card head: no-op 0.95, Rocket 0.001, Inferno 0.006.
# Hand (72 Ice Spirit, 30 Rocket, 166 Hero Knight, 28 Inferno Tower).
BEST_A_LIKE = [float(np.log(p)) for p in (0.0215, 0.001, 0.0215, 0.006, 0.95)]
GIANT = 2           # cost 5: a heavy threat


def _gain(slot, value):
    return lambda c: value if c[0] == slot and c[1] is not None else 0.0


def _twice(pol, gs):
    """Two decisions on one board: the first only lets the enemies persist."""
    pol.decide(gs, None, 100.0)
    pol._last_play = (-1e9, 0.0, 0.0)
    return pol.decide(gs, None, 101.5)


@pytest.mark.parametrize("gain", [0.8, 1.5])
def test_rocket_with_a_target_beats_the_noop_on_a_real_gain(engine, gain):
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(1, gain)), board(*_cluster()))
    assert d.slot == 1, d.why


@pytest.mark.parametrize("gain", [0.8, 1.5])
def test_inferno_under_a_heavy_push_beats_the_noop_on_a_real_gain(engine, gain):
    gs = board(enemy(14, 12, card=GIANT, name="giant"))
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(3, gain)), gs)
    assert d.slot == 3, d.why


def test_the_floor_still_needs_more_than_noise(engine):
    # Same situations, rollout edge only +0.3: the no-op stands.
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(1, 0.3)), board(*_cluster()))
    assert d.slot is None, d.why
    gs = board(enemy(14, 12, card=GIANT, name="giant"))
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(3, 0.3)), gs)
    assert d.slot is None, d.why


def test_an_ordinary_or_unqualified_card_cannot_flip_the_noop(engine):
    # Ice Spirit (P 0.0215, top of the hand) with +0.3: no-op.
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(0, 0.3)), board(*_cluster()))
    assert d.slot is None, d.why
    # Inferno with no heavy threat (enemies far, cheap): no floor, no play,
    # even at +1.5.
    d = _twice(_policy(engine, BEST_A_LIKE, _gain(3, 1.5)), board(*_cluster()))
    assert d.slot is None, d.why
    # Rocket with no target: never a candidate.
    pol = _policy(engine, BEST_A_LIKE, _gain(1, 1.5))
    d = _twice(pol, board())
    assert d.slot is None and all(c[0] != 1 for cs in pol.seen_cands for c in cs)
