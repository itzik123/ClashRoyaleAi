import pytest
"""Screen read every ~0.3 s; NeuralPolicy asks its net once per LSTM_STEP_S, as trained,
or at once on an enemy event (new enemy at row <= 17, any at row <= 12)."""
import torch

from live import mvp_loop
from live.decision import Decision


def stub_policy():
    p = mvp_loop.NeuralPolicy.__new__(mvp_loop.NeuralPolicy)
    p.torch = torch
    p._hx = p._cx = None
    p._last_commit = p._u = None
    p._near_n = 0
    p.enemy = (0, False)                        # (enemy cells at row <= 17, any at row <= 12)
    p._enemy_rows = lambda gs: p.enemy
    p.steps = []

    def step(gs, ready, now):
        if p._hx is None:
            p.reset_hidden()
        p._hx = p._hx + 1                       # what step_lstm_and_card would do
        p.steps.append(p._u)
        return Decision(None, mvp_loop.DEFAULT_TILE, "no-op")
    p._decide_step = step
    return p


def test_default_tick_is_the_trained_one_second():
    assert abs(1 / mvp_loop.DECISION_HZ - 1.0) < 1e-9
    assert not mvp_loop.WAKE
    assert mvp_loop.END_SCREEN_BOARDS / mvp_loop.DECISION_HZ >= 4.5   # still ~5 s of end screen


def test_calm_ticks_do_not_ask_the_net_so_one_step_per_second():
    p = stub_policy()
    outs = [p.decide(None, [], t) for t in (0.0, 0.3, 0.6, 0.9)]
    assert len(p.steps) == 1 and float(p._hx[0, 0]) == 1
    assert all(o.why == "no-op (wait)" for o in outs[1:])
    p.decide(None, [], 1.0)
    assert len(p.steps) == 2 and p.steps[1] != p.steps[0]


def test_no_early_wake_by_default():
    p = stub_policy()
    p.decide(None, [], 0.0)
    p.enemy = (2, True)
    p.decide(None, [], 0.3)
    assert len(p.steps) == 1


def test_a_new_enemy_on_our_side_wakes_the_net_at_once(monkeypatch):
    monkeypatch.setattr(mvp_loop, "WAKE", True)
    p = stub_policy()
    p.decide(None, [], 0.0)
    p.enemy = (2, False)
    p.decide(None, [], 0.3)
    assert len(p.steps) == 2
    p.decide(None, [], 0.6)                             # same enemies, not new: wait
    assert len(p.steps) == 2


def test_an_enemy_near_our_towers_wakes_every_tick(monkeypatch):
    monkeypatch.setattr(mvp_loop, "WAKE", True)
    p = stub_policy()
    p.decide(None, [], 0.0)
    p.enemy = (1, True)
    p.decide(None, [], 0.3)
    p.decide(None, [], 0.6)
    assert len(p.steps) == 3


def test_an_enemy_that_leaves_lets_the_next_one_count_as_new(monkeypatch):
    monkeypatch.setattr(mvp_loop, "WAKE", True)
    p = stub_policy()
    p.enemy = (1, False)
    p.decide(None, [], 0.0)
    p.enemy = (0, False)
    p.decide(None, [], 0.3)
    p.enemy = (1, False)
    p.decide(None, [], 0.6)
    assert len(p.steps) == 2


def test_a_new_match_commits_on_its_first_tick():
    p = stub_policy()
    p.decide(None, [], 0.0)
    p.reset_hidden()
    p.decide(None, [], 0.1)
    assert float(p._hx[0, 0]) == 1


def test_blank_slots_are_masked_before_the_card_is_sampled():
    """camp5_2330: 14-26% of draws went to a slot blank on screen and were skipped."""
    seen = {}

    class Stop(Exception):
        pass

    class Net:
        hand_size = 4

        def _tactical_rules(self):
            return _Calm()

        def extract_features(self, obs):
            return None, None, None

        def affordability_mask(self, obs):
            return torch.ones(1, 5, dtype=torch.bool)

        def step_lstm_and_card(self, feats, hc, mask):
            seen["mask"] = mask.clone()
            raise Stop

    class Enc:
        def encode(self, gs):
            return torch.zeros(3)

    p = mvp_loop.NeuralPolicy.__new__(mvp_loop.NeuralPolicy)
    p.torch, p.net, p.encoder, p._gate = torch, Net(), Enc(), None
    p._hx = p._cx = None
    p._brake_until = 0.0
    p.blank_slots = [0, 2]
    try:
        p._decide_step(None, [], 0.0)
    except Stop:
        pass
    assert seen["mask"][0].tolist() == [False, True, False, True, True]


class _Calm:
    def __init__(self, big=False, urgent=False):
        self.flags = {"big": torch.tensor([big]), "urgent": torch.tensor([urgent])}

    def _state(self, obs):
        return self.flags


@pytest.fixture(autouse=True)
def _brake_on(monkeypatch):
    monkeypatch.setattr(mvp_loop, "BRAKE_S", 2.0)   # off by default since 2026-12-12; these test the rule


def test_brake_is_off_by_default():
    import importlib, os
    assert os.environ.get("CLASH_BRAKE_S") or importlib.reload(mvp_loop).BRAKE_S == 0.0


def _brake_policy(elixir, cost, rules):
    seen = []

    class Net:
        hand_size = 4

        def _tactical_rules(self):
            return rules

        def extract_features(self, obs):
            return None, None, None

        def affordability_mask(self, obs):
            return torch.ones(1, 5, dtype=torch.bool)

        def step_lstm_and_card(self, feats, hc, mask):
            seen.append(mask.clone())
            logits = torch.tensor([[10.0, 0, 0, 0, 0]]).masked_fill(~mask, float("-inf"))
            return logits, None, None, None, (torch.zeros(1), torch.zeros(1))

        def elixir_from_obs(self, obs):
            return torch.tensor([elixir])

        def hand_costs_from_obs(self, obs):
            return torch.tensor([[cost, 3.0, 3.0, 3.0]])

        def cell_to_xy(self, cell):
            return torch.tensor(9), torch.tensor(10)

    class Enc:
        def encode(self, gs):
            return torch.zeros(3)

    p = mvp_loop.NeuralPolicy.__new__(mvp_loop.NeuralPolicy)
    p.torch, p.net, p.encoder, p._gate = torch, Net(), Enc(), None
    p._hx = p._cx = None
    p._u = 0.5
    p._brake_until = 0.0
    p._override_ids = set()
    p.masked_placement = lambda *a: torch.zeros(1, 4)
    return p, seen


def test_a_low_elixir_play_locks_further_plays_for_two_seconds():
    p, seen = _brake_policy(elixir=5.0, cost=3.0, rules=_Calm())
    assert p._decide_step(None, [], 10.0).slot == 0                          # leaves 2 < 4
    p.played(10.0)                                                           # the tap went out
    assert p._decide_step(None, [], 11.0).slot is None                       # braked
    assert seen[-1][0].tolist() == [False, False, False, False, True]
    assert p._decide_step(None, [], 12.1).slot == 0                          # lifted after 2 s


def test_a_pick_that_was_never_tapped_does_not_brake():
    p, _ = _brake_policy(elixir=5.0, cost=3.0, rules=_Calm())
    p._decide_step(None, [], 10.0)                                           # vetoed downstream: no played()
    assert p._decide_step(None, [], 10.5).slot == 0


def test_no_brake_with_elixir_to_spare_or_a_big_enemy_or_a_threat_at_the_tower():
    p, _ = _brake_policy(elixir=8.0, cost=3.0, rules=_Calm())
    p._decide_step(None, [], 10.0)
    p.played(10.0)
    assert p._decide_step(None, [], 10.5).slot == 0
    for rules in (_Calm(big=True), _Calm(urgent=True)):
        p, _ = _brake_policy(elixir=4.0, cost=3.0, rules=rules)
        p._decide_step(None, [], 10.0)
        p.played(10.0)
        assert p._decide_step(None, [], 10.5).slot == 0
