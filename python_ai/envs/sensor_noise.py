"""Domain randomisation: train on what the live loop sees, not the engine's view.

`SensorNoiseEnv` is `MicroRoyaleEnv` with team 0's returned observation
re-encoded through `models.perception_encoder` (the live path's encoder) from a
perception-like state: troops dropped and jittered by a tile, troop HP read
only half the time, the opponent's spend unmeasured and no opponent-cycle block
(live perception has none). Measured 2026-12-07: the same policy scored 0.646
vs the teacher on engine observations and 0.375 on SensorModel input.

Rewards are unaffected: shaping reads `info`, built from the engine before the
observation is replaced. Enabled per worker by CLASH_SENSOR_NOISE_FRAC.

Ramp: a noisy worker plays a whole episode perceived with probability
min(1, own episodes / ramp_episodes), so noise enters gradually and never
flickers inside one episode. Clean workers use this class too (noisy=False)
so both kinds print "[DR worker]" win rates for the run watchdog.

The critic still reads the same (perceived) observation as the actor: the net
shares one LSTM between them, so a perfect-information critic needs a second
input path and a second obs buffer (see the 2026-12-07 handoff notes).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

import clash_royale_env as E
from python_ai.envs.gym_wrapper import MicroRoyaleEnv
from python_ai.models import perception_encoder as enc

DROP = 0.15          # live detector misses
JITTER = 0.3         # chance a troop's tile is off by one
HP_RECALL = 0.5      # chance a damaged troop's HP is read at all
_EXTRA = E.ClashRoyaleEnv.EXTRA_SCALARS_START
_CENTRE = float(E.ARENA_CENTER_X)
#: Stage 12 (2026-12-10): team 0's action runs this many steps (1 s each) after
#: the policy chose it, as live server + tap + capture lag does (~1 s). The card
#: is kept by id, not slot: by then an earlier delayed play may have cycled the
#: hand. A card already gone, or one now unaffordable, is lost, as live.
ACTION_DELAY_STEPS = int(os.environ.get("CLASH_ACTION_DELAY_STEPS", "0"))
_NOOP = E.ClashRoyaleEnv.HAND_SIZE
_TOWER = {(0, 0): "own_king", (0, 1): "own_princess_left", (0, 2): "own_princess_right",
          (1, 0): "opp_king", (1, 1): "opp_princess_left", (1, 2): "opp_princess_right"}


class SensorNoiseEnv(MicroRoyaleEnv):
    def __init__(self, config=None, seed=None, noisy=True, ramp_episodes=1):
        super().__init__(config)
        self._rng = np.random.default_rng(seed)
        self._table = enc.card_table()
        self.noisy = bool(noisy)
        self.ramp_episodes = max(1, int(ramp_episodes))
        self._episodes = 0
        self._perceive_now = False
        self._dr_tally = {}
        self.action_delay = ACTION_DELAY_STEPS
        self._pending = []

    @property
    def noise_scale(self) -> float:
        return min(1.0, self._episodes / self.ramp_episodes) if self.noisy else 0.0

    def _note_mix_outcome(self, won):
        """Tallied by what THIS episode saw: engine ("clean") or perceived ("noisy")."""
        super()._note_mix_outcome(won)
        k = "noisy" if self._perceive_now else "clean"
        n, w = self._dr_tally.get(k, (0, 0))
        self._dr_tally[k] = (n + 1, w + int(won))
        if sum(v[0] for v in self._dr_tally.values()) >= 50:
            print("     [DR worker] scale %.2f  " % self.noise_scale + "  ".join(
                f"{k} {w_ / n_:.3f} ({n_})" for k, (n_, w_) in sorted(self._dr_tally.items())),
                flush=True)
            self._dr_tally = {}

    def _perceived(self, obs):
        g, rng = self.game, self._rng
        units, towers = [], {}
        for u in g.get_units():
            if u.tower:
                slot = 0 if u.symbol == "R" else (1 if u.x < _CENTRE else 2)
                towers[(u.team, slot)] = u
                continue
            if rng.random() < DROP:
                continue
            x, y = int(u.x), int(u.y)
            if rng.random() < JITTER:
                x = min(max(x + int(rng.integers(-1, 2)), 0), enc.BOARD_WIDTH - 1)
                y = min(max(y + int(rng.integers(-1, 2)), 0), enc.BOARD_HEIGHT - 1)
            row = self._table.get(int(u.card_id)) if u.card_id >= 0 else None
            frac = min(1.0, u.hp / row.max_hp) if row is not None and row.max_hp > 0 else 1.0
            if frac < 1.0 and rng.random() >= HP_RECALL:
                frac = 1.0
            units.append(SimpleNamespace(card_sim_id=int(u.card_id), team=int(u.team),
                                         tile_x=x, tile_y=y, hp_fraction=frac))
        tw = {}
        for (team, slot), name in _TOWER.items():
            t = towers.get((team, slot))
            dead = t is None or t.hp <= 0
            tw[name] = SimpleNamespace(
                destroyed=dead,
                hp_fraction=0.0 if dead else min(1.0, t.hp / g.get_tower_max_hp(team, slot)))
        gs = SimpleNamespace(
            units=tuple(units), my_elixir=float(g.get_elixir()),
            my_hand=tuple(int(c) for c in g.get_hand()),
            seconds_elapsed=g.get_current_tick() / enc.TICKS_PER_SECOND,
            my_elixir_spent=float(obs[_EXTRA + 1]) * enc.MAX_MATCH_ELIXIR,
            opp_elixir_spent=None, **tw)
        return enc.encode(gs).astype(obs.dtype, copy=False)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._perceive_now = self._rng.random() < self.noise_scale
        self._episodes += 1
        self._pending = []
        return (self._perceived(obs) if self._perceive_now else obs), info

    def _delayed(self, action):
        """Queue `action` (card held by id) and return the one due now."""
        slot = int(np.asarray(action["card_index"]).reshape(-1)[0])
        hand = list(self.game.get_hand())
        self._pending.append({
            "card_id": hand[slot] if 0 <= slot < len(hand) else None,
            **{k: float(np.asarray(v).reshape(-1)[0]) for k, v in action.items()
               if k != "card_index"}})
        if len(self._pending) <= self.action_delay:
            return {"card_index": _NOOP, "target_x": 0.0, "target_y": 0.0}
        due = self._pending.pop(0)
        cid, hand = due.pop("card_id"), list(self.game.get_hand())
        due["card_index"] = hand.index(cid) if cid in hand else _NOOP
        return due

    def step(self, action, skip_frames=10):
        if self.action_delay:
            action = self._delayed(action)
        obs, reward, terminated, truncated, info = super().step(action, skip_frames)
        if self._perceive_now:
            obs = self._perceived(obs)
        return obs, reward, terminated, truncated, info
