"""`--policy hybrid`: the trained net proposes, the simulator checks.

docs/ppo_handoff_and_live_search.md Part 2. Per decision:

1. Propose (net). One LSTM step on the perceived GameState, exactly
   NeuralPolicy's path. Candidates: the no-op plus the top `top_cards`
   affordable slots x their top `top_cells` legal cells, each with its prior
   log pi = log p(card) + log p(cell | card).
2. Check (simulator). Rebuild the mirror (live/mirror.py), then for every
   candidate: snapshot -> play it -> roll `rollout_s` seconds. Team 0's
   follow-ups come from OUR net (argmax, batched over candidates, LSTM state
   carried from the live step). Team 1 is played by the engine's own
   deck-agnostic HeuristicOpponent (`env.step` runs it every tick) holding the
   opponent cards perceived this match, padded with FILLER; never by our log
   bait net, which plays foreign cards badly.
3. Pick argmax(score + PRIOR_WEIGHT * prior), with
   score = tower swing + elixir trade + value head at the horizon, and
   prior = log p(card) - max log p(card) + log p(cell | card)
           - max_cell log p(cell | card),
   so the net's own argmax (a card's best cell, or the no-op) scores 0. The
   cell term is relative to the card's best cell: the raw joint log pi charges
   every play the spread of a 612-way placement head. The card term was
   missing until live_hybrid_1220, where the no-op and every card started
   level and search overrode the net on 31 of 31 plays. Inferno Tower under
   a heavy push and a Rocket with a target have their card term floored at
   FORCED_PRIOR_FLOOR, or the net's near-zero probability would veto them.
   Threat, the mirror and its opponent deck read only enemies that persisted
   one decision (PersistentEnemies, OpponentCards).
4. Budget. Over `budget_ms` mid-rollout -> abort and play the net's argmax;
   after an abort the next decisions search top-2 x 2 only.
5. Safety, as TeacherPolicy: hold when the hand could not be set in the mirror,
   the slot is not ready on screen, or the row is not tappable.

Not done here: Hero ability activation (the live loop does not actuate it
either) and the opponent's real elixir (the mirror assumes 5).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from live.decision import DEFAULT_TILE, Decision
from live.mirror import MirrorBuilder
from live.opponent_tracker import CONFIRM_FRAMES, DERIVED, SPAWNER_S, SPAWNERS

# shortcut: score weights are first guesses, not tuned; tune on recorded matches
# once the live loop has logs of hybrid decisions.
W_TOWER = 1.0 / 1000.0   # per tower HP point of swing (dealt - taken)
W_TRADE = 0.1            # per elixir of value (killed - lost)
W_VALUE = 1.0            # value head at the horizon
PRIOR_WEIGHT = 0.5
#: Card-head floor for a card the situation calls for (Inferno Tower when
#: `heavy`, Rocket with a target): BEST_A gives Rocket ~0.001 and Inferno
#: ~0.006, a -3.4 / -2.5 handicap that no rollout could beat. At this floor the
#: card still needs > -PRIOR_WEIGHT * FLOOR (0.5 = 500 tower HP) of rollout gain
#: over the no-op, so noise alone does not fire it.
FORCED_PRIOR_FLOOR = -1.0

# Live elixir discipline (live_2116: 37 of 38 plays from one slot, elixir >= 5
# on 1.8% of decisions, so Inferno Tower and Rocket never left the hand).
BANK_ELIXIR = 8.5          # with no threat, hold until this much is banked
THREAT_ROW = 18            # enemy units at or below this row (our half + bridge)
HEAVY_COST = 4             # an enemy unit this expensive is an Inferno target
PLAY_COOLDOWN_S = 1.3      # no second tap this soon (222-224 s: Ice Spirit x3)
DEBIT_S = 2.5              # subtract a played card's cost until the bar shows it
BARREL_RADIUS = 2.5        # Goblin Barrel only lands this close to an enemy tower
ROCKET_FINISH_HP = 540     # Rocket a tower at or under this
LOG_FINISH_HP = 100        # shortcut: Log crown damage at live levels unmeasured; measure, then set
CLUSTER_RADIUS = 2.0
CLUSTER_MIN = 3            # Rocket on troops only into this many enemy units
# shortcut: Princess Tower max at live level 16; use TowerHpTracker.maxima() once plumbed in
PRINCESS_MAX_HP = 4858

# One-frame misreads (live_hybrid_1220: a lone "goblin" at (14,12) at 10.4 s
# released the bank; 23 enemy classes against an 8-card deck).
#: An enemy counts only if some enemy stood this close on the previous decision
#: (~1 s apart; the fastest troops cover ~2.6 tiles/s).
PERSIST_RADIUS = 3.0
#: The mirror's opponent deck: classes seen on >= CONFIRM_FRAMES decisions,
#: ranked by sightings weighted exp(-age / OPP_TAU_S). A real deck cycles all 8
#: cards well inside this; an early misread that never recurs fades out.
OPP_TAU_S = 60.0

#: Pads the perceived opponent cards to a full deck for the mirror. Common,
#: non-Champion cards the heuristic plays sensibly.
FILLER = ("knight", "archers", "fireball", "zap", "musketeer", "valkyrie",
          "minions", "cannon", "skeletons", "arrows")


@dataclass
class HybridStats:
    decisions: int = 0
    plays: int = 0
    holds: int = 0
    hand_refused: int = 0
    not_ready: int = 0
    untappable: int = 0
    aborts: int = 0
    overrides: int = 0
    """Decisions where search picked something other than the net's argmax."""
    search_ms: list = field(default_factory=list)

    def summary(self) -> str:
        p50 = f"{float(np.median(self.search_ms)):.0f}" if self.search_ms else "-"
        p95 = f"{float(np.percentile(self.search_ms, 95)):.0f}" if self.search_ms else "-"
        return (f"decisions {self.decisions}, plays {self.plays}, holds "
                f"{self.holds}, hand refused {self.hand_refused}, not ready "
                f"{self.not_ready}, untappable {self.untappable}, search "
                f"overrode the net {self.overrides}, budget aborts "
                f"{self.aborts}; search p50 {p50} ms, p95 {p95} ms")


class PersistentEnemies:
    """Enemy units that also had an enemy within PERSIST_RADIUS one decision ago."""

    def __init__(self):
        self._prev: list[tuple[int, int]] = []

    def reset(self) -> None:
        self._prev = []

    def filter(self, units) -> list:
        enemies = [u for u in units if u.team == 1]
        r2 = PERSIST_RADIUS ** 2
        kept = [u for u in enemies if any((u.tile_x - x) ** 2 + (u.tile_y - y) ** 2 <= r2
                                          for x, y in self._prev)]
        self._prev = [(u.tile_x, u.tile_y) for u in enemies]
        return kept


class OpponentCards:
    """Which opponent cards the mirror's heuristic holds, by confirmed, recent
    sightings. Spawned children (a Night Witch's Bats) and derived bodies do not
    count as cards, as in live/opponent_tracker."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.hits: dict[int, list[float]] = {}
        self.spawner_t: dict[str, float] = {}
        self.refused: set[int] = set()

    def update(self, enemies, t: float) -> None:
        for u in enemies:
            if u.unit_name in SPAWNERS:
                self.spawner_t[u.unit_name] = t
        ids = set()
        for u in enemies:
            if u.card_sim_id < 0 or u.unit_name in DERIVED:
                continue
            if any(u.unit_name in kids and t - self.spawner_t.get(sp, -math.inf) <= SPAWNER_S
                   for sp, kids in SPAWNERS.items()):
                continue
            ids.add(int(u.card_sim_id))
        for c in ids:
            self.hits.setdefault(c, []).append(t)

    def top(self, t: float, n: int = 8) -> list[int]:
        score = {c: sum(math.exp(-(t - x) / OPP_TAU_S) for x in v)
                 for c, v in self.hits.items()
                 if len(v) >= CONFIRM_FRAMES and c not in self.refused}
        return [c for c, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


class HybridPolicy:
    """Implements the loop's `decide(gs, ready, now) -> Decision` interface.

    `neural` is a constructed mvp_loop.NeuralPolicy (its masks, encoder and
    LSTM state are reused); `deck` is our deck in simulator ids.
    """

    def __init__(self, neural, deck, budget_ms: float = 300.0,
                 rollout_s: int = 6, top_cards: int = 3, top_cells: int = 3,
                 builder_factory=MirrorBuilder, engine=None, tappable=None):
        import torch  # noqa: PLC0415
        self.torch = torch
        self.neural = neural
        self.net = neural.net
        self.deck = [int(c) for c in deck]
        self.budget_ms = float(budget_ms)
        self.rollout_s = int(rollout_s)
        self.top = (int(top_cards), int(top_cells))
        self.reduced = False
        self._factory = builder_factory
        self._engine = engine
        if tappable is None:
            from live.actuator import engine_row_is_tappable  # noqa: PLC0415
            tappable = engine_row_is_tappable
        self._tappable = tappable
        from python_ai.deck import _lookup  # noqa: PLC0415
        self._filler = [_lookup(n) for n in FILLER]
        self.opp_seen: list[int] = []
        self.persist = PersistentEnemies()
        self.opp_cards = OpponentCards()
        self.last_probs = None
        self.builder = self._make_builder()
        self.stats = HybridStats()
        self.last_gaps = None
        self._was_in_game = False
        from python_ai.deck import E  # noqa: PLC0415
        self._E = E
        self._last_play = (-1e9, 0.0, 0.0)   # (time, cost, elixir shown at play)
        lx, rx = float(E.ARENA_LEFT_LANE_X), float(E.ARENA_RIGHT_LANE_X)
        py = float(E.arena_princess_y(1))
        self._opp_towers = {"opp_princess_left": (lx, py), "opp_princess_right": (rx, py)}

    # -- lifecycle --------------------------------------------------------
    def on_screen_change(self, in_game: bool) -> None:
        if in_game and not self._was_in_game:
            self.neural.reset_hidden()
            self.opp_seen = []
            self.persist.reset()
            self.opp_cards.reset()
            self.reduced = False
            self.builder = self._make_builder()
            self._last_play = (-1e9, 0.0, 0.0)
        self._was_in_game = in_game

    def _opp_deck(self) -> list[int]:
        deck = list(self.opp_seen[:8])
        for c in self._filler:
            if len(deck) == 8:
                break
            if c not in deck:
                deck.append(c)
        return deck

    def _make_builder(self):
        kw = {"engine": self._engine} if self._engine is not None else {}
        return self._factory(self.deck, opp_deck=self._opp_deck(), **kw)

    def _refresh_opponent_deck(self, now: float) -> None:
        """Rebuild the mirror when the confirmed top-8 opponent cards change, so
        the heuristic holds the cards this opponent actually plays."""
        top = self.opp_cards.top(now)
        if set(top) == set(self.opp_seen):
            return
        before = list(self.opp_seen)
        self.opp_seen = top
        try:
            refusal = self._E.validate_deck_slots(self._opp_deck())
            if refusal:
                raise ValueError(refusal)
            self.builder = self._make_builder()
        except Exception:                                   # noqa: BLE001
            # An engine-refused card stays out for the rest of the match.
            self.opp_cards.refused |= set(top) - set(before)
            self.opp_seen = before

    # -- the decision -----------------------------------------------------
    def decide(self, gs, ready, now: float) -> Decision:
        torch, net, nn = self.torch, self.net, self.neural
        self.stats.decisions += 1
        if nn._hx is None:
            nn.reset_hidden()

        # Enemies that persisted one decision feed threat, the mirror and the
        # opponent deck; the net still sees the raw board, as it was trained.
        enemies = self.persist.filter(gs.units)
        self.opp_cards.update(enemies, now)
        self._refresh_opponent_deck(now)
        gs_mirror = replace(gs, units=tuple(u for u in gs.units if u.team != 1) + tuple(enemies))

        # 1. Propose. Always advances the LSTM, so the match history stays
        # whole even on a held decision.
        obs = torch.as_tensor(nn.encoder.encode(gs)).unsqueeze(0)
        info = self._E.get_card_info
        hand = [int(c) for c in gs.my_hand]
        name = [info(c)["name"] if c >= 0 else "" for c in hand]
        cost = [info(c)["cost"] if c >= 0 else 99.0 for c in hand]
        elixir = self._elixir(gs, now)
        threat = [u for u in enemies if u.tile_y <= THREAT_ROW
                  and not (u.card_sim_id >= 0 and info(u.card_sim_id)["is_building"])]
        heavy = len(threat) >= 3 or any(
            u.card_sim_id >= 0 and info(u.card_sim_id)["cost"] >= HEAVY_COST
            for u in threat)
        finish = self._finishers(gs, name, cost, elixir)
        with torch.no_grad():
            feats, embeds, smap = net.extract_features(obs)
            logits, _a1, _a2, _v, (nn._hx, nn._cx) = net.step_lstm_and_card(
                feats, (nn._hx, nn._cx), net.affordability_mask(obs))
            self.last_probs = torch.softmax(logits, -1)[0].tolist()
            lp_card = torch.log_softmax(logits, -1)[0]
            noop = net.hand_size
            # prior = log p(card) - log p(net's card) + log p(cell|card) - max_cell:
            # 0 for the net's own argmax, negative for everything it likes less,
            # so a wait the net wants is not undone by rollout noise.
            lp_top = float(lp_card.max())
            net_slot = int(lp_card.argmax())
            net_key = (noop, None) if net_slot == noop else None
            cands = [(noop, None, float(lp_card[noop]) - lp_top)] + finish
            n_cards, n_cells = (2, 2) if self.reduced else self.top
            slots = [int(s) for s in lp_card[:noop].argsort(descending=True)
                     if torch.isfinite(lp_card[s])][:n_cards]
            inferno = next((i for i, n in enumerate(name) if n == "Inferno Tower"), None)
            if heavy and inferno is not None and inferno not in slots:
                slots.append(inferno)
            # Rocket rarely makes the net's top cards; let the simulator judge it
            # whenever it is affordable and has a target.
            rocket = next((i for i, n in enumerate(name) if n == "Rocket"), None)
            if (rocket is not None and rocket not in slots and cost[rocket] <= elixir + 1e-6
                    and bool(self._allowed_cells(gs_mirror, "Rocket", torch.zeros(
                        net.board_width * net.board_height)).any())):
                slots.append(rocket)
            for slot in slots:
                if cost[slot] > elixir + 1e-6 or not torch.isfinite(lp_card[slot]):
                    continue
                card = torch.tensor([slot])
                lp_cell = torch.log_softmax(
                    nn.masked_placement(gs, obs, slot, card, embeds, smap), -1)[0]
                allowed = self._allowed_cells(gs_mirror, name[slot], lp_cell)
                if allowed is not None:
                    lp_cell = lp_cell.masked_fill(~allowed, float("-inf"))
                top = lp_cell.max()
                if not torch.isfinite(top):
                    continue
                lp_slot = float(lp_card[slot]) - lp_top
                if ((heavy and slot == inferno)
                        or (name[slot] == "Rocket" and allowed is not None and bool(allowed.any()))):
                    lp_slot = max(lp_slot, FORCED_PRIOR_FLOOR)
                if slot == net_slot:
                    net_key = (slot, int(lp_cell.argmax()))
                for cell in lp_cell.argsort(descending=True)[:n_cells]:
                    if torch.isfinite(lp_cell[cell]):
                        cands.append((slot, int(cell), lp_slot + float(lp_cell[cell] - top)))

        # Discipline gates, before the mirror (cheap holds).
        if now - self._last_play[0] < PLAY_COOLDOWN_S:
            return self._hold("hold: play cooldown")
        if not finish:
            if heavy and inferno is not None and elixir < cost[inferno]:
                return self._hold(f"hold: saving for Inferno ({elixir:.1f})")
            if not threat and elixir < BANK_ELIXIR:
                return self._hold(f"hold: banking ({elixir:.1f} < {BANK_ELIXIR})")

        # 2. The mirror.
        env, gaps = self.builder.build(gs_mirror)
        opp_deck = list(self.builder.opp_deck)
        self.last_gaps = gaps
        if not gaps.hand_set:
            self.stats.hand_refused += 1
            return self._hold(f"hold: hand not set ({gaps.hand_reason})")
        # The legality table is board-independent; a building can still overlap
        # one already standing. The mirror has the board, so ask it.
        w = net.board_width
        cands = [c for c in cands if c[1] is None or env.is_valid_placement(
            int(gs.my_hand[c[0]]), float(c[1] % w), float(c[1] // w), 0)]
        # The net's own choice if it survived the filters, else the best prior.
        net_pick = next((c for c in cands if (c[0], c[1]) == net_key), None)
        best_prior = net_pick or max(cands, key=lambda c: c[2])

        # 3. Check.
        t0 = time.perf_counter()
        scores = None if len(cands) == 1 else self._search(env, cands, opp_deck, t0)
        self.stats.search_ms.append((time.perf_counter() - t0) * 1000.0)
        if scores is None:
            pick, tag = best_prior, ("net argmax (over budget)"
                                     if len(cands) > 1 else "only the no-op")
        else:
            k = int(np.argmax([s + PRIOR_WEIGHT * c[2]
                               for s, c in zip(scores, cands)]))
            pick, tag = cands[k], f"search {scores[k]:+.3f}"
            if net_pick is not None and pick is not net_pick:
                self.stats.overrides += 1

        slot, cell, _ = pick
        if cell is None:
            return self._hold(f"no-op ({tag})")
        x, y = cell % net.board_width, cell // net.board_width
        if ready is not None and slot not in set(ready):
            self.stats.not_ready += 1
            return self._hold(f"hold: slot {slot} not ready on screen", (x, y))
        if not self._tappable(y):
            self.stats.untappable += 1
            return self._hold(f"hold: row {y} not tappable", (x, y))
        self.stats.plays += 1
        self._last_play = (now, cost[slot], float(gs.my_elixir))
        return Decision(slot, (x, y), f"hybrid slot {slot} card "
                                      f"{gs.my_hand[slot]} -> ({x},{y}) [{tag}]")

    def _elixir(self, gs, now) -> float:
        """The bar, minus the last play's cost until the bar shows the drop."""
        t, c, shown = self._last_play
        e = float(gs.my_elixir)
        if now - t < DEBIT_S and e > shown - c + 0.5:
            e = max(0.0, e - c)
        return e

    def on_placement_failed(self, slot: int) -> None:
        """The loop saw no slot change or elixir drop after our tap: the card was
        not played, so release the cooldown and the debit it is holding."""
        self._last_play = (-1e9, 0.0, 0.0)

    def _tower_hp(self, gs, key) -> float | None:
        t = getattr(gs, key)
        # Only a confirmed reading (tower_hp: numeral and bar agreed twice); an
        # unmeasured 0.0 from the stock bar reader must not trigger a finisher.
        return None if t.destroyed or not t.hp_measured else t.hp_fraction * PRINCESS_MAX_HP

    def _finishers(self, gs, name, cost, elixir) -> list:
        """Rocket / Log aimed at an enemy tower they can finish: always a candidate."""
        out, w = [], self.net.board_width
        for key, (tx, ty) in self._opp_towers.items():
            hp = self._tower_hp(gs, key)
            if hp is None:
                continue
            for slot, n in enumerate(name):
                if cost[slot] > elixir + 1e-6:
                    continue
                if n == "Rocket" and hp <= ROCKET_FINISH_HP:
                    out.append((slot, int(ty) * w + int(tx), 0.0))
                elif n == "The Log" and hp <= LOG_FINISH_HP:
                    out.append((slot, int(self._E.ARENA_BRIDGE_Y + 0.5) * w + int(tx), 0.0))
        return out

    def _allowed_cells(self, gs, card_name, lp_cell):
        """None = no restriction; else a bool mask over cells."""
        torch, w = self.torch, self.net.board_width
        if card_name not in ("Goblin Barrel", "Rocket"):
            return None
        n = lp_cell.shape[-1]
        xs = torch.arange(n) % w
        ys = torch.arange(n) // w
        mask = torch.zeros(n, dtype=torch.bool)
        alive = [(tx, ty) for k, (tx, ty) in self._opp_towers.items()
                 if not getattr(gs, k).destroyed]
        if card_name == "Goblin Barrel":
            if not alive:                     # both Princesses down: the King
                alive = [(float(self._E.ARENA_CENTER_X), float(self._E.arena_king_y(1)))]
            for tx, ty in alive:
                mask |= (xs - tx) ** 2 + (ys - ty) ** 2 <= BARREL_RADIUS ** 2
            return mask
        # Rocket: only a troop cluster, or a tower with enemy troops on it.
        info = self._E.get_card_info
        # Buildings are excluded: the detector reads Princess Towers as "tesla".
        enemy = [(u.tile_x, u.tile_y) for u in gs.units if u.team == 1
                 and not (u.card_sim_id >= 0 and info(u.card_sim_id)["is_building"])]
        for ux, uy in enemy:
            near = sum((vx - ux) ** 2 + (vy - uy) ** 2 <= CLUSTER_RADIUS ** 2
                       for vx, vy in enemy)
            if near >= CLUSTER_MIN:
                mask[int(uy) * w + int(ux)] = True
        for tx, ty in alive:
            near = sum((vx - tx) ** 2 + (vy - ty) ** 2 <= 2.5 ** 2 for vx, vy in enemy)
            if near >= 2:
                mask[int(ty) * w + int(tx)] = True
        return mask

    def _hold(self, why, tile=DEFAULT_TILE) -> Decision:
        self.stats.holds += 1
        return Decision(None, tile, why)

    def _search(self, env, cands, opp, t0):
        """Scores per candidate, or None when the budget ran out (and the next
        decisions search 2 x 2)."""
        torch, net = self.torch, self.net
        noop, width = net.hand_size, net.board_width
        snaps = [env.snapshot() for _ in cands]
        obs = []
        for s, (slot, cell, _) in zip(snaps, cands):
            if cell is None:
                r = s.step(noop, 0.0, 0.0, 10)
            else:
                r = s.step(slot, float(cell % width), float(cell // width), 10)
            obs.append(r.observation)
        n = len(cands)
        hx = self.neural._hx.expand(n, -1).clone()
        cx = self.neural._cx.expand(n, -1).clone()
        with torch.no_grad():
            for step in range(self.rollout_s):
                o = torch.as_tensor(np.asarray(obs, np.float32))
                feats, embeds, smap = net.extract_features(o)
                logits, _a1, _a2, value, (hx, cx) = net.step_lstm_and_card(
                    feats, (hx, cx), net.affordability_mask(o))
                if step == self.rollout_s - 1:
                    break                       # this step only reads the value
                cards = logits.argmax(-1)
                place = net.placement_given_card(hx, embeds, cards, o, smap)
                place = place.masked_fill(~net.placement_mask(o, cards),
                                          float("-inf")).argmax(-1)
                for i, s in enumerate(snaps):
                    if s.is_game_over():
                        continue
                    c = int(cards[i])
                    r = (s.step(noop, 0.0, 0.0, 10) if c >= noop else
                         s.step(c, float(place[i] % width),
                                float(place[i] // width), 10))
                    obs[i] = r.observation
                if (time.perf_counter() - t0) * 1000.0 > self.budget_ms:
                    self.stats.aborts += 1
                    self.reduced = True
                    return None
        out = []
        for i, s in enumerate(snaps):
            swing = s.get_tower_damage_dealt(0) - s.get_tower_damage_dealt(1)
            killed = sum(s.get_elixir_value_killed_by(c, 0) for c in self.deck)
            lost = sum(s.get_elixir_value_killed_by(c, 1) for c in set(opp))
            out.append(W_TOWER * swing + W_TRADE * (killed - lost)
                       + W_VALUE * float(value[i]))
        return out
