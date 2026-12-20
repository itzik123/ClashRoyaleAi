"""Tactical action mask: rules on top of the legality masks, read from the observation.

Off unless CLASH_TACTICAL_MASK=1. When on, MicroRoyaleNet.affordability_mask and
placement_mask AND these in, so PPO rollouts, PPO updates (masks are recomputed
from the stored obs) and the live loop (mvp_loop calls the same two methods) all
see one rule set. Why (2026-12-08): the PPO spent every drop as it arrived
(held elixir ~2.4 vs pros' 5.6), Rocketed an empty river corner, and in the
live autopsy had 0-3 elixir for the whole Giant+Balloon push with Inferno
Tower in hand for 90 of 92 decisions, never affordable.

Rules (only rule 2b touches the wait column, and only when the Inferno column is
playable, so a row can't go all -inf):
  1. Neutral hold: no enemy unit at row <= THREAT_ROW and no ally troop at
     row >= CROSSING_ROW (a counter-push) -> no card while elixir < NEUTRAL_HOLD.
  2. Inferno reserve: a big or siege enemy at row <= BIG_ROW, Inferno in hand,
     no ally Inferno down, and nothing at row <= URGENT_ROW. Below Inferno's
     cost -> no card but Inferno (so only wait), so the bar can reach it; from its
     cost up to RESERVE_UNTIL -> Inferno (and wait) only, so the bar is not
     spent back under 5 first (live_111114: in hand 95% of decisions, played 0).
  2b. Forced Inferno (2026-12-10, live_231228: Inferno affordable for 199 ticks, never
     played, while a Giant took both towers): a big unit at row <= FORCE_ROW, Inferno
     in hand and playable, no ally Inferno, a legal cell in the Inferno box -> Inferno
     only, wait masked too.
  2c. Barrel floor (2026-12-10, camp5/camp3: mean elixir 2.1-2.7, raw Barrels at 3-4):
     no Goblin Barrel below BARREL_FLOOR, unless an ally troop is at row >= ESCORT_ROW
     (a counter-push to ride) or an enemy Princess Tower is under FINISH_FRAC of its hp.
  2d. (2026-12-11, uc_logbait_100_rules #17/#60) No Inferno in 1x elixir unless a big
      enemy is up (no pre-plant); no Ice Spirit below 3 elixir while saving for an
      Inferno and nothing is urgent.
  3. Rocket cells: a finisher on an enemy tower in Rocket range, a cluster of
     >= 2 enemy units worth >= CLUSTER_HP total hp, or an enemy unit and a tower
     in one blast. No such cell -> the Rocket card is masked.
     (#61/#63/#66) Tower + unit only from 2x elixir, where a Princess Tower at
     <= SPELL_CYCLE_FRAC is a target too (spell cycle); no blast that touches the
     live enemy King Tower unless it finishes the King.
  4. Goblin Barrel cells: within BARREL_RADIUS of a standing enemy tower; the King
     only once a Princess Tower is down (#30: never wake the King).
  5. Inferno Tower cells: the defence box INFERNO_X x INFERNO_Y.
"""
import os

import torch

ENABLED = os.environ.get("CLASH_TACTICAL_MASK", "0") == "1"
# 2026-12-12 clean baseline: by default only the minimal safety rules -- Rocket and Barrel
# only on a target (rules 3, 4) and a lane-aware Inferno box. CLASH_TACTICAL_FULL=1 brings
# back everything else (holds, reserves, floor, cushion, focus), as stages 13-15 trained.
FULL = os.environ.get("CLASH_TACTICAL_FULL") == "1"
# Minimal Inferno box (engine x, ours rows): left lane x 7-9, right 8-10, centre 8-9.
INFERNO_MIN_X = {"left": (7, 9), "right": (8, 10), "centre": (8, 9)}
INFERNO_MIN_Y = (10, 11)
NEUTRAL_HOLD = float(os.environ.get("CLASH_TACTICAL_HOLD", 7.5))
# 22 -> 19 (2026-12-08 night): a push still deep in the enemy half (rows 20-22)
# lifted the hold, and live_200620 held 2.25 elixir.
THREAT_ROW, CROSSING_ROW, URGENT_ROW = 19, 14, 9
BIG_HP_FRAC = 0.45        # of MAX_TROOP_HP (4256): ~1900 hp, P.E.K.K.A / Mega Knight class
# "Big" is channel 6 (an enemy building-targeter: Giant, Balloon, Golem, Lava
# Hound, Royal/Goblin/Electro Giant, Hog), a troop >= BIG_HP_FRAC, or an enemy building.
# 18 -> 26 (2026-12-10, camp5_2330: a Giant in our half found elixir < 5 on 94% of
# ticks): start saving as soon as it leaves the back of their half.
BIG_ROW, RESERVE_UNTIL = 26, 8.5
# An enemy building counts only near the bridge (X-Bow/Mortar siege), not a Furnace or
# Goblin Cage at home, which held every non-Inferno card (2026-12-11 audit).
BUILDING_BIG_ROW = 18
FORCE_ROW = 15   # rule 2b: a big unit this deep is in our half
# shortcut: "cluster worth >= 5 elixir" approximated by >= 2 units and >= 600 hp in the blast,
# since the observation carries hp per cell, not card cost; upgrade if Rockets still trade badly.
CLUSTER_UNITS, CLUSTER_HP = 2, 600.0
BARREL_RADIUS = 2.5
# 7.0 = Barrel 3 + the 4-elixir cushion (#1). CLASH_BARREL_FLOOR=0 turns rule 2c off (A/B evals).
BARREL_FLOOR = float(os.environ.get("CLASH_BARREL_FLOOR", 7.0))
# Rocket spell cycle from 2x: a Princess Tower at <= 1500 of a level-16 4858 (#61, guide).
SPELL_CYCLE_FRAC = 1500 / 4858
KING_HALF = 2.0           # King Tower half-width in tiles, for the no-graze ring (#66)
SPIRIT_MIN_ELIXIR = 3.0   # #60
# 2026-12-11 (#1 for every card, campU_1630: 0 blocks, mean elixir 2.16): with no enemy at
# row <= DEFEND_ROW, a play must leave CUSHION_1X (1x) / CUSHION_2X (2x/3x) elixir.
DEFEND_ROW, LEAK_ELIXIR = 15, 9.5
# 4.0 / 2.5 -> 3.0 / 1.5 (2026-12-12, t1s_1243: 4.55 elixir held, Barrel only 4-5 a game).
CUSHION_1X = float(os.environ.get("CLASH_CUSHION_1X", 3.0))
CUSHION_2X = float(os.environ.get("CLASH_CUSHION_2X", 1.5))
# Single-lane focus (t1s_1243: 186% / 96% / 90% split damage, no tower taken): with both
# Princess Towers up, one under FOCUS_BELOW of full and FOCUS_GAP below the other, Barrel
# and tower-hitting Rocket cells go to that tower only.
FOCUS_BELOW, FOCUS_GAP = 0.90, 0.05
ESCORT_ROW, FINISH_FRAC = 17, 0.2
# Inferno Tower goes in the centre, where both Princess Towers cover it and it
# pulls building-targeters off the lane (live_200620 put one at (2,14), on the bridge).
# 2026-12-09: x widened 6-11 -> 5-12 so a bridge-lane Balloon/Giant can be met at (5,11).
INFERNO_X, INFERNO_Y = (5, 12), (7, 12)


def _card_ids(name):
    """Every id with this name: Evolutions reuse the base name (the log-bait deck
    plays Evolution Goblin Barrel 132, not 109) and get_all_card_ids hides them."""
    import clash_royale_env as c  # noqa: PLC0415
    out = []
    for i in range(c.ClashRoyaleEnv.NUM_CARD_IDS):
        try:
            if c.get_card_info(i)["name"] == name:
                out.append(i)
        except Exception:  # noqa: BLE001 -- gaps in the registry
            pass
    return torch.tensor(out)


def _card_id(name):
    return int(_card_ids(name)[0])


class TacticalMask:
    def __init__(self, net):
        import clash_royale_env as c  # noqa: PLC0415
        from python_ai.advisors import card_probes  # noqa: PLC0415
        E = c.ClashRoyaleEnv
        self.net, self.H, self.W = net, net.board_height, net.board_width
        self.rocket, self.barrel, self.inferno = (_card_ids(n) for n in ("Rocket", "Goblin Barrel", "Inferno Tower"))
        self.inferno_cost = float(c.get_card_info(int(self.inferno[0]))["cost"])
        self.max_troop, self.max_bld = float(E.MAX_TROOP_HP), float(E.MAX_BUILDING_HP)
        # Not bound to Python; ClashEnv.h MAX_CELL_UNITS (count channel = units / 5).
        self.cell_units = float(getattr(E, "MAX_CELL_UNITS", 5.0))
        self.extra = net.spatial_size + 1 + net.hand_size + net.hand_size * net.num_card_ids
        rocket_r = float(card_probes.spell_radius(int(self.rocket[0])))
        self.rocket_tower_frac = float(card_probes.spell_tower_damage(int(self.rocket[0]))) / self.max_bld
        g = E([0] * 8, [0] * 8, 1)
        g.reset()
        # opp_hp is hp / MAX_BUILDING_HP, so "20% of a Princess Tower" is this.
        self.princess_finish = FINISH_FRAC * g.get_tower_max_hp(1, 1) / self.max_bld
        self.princess_full = g.get_tower_max_hp(1, 1) / self.max_bld
        self.cycle_frac = SPELL_CYCLE_FRAC * g.get_tower_max_hp(1, 1) / self.max_bld
        self.spirit = _card_ids("Ice Spirit")

        ys, xs = torch.meshgrid(torch.arange(self.H), torch.arange(self.W), indexing="ij")
        px, py = xs.reshape(-1).float(), ys.reshape(-1).float()   # placement points (integer coords)
        ex, ey = px + 0.5, py + 0.5                                # entity cell centres
        d2 = (px[:, None] - ex[None, :]) ** 2 + (py[:, None] - ey[None, :]) ** 2
        self.disc = (d2 <= rocket_r ** 2).float()                  # (cells, cells): placement -> board cell

        def tower(x, y):  # obs cell of a tower centre, and placement points near it
            return int(y) * self.W + int(x), (px - x) ** 2 + (py - y) ** 2
        # Enemy towers in extra-scalar order 6, 7, 8 = king, left, right.
        opp = [(c.ARENA_CENTER_X, c.arena_king_y(1)), (c.ARENA_LEFT_LANE_X, c.arena_princess_y(1)),
               (c.ARENA_RIGHT_LANE_X, c.arena_princess_y(1))]
        own = [(c.ARENA_CENTER_X, c.arena_king_y(0)), (c.ARENA_LEFT_LANE_X, c.arena_princess_y(0)),
               (c.ARENA_RIGHT_LANE_X, c.arena_princess_y(0))]
        self.opp_cell = torch.tensor([tower(*t)[0] for t in opp])
        self.opp_near_rocket = torch.stack([tower(*t)[1] <= rocket_r ** 2 for t in opp])     # (3, cells)
        self.opp_near_barrel = torch.stack([tower(*t)[1] <= BARREL_RADIUS ** 2 for t in opp])
        self.king_graze = tower(*opp[0])[1] <= (rocket_r + KING_HALF) ** 2
        self.not_tower = torch.ones(self.H * self.W, dtype=torch.bool)
        self.not_tower[self.opp_cell] = False
        self.not_tower[torch.tensor([tower(*t)[0] for t in own])] = False
        self.rows = py.long()
        self.inferno_zone = ((px >= INFERNO_X[0]) & (px <= INFERNO_X[1])
                             & (py >= INFERNO_Y[0]) & (py <= INFERNO_Y[1]))
        self.inferno_min = torch.stack([(px >= a) & (px <= b) & (py >= INFERNO_MIN_Y[0]) & (py <= INFERNO_MIN_Y[1])
                                        for a, b in (INFERNO_MIN_X[k] for k in ("left", "right", "centre"))])
        self.px = px

    @staticmethod
    def _is(ids, which):
        return torch.isin(ids, which.to(ids.device))

    def _state(self, obs):
        n = self.net
        B = obs.shape[0]
        sp = obs[:, :n.spatial_size].view(B, n.channels, self.H * self.W)
        nt = self.not_tower.to(obs.device)
        rows = self.rows.to(obs.device)
        e_troop = sp[:, 4:7].amax(1)
        e_bld = sp[:, 7] * nt
        enemy = (e_troop > 0) | (e_bld > 0)
        ally_troop = sp[:, 0:3].amax(1) > 0
        s = {
            "enemy": enemy,                                   # (B, cells); live wake-up reads it
            "threat": (enemy & (rows <= THREAT_ROW)).any(1),
            "urgent": (enemy & (rows <= URGENT_ROW)).any(1),
            "defend": (enemy & (rows <= DEFEND_ROW)).any(1),
            "crossing": (ally_troop & (rows >= CROSSING_ROW)).any(1),
            "big": ((((sp[:, 6] > 0) | (e_troop >= BIG_HP_FRAC)) & (rows <= BIG_ROW))
                    | ((e_bld > 0) & (rows <= BUILDING_BIG_ROW))).any(1),
            "big_in": (((sp[:, 6] > 0) | (e_troop >= BIG_HP_FRAC)) & (rows <= FORCE_ROW)).any(1),
            "escort": (ally_troop & (rows >= ESCORT_ROW)).any(1),
            "ally_inferno": ((sp[:, 3] * nt) > 0).any(1),
            "hp": e_troop * self.max_troop + e_bld * self.max_bld,
            "count": sp[:, 10] * self.cell_units * nt,   # towers sit in the count channel too
            "opp_hp": obs[:, self.extra + 6:self.extra + 9],
            # Scalar 9: elixir multiplier / 3, so 1x reads 1/3.
            "double": obs[:, self.extra + 9] > 0.5,
        }
        return s

    def _focus(self, s):
        """(B, 3) enemy towers (king, left, right) alive and not the off lane of a focus."""
        alive = s["opp_hp"] > 0
        if not FULL:
            return alive
        left, right = (s["opp_hp"][:, 1:3] / self.princess_full).unbind(1)
        both = alive[:, 1] & alive[:, 2]
        out = alive.clone()
        out[:, 2] &= ~(both & (left < FOCUS_BELOW) & (left <= right - FOCUS_GAP))
        out[:, 1] &= ~(both & (right < FOCUS_BELOW) & (right <= left - FOCUS_GAP))
        return out

    def rocket_cells(self, obs, s=None):
        s = s or self._state(obs)
        disc = self.disc.to(obs.device)
        value, units = s["hp"] @ disc.T, s["count"] @ disc.T                  # (B, cells)
        alive = self._focus(s)                                                 # (B, 3)
        near = self.opp_near_rocket.to(obs.device)                             # (3, cells)
        finish_t = alive & (s["opp_hp"] <= self.rocket_tower_frac)
        finish = (finish_t.float() @ near.float()) > 0
        dbl = s["double"][:, None]
        with_tower = (alive.float() @ near.float() > 0) & (units >= 1) & dbl
        low = alive.clone()
        low[:, 1:] &= s["opp_hp"][:, 1:] <= self.cycle_frac
        low[:, 0] = False
        spell_cycle = ((low.float() @ near.float()) > 0) & dbl
        cluster = (units >= CLUSTER_UNITS) & (value >= CLUSTER_HP)
        graze = self.king_graze.to(obs.device)[None, :] & alive[:, :1] & ~finish_t[:, :1]
        return (finish | with_tower | spell_cycle | cluster) & ~graze

    def barrel_cells(self, obs, s=None):
        s = s or self._state(obs)
        alive = s["opp_hp"] > 0
        target = self._focus(s)
        target[:, 0] &= ~alive[:, 1:].all(1)   # King only once a Princess Tower is down
        return target.float() @ self.opp_near_barrel.to(obs.device).float() > 0

    def card_mask(self, obs):
        """(B, hand+1) bool; the wait column is always True."""
        n, s = self.net, self._state(obs)
        elixir, costs, ids = n.elixir_from_obs(obs), n.hand_costs_from_obs(obs), n.hand_card_ids(obs)
        ok = torch.ones_like(costs, dtype=torch.bool)
        if not FULL:
            ok &= ~(self._is(ids, self.rocket) & ~self.rocket_cells(obs, s).any(1, keepdim=True))
            ok &= ~(self._is(ids, self.barrel) & ~self.barrel_cells(obs, s).any(1, keepdim=True))
            return torch.cat([ok, torch.ones_like(ok[:, :1])], dim=1)
        is_inferno = self._is(ids, self.inferno)
        reserve = s["big"] & is_inferno.any(1) & ~s["ally_inferno"] & ~s["urgent"]
        neutral = ~s["threat"] & ~s["crossing"] & (elixir < NEUTRAL_HOLD)
        # The hold never stops the Inferno a reserve is saving for.
        ok &= ~(neutral[:, None] & ~(reserve[:, None] & is_inferno))
        saving = reserve & (elixir < self.inferno_cost)
        ok &= ~(saving[:, None] & ~is_inferno)
        ready = reserve & (elixir >= self.inferno_cost) & (elixir < RESERVE_UNTIL)
        ok &= ~(ready[:, None] & ~is_inferno)
        ok &= ~(self._is(ids, self.rocket) & ~self.rocket_cells(obs, s).any(1, keepdim=True))
        ok &= ~(self._is(ids, self.barrel) & ~self.barrel_cells(obs, s).any(1, keepdim=True))
        ph = s["opp_hp"][:, 1:3]
        finishing = ((ph > 0) & (ph < self.princess_finish)).any(1)
        floor = (elixir < BARREL_FLOOR) & ~s["escort"] & ~finishing
        ok &= ~(self._is(ids, self.barrel) & floor[:, None])
        # All-card cushion. Exempt: defence, finishing, leak, the reserved Inferno, an
        # escorted Barrel (#25).
        cushion = torch.where(s["double"], CUSHION_2X, CUSHION_1X)
        free = s["defend"] | finishing | (elixir >= LEAK_ELIXIR)
        short = (elixir[:, None] - costs < cushion[:, None]) & ~free[:, None]
        short &= ~(reserve[:, None] & is_inferno) & ~(self._is(ids, self.barrel) & s["escort"][:, None])
        ok &= ~short
        ok &= ~(is_inferno & ~(s["double"] | s["big"])[:, None])
        saving_for = is_inferno.any(1) & ~s["ally_inferno"] & ~s["urgent"] & (elixir < SPIRIT_MIN_ELIXIR)
        ok &= ~(self._is(ids, self.spirit) & saving_for[:, None])
        force = self._force_inferno(obs, s, elixir, costs, is_inferno, ok)
        ok &= ~(force[:, None] & ~is_inferno)
        return torch.cat([ok, ~force[:, None]], dim=1)

    def _force_inferno(self, obs, s, elixir, costs, is_inferno, ok):
        """Rule 2b, (B,) bool. Only where the Inferno column itself stays playable and has
        a legal cell in its box, so blocking wait never empties a row."""
        force = s["big_in"] & is_inferno.any(1) & ~s["ally_inferno"] & (elixir >= self.inferno_cost)
        if not bool(force.any()):
            return force
        playable = (is_inferno & ok & (costs > 0) & (costs <= elixir[:, None] + 1e-6)).any(1)
        slot = is_inferno.float().argmax(1)
        box = (self.net.placement_mask(obs, slot) & self.inferno_zone.to(obs.device)).any(1)
        return force & playable & box

    def place_mask(self, obs, card_idx):
        """(B, cells) bool: the extra cell restriction for the chosen slot; all True
        unless it holds a Rocket, a Goblin Barrel or an Inferno Tower."""
        ids = self.net.hand_card_ids(obs)
        ids = torch.cat([ids, torch.full_like(ids[:, :1], -1)], dim=1)
        chosen = ids.gather(1, card_idx.view(-1, 1))
        out = torch.ones(obs.shape[0], self.H * self.W, dtype=torch.bool, device=obs.device)
        out = torch.where(self._is(chosen, self.rocket), self.rocket_cells(obs), out)
        out = torch.where(self._is(chosen, self.barrel), self.barrel_cells(obs), out)
        zone = self.inferno_zone.to(obs.device).expand_as(out) if FULL else self._inferno_lane(obs)
        return torch.where(self._is(chosen, self.inferno), zone, out)

    def _inferno_lane(self, obs):
        """(B, cells): the minimal Inferno box on the lane of the enemies in our half
        (row <= THREAT_ROW, mean x left or right of centre), the centre box with none."""
        s = self._state(obs)
        rows, px = self.rows.to(obs.device), self.px.to(obs.device)
        near = (s["enemy"] & (rows <= THREAT_ROW)).float()
        n = near.sum(1)
        mx = (near * px).sum(1) / n.clamp(min=1)
        which = torch.where(n == 0, 2, torch.where(mx < 8.5, 0, 1))
        return self.inferno_min.to(obs.device)[which]
