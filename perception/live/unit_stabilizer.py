"""Per-frame unit detections -> a steadier board for the mirror.

Three failure modes measured in live_182336 (2026-12-08, Training Camp), each
fixed here in one pass over the adapter's units:

  side     our own Goblin Gang at (3,8) read as an ENEMY minipekka while the
           Giant+Balloon push hit our left tower; CRBAB's side model and its
           class both wrong. Fix: an "enemy" near one of OUR recent placements
           is ours when its level badge is blue (or, with no badge, when its
           class is one our deck plays); an "ally" whose class is not in our
           deck is an enemy unless the blue badge or a placement says ours.
  ghost    a minipekka "stood" at (13,26)/(15,26) beside the enemy right tower
           for ~30 s; nothing was there. Fix: an enemy non-building track that
           has not moved for GHOST_S seconds within GHOST_RADIUS of an enemy
           tower is dropped.
  flicker  one Giant/Balloon pair read giant -> balloon -> minipekka -> prince
           second to second. Fix: nearest-neighbour tracks per side, and the
           class is the confidence-weighted vote of the last VOTES readings.

  phantom  (live_195132) 43 "minipekka" reads, almost none real: a dropped
           mace on our half, our own tower and its rubble, the enemy towers.
           Fixes: an enemy that first appears in the middle of our half, with
           no enemy track nearby to have walked or spawned it there, is not
           shown until it moves (troops cannot be deployed there while that
           lane's Princess Tower stands); a melee-class enemy that stands still
           with no red badge and nothing to fight is debris; nothing that is not
           a building stands inside a living tower's footprint.

  identity (2026-12-09) each track carries a TrackIdentity: a birth-side
           prior (+-BIRTH_PRIOR, above/below the river), the badge-hue reads
           from the strip just above its box (x COLOUR_WEIGHT, last
           IDENTITY_WINDOW frames) and the detector's accumulated side votes.
           Its sign is the track's team, so one frame's side flip no longer
           starts a new unit. Closed world: an ally track may only carry a
           class our deck puts down; a track with none is an enemy, unless its
           colour says ours, then it is dropped.

`TowerJumpGuard` holds a single-frame King collapse (own_king read 0.02 on
two screen-transition frames, then 1.0 again) until a second frame agrees.
"""
from __future__ import annotations

import os
from collections import Counter, deque
from dataclasses import dataclass, field, replace

# Engine tile coordinates of the enemy towers (ArenaLayout.h: lanes 3.0 / 14.0,
# centre 8.5, enemy Princess y 27.0, King y 30.5). Perception may not import the
# engine bindings, so these are restated with their source named.
ENEMY_TOWERS = ((3.0, 27.0), (14.0, 27.0), (8.5, 30.5))
OWN_TOWERS = ((3.0, 6.0), (14.0, 6.0), (8.5, 2.5))      # own King y 2.5
TOWER_HALF = 1.5            # a Crown Tower's footprint half-width (engine radius 1.5)
# Our half: an enemy troop first seen at or below this row walked or was
# spawned there. With that lane's Princess Tower down, the enemy may deploy in
# the pocket down to POCKET_ROW. shortcut: pocket depth restated from the real
# game (about four rows past the river), upgrade if the engine binds it.
OUR_HALF_ROW, POCKET_ROW, LANE_SPLIT_X = 14, 11, 8.5
PARENT_RADIUS = 4.0         # an enemy track this close may have walked/spawned it
# Cards that put enemy bodies anywhere: Miner, Goblin Barrel, Graveyard, Drill, Royal Delivery.
SPAWN_ANYWHERE = frozenset({"miner", "goblin", "skeleton", "goblin_drill", "royal_recruit"})
# Fliers cross from the bridge to our tower between two samples (live_195132's
# Bats), so they often have no track behind them; debris misreads are ground classes.
AIR = frozenset({"bat", "minion", "minion_horde", "mega_minion", "balloon", "baby_dragon",
                 "inferno_dragon", "electro_dragon", "skeleton_dragon", "lava_hound",
                 "lava_pup", "phoenix", "flying_machine"})
PHANTOM_MOVE = 1.5          # a phantom that moves this far was a real unit after all
# Melee classes stand still only while hitting something next to them.
STILL_SUSPECT = frozenset({"minipekka", "knight", "prince", "dark_prince", "valkyrie",
                           "mega_knight", "pekka", "barbarian", "lumberjack", "bandit"})
STILL_S, STILL_MOVE, FIGHT_RADIUS = 2.5, 1.0, 2.0
MATCH_RADIUS, TRACK_TTL_S, VOTES, SWITCH_COST = 2.5, 3.5, 7, 4.0
# A track of another class is joined only this close: a flicker happens in place,
# while a Balloon beside its Giant is a second unit.
SWITCH_RADIUS = 1.5
GHOST_S, GHOST_RADIUS, GHOST_STILL, GHOST_WINDOW_S, GHOST_HITS = 6.0, 3.0, 1.5, 15.0, 4
PLACE_RADIUS0, PLACE_SPEED, PLACE_RADIUS_MAX, PLACE_TTL_S = 2.5, 1.2, 6.0, 8.0
KING_JUMP = 0.25
KING_RISE_READS = 4   # ~0.8 s at 5 Hz: longer than a hit flash
# River band [15.5, 17.5) (ArenaLayout.h); a track first seen below it is born ours.
RIVER_LOW, RIVER_HIGH = 15.5, 17.5
# Classes that may be dropped when the colour says ours (debris misreads of our units).
STRICT_CLASSES = frozenset({"minipekka"})
BIRTH_PRIOR, COLOUR_WEIGHT, IDENTITY_WINDOW = 2.0, 3.0, 30
BUILDINGS = frozenset({"inferno_tower", "tesla", "cannon", "bomb_tower", "x_bow", "mortar",
                       "goblin_hut", "furnace", "barbarian_hut", "tombstone", "elixir_collector",
                       "goblin_cage", "goblin_drill"})


# 2026-12-12 tickab: the wreck where our Barrel/Rocket landed read "minipekka 0.51".
# A minipekka never seen with a red badge is dropped below SPELL_DEBRIS_CONF, or within
# IMPACT_RADIUS tiles of one of our impacts in the last IMPACT_S.
SPELL_DEBRIS_CONF, IMPACT_RADIUS, IMPACT_S = 0.65, 2.0, 3.0

# 2026-12-16 (handoff/gt benchmark): live own units scored 0.2-0.3 and were cut at 0.3.
# With CRBAB_LOW_CONF set the detector also emits [LOW_CONF, BIRTH_CONF): such a reading only
# continues an existing track (ByteTrack-style), or starts one as ours beside a fresh play of ours.
# Inert by default: the detector emits nothing below 0.3 unless CRBAB_LOW_CONF is set.
BIRTH_CONF = 0.3
# A track seen at least twice is still reported at its last position for this long after its
# detections stop (detector flicker). 0 = off. CLASH_TRACK_COAST_S, e.g. 1.0.
COAST_S = float(os.environ.get("CLASH_TRACK_COAST_S") or 0.0)


@dataclass
class TrackIdentity:
    """Who owns a track. score > 0 is the enemy."""
    prior: float = 0.0
    colours: deque = field(default_factory=lambda: deque(maxlen=IDENTITY_WINDOW))
    votes: int = 0                          # detector side, accumulated: +1 enemy, -1 ally

    @classmethod
    def born_at(cls, y: float) -> "TrackIdentity":
        return cls(BIRTH_PRIOR if y >= RIVER_HIGH else -BIRTH_PRIOR if y < RIVER_LOW else 0.0)

    def add(self, team: int, colour: int | None) -> None:
        self.votes += 1 if team == 1 else -1
        if colour is not None:
            self.colours.append(1 if colour == 1 else -1)

    def score(self) -> float:
        return self.prior + COLOUR_WEIGHT * sum(self.colours) + self.votes

    @property
    def is_enemy(self) -> bool:
        return self.score() > 0

    @property
    def colour_says_ally(self) -> bool:
        return sum(self.colours) < 0


@dataclass
class _Track:
    team: int
    x: float
    y: float
    last_t: float
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTES))
    born: tuple = (0.0, 0.0)
    phantom: bool = False
    red_badge: bool = False
    still: tuple = (0.0, 0.0, 0.0)          # anchor x, y and since when
    ident: TrackIdentity = field(default_factory=TrackIdentity)
    hits: int = 0                           # frames this track was reported
    last_u: object = None                   # its last reported unit, for coasting

    def name(self, allowed=None) -> str | None:
        score = Counter()
        for n, c in self.votes:
            if allowed is None or n in allowed:
                score[n] += c
        return score.most_common(1)[0][0] if score else None


class UnitStabilizer:
    def __init__(self, ally_names, card_id_for, coast_s=COAST_S):
        """ally_names: detector class names our deck can put on the board.
        card_id_for: unit_to_card.card_id_for (name -> sim id)."""
        self.ally_names = frozenset(ally_names)
        self.card_id_for = card_id_for
        self.coast_s = coast_s
        self.reset()

    def reset(self) -> None:
        self.tracks: list[_Track] = []
        self.placements: list[tuple[float, int, int, str]] = []
        self.impacts: list[tuple[float, int, int]] = []
        self.spots: list[tuple[int, int, float]] = []
        self.stats = Counter()

    def note_placement(self, t: float, tile_x: int, tile_y: int, unit_name: str) -> None:
        """A play we made (engine tile), with the unit class it puts down."""
        self.placements.append((t, tile_x, tile_y, unit_name))

    def note_impact(self, t: float, tile_x: int, tile_y: int) -> None:
        """Where our Goblin Barrel or Rocket was sent (engine tile)."""
        self.impacts.append((t, tile_x, tile_y))

    def _is_spell_debris(self, k, u, t) -> bool:
        if u.team != 1 or u.unit_name != "minipekka" or k.red_badge:
            return False
        return u.confidence < SPELL_DEBRIS_CONF or any(
            0 <= t - it <= IMPACT_S and _dist(u.tile_x, u.tile_y, ix, iy) <= IMPACT_RADIUS
            for it, ix, iy in self.impacts)

    def _near_placement(self, t, x, y):
        best = None
        for pt, px, py, name in self.placements:
            age = t - pt
            if not 0 <= age <= PLACE_TTL_S:
                continue
            r = min(PLACE_RADIUS0 + PLACE_SPEED * age, PLACE_RADIUS_MAX)
            d = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if d <= r and (best is None or d < best[0]):
                best = (d, name)
        return None if best is None else best[1]

    def _rename(self, u, name):
        try:
            cid = self.card_id_for(name)
        except Exception:  # noqa: BLE001 -- keep the old id rather than invent one
            cid = u.card_sim_id
        return replace(u, unit_name=name, card_sim_id=cid)

    def _fix_side(self, u, t):
        placed = self._near_placement(t, u.tile_x, u.tile_y)
        # An enemy push walks straight through our fresh defenders, so proximity
        # alone is not enough (replaying live_182336 that way flipped the real
        # Giant and Balloon): it also needs the blue badge, or a class our deck has.
        if (u.team == 1 and placed is not None
                and (u.team_from_badge == 0
                     or (u.team_from_badge is None and u.unit_name in self.ally_names))):
            self.stats["side_to_ally"] += 1
            u = replace(u, team=0)
            return u if u.unit_name in self.ally_names else self._rename(u, placed)
        if u.team == 0 and u.unit_name not in self.ally_names:
            if placed is not None or u.team_from_badge == 0:
                self.stats["ally_renamed"] += 1
                return self._rename(u, placed) if placed else u
            self.stats["side_to_enemy"] += 1
            return replace(u, team=1)
        return u

    def apply(self, units, t: float, alive=None):
        """`alive`: tower centre -> standing, from `towers_alive(gs)`; None means all stand."""
        alive = alive or {}
        self.placements = [p for p in self.placements if t - p[0] <= PLACE_TTL_S]
        self.tracks = [k for k in self.tracks if t - k.last_t <= TRACK_TTL_S]
        units = [self._fix_side(u, t) for u in units]
        units = [u for u in units if not self._in_tower(u, alive)]
        parents = [k for k in self.tracks if k.team == 1 and not k.phantom]
        out, free = [], list(self.tracks)
        # Most confident first, so a solid detection claims its track before a weak one.
        for u in sorted(units, key=lambda u: -u.confidence):
            # Same-class, same-side tracks first: a Balloon flying over its Giant
            # must not inherit the Giant's votes. Either side may match, so a
            # detector side flip continues the track instead of starting one.
            k = min(free, key=lambda k: (k.x - u.tile_x) ** 2 + (k.y - u.tile_y) ** 2
                    + (0.0 if k.name() == u.unit_name else SWITCH_COST)
                    + (0.0 if k.team == u.team else SWITCH_COST), default=None)
            d2 = None if k is None else (k.x - u.tile_x) ** 2 + (k.y - u.tile_y) ** 2
            new = d2 is None or d2 > (MATCH_RADIUS if k.name() == u.unit_name else SWITCH_RADIUS) ** 2
            if new and u.confidence < BIRTH_CONF and not (
                    u.team == 0 and u.unit_name in self.ally_names
                    and self._near_placement(t, u.tile_x, u.tile_y) is not None):
                self.stats["low_conf_dropped"] += 1
                continue
            if new:
                k = _Track(u.team, u.tile_x, u.tile_y, t, born=(u.tile_x, u.tile_y),
                           still=(u.tile_x, u.tile_y, t), ident=TrackIdentity.born_at(u.tile_y))
                self.tracks.append(k)
            else:
                free.remove(k)
            k.x, k.y, k.last_t, k.last_u = u.tile_x, u.tile_y, t, None
            k.votes.append((u.unit_name, max(u.confidence, 1e-3)))
            # A badge matched to this unit beats the strip, which can catch a neighbour's.
            colour = u.team_from_badge if u.team_from_badge is not None else u.team_from_color
            k.ident.add(u.team, colour)
            u, keep = self._identity(k, u, t)
            if not keep:
                self.stats["ally_unknown_dropped"] += 1
                continue
            if new:
                k.phantom = self._appears_from_nowhere(u, parents, alive)
            if u.team_from_badge == 1:
                k.red_badge, k.phantom = True, False
            if k.phantom and _dist(u.tile_x, u.tile_y, *k.born) > PHANTOM_MOVE:
                k.phantom = False
            if _dist(u.tile_x, u.tile_y, *k.still[:2]) > STILL_MOVE:
                k.still = (u.tile_x, u.tile_y, t)
            if k.phantom:
                self.stats["phantom_dropped"] += 1
                continue
            if self._is_spell_debris(k, u, t):
                self.stats["spell_debris_dropped"] += 1
                continue
            if self._is_debris(k, u, t, units):
                self.stats["debris_dropped"] += 1
                continue
            if self._is_ghost(k, u, t):
                self.stats["ghost_dropped"] += 1
                continue
            name = k.name(self.ally_names if u.team == 0 else None) or u.unit_name
            if name != u.unit_name:
                self.stats["class_smoothed"] += 1
                u = self._rename(u, name)
            if u.confidence < BIRTH_CONF:
                self.stats["low_conf_kept"] += 1
            k.hits, k.last_u = k.hits + 1, u
            out.append(u)
        for k in free if self.coast_s else ():  # tracks with no reading this frame
            if k.last_u is not None and k.hits >= 2 and t - k.last_t <= self.coast_s:
                self.stats["coasted"] += 1
                out.append(k.last_u)
        return tuple(out)

    def _identity(self, k, u, t):
        """(unit with the track's team, keep?). Closed world for our side."""
        team = 1 if k.ident.is_enemy else 0
        # A class our deck never plays is never ours, however much blue leaks into
        # the strip from our tower or units beside it. Except minipekka, the
        # debris misread, which keeps the strict path below.
        if team == 0 and k.name() not in self.ally_names and k.name() not in STRICT_CLASSES:
            self.stats["closed_world_to_enemy"] += 1
            team = 1
        elif team == 0 and k.name(self.ally_names) is None:
            # A push walks through our fresh defenders, so a placement nearby
            # names the class only when the colour already says ours.
            placed = self._near_placement(t, u.tile_x, u.tile_y)
            if k.ident.colour_says_ally:
                if placed is None:
                    return u, False
                k.votes.append((placed, 1.0))
            else:
                self.stats["closed_world_to_enemy"] += 1
                team = 1
        k.team = team
        if team != u.team:
            self.stats["identity_flip"] += 1
            u = replace(u, team=team)
        return u, True

    def _in_tower(self, u, alive) -> bool:
        """A non-building inside a standing tower's footprint is the tower itself."""
        if u.unit_name in BUILDINGS:
            return False
        for c in OWN_TOWERS + ENEMY_TOWERS:
            if (alive.get(c, True) and abs(u.tile_x - c[0]) <= TOWER_HALF
                    and abs(u.tile_y - c[1]) <= TOWER_HALF):
                self.stats["tower_dropped"] += 1
                return True
        return False

    @staticmethod
    def _appears_from_nowhere(u, parents, alive) -> bool:
        """An enemy first seen deep in our half, where it could not be deployed,
        with no enemy track nearby that it could have walked from or spawned off."""
        if (u.team != 1 or u.unit_name in SPAWN_ANYWHERE or u.unit_name in AIR
                or u.team_from_badge == 1):
            return False
        lane_tower = OWN_TOWERS[0] if u.tile_x < LANE_SPLIT_X else OWN_TOWERS[1]
        deepest = OUR_HALF_ROW if alive.get(lane_tower, True) else POCKET_ROW - 1
        if u.tile_y > deepest:
            return False
        return not any(_dist(u.tile_x, u.tile_y, k.x, k.y) <= PARENT_RADIUS for k in parents)

    @staticmethod
    def _is_debris(k, u, t, units) -> bool:
        """A melee-class enemy standing still for STILL_S, never seen with a red
        badge, with no unit of ours close enough to be fighting it."""
        if (u.team != 1 or k.red_badge or u.unit_name not in STILL_SUSPECT
                or t - k.still[2] < STILL_S):
            return False
        return not any(o.team == 0 and _dist(u.tile_x, u.tile_y, o.tile_x, o.tile_y) <= FIGHT_RADIUS
                       for o in units)

    def _is_ghost(self, k, u, t) -> bool:
        """Enemy non-building beside an enemy tower that has been seen within
        GHOST_STILL of this spot, on and off, for GHOST_S. Kept as a spot memory
        rather than on the track: the phantom blinks out for 3-6 s at a time."""
        # Our towers too (live_200620 read our right tower's top, (14,8), as a
        # minipekka), but only for a track never seen with a red badge: a real
        # enemy does stand still at our tower while it hits it.
        towers = ENEMY_TOWERS + (() if k.red_badge else OWN_TOWERS)
        if u.team != 1 or u.unit_name in BUILDINGS or not any(
                (u.tile_x - x) ** 2 + (u.tile_y - y) ** 2 <= GHOST_RADIUS ** 2 for x, y in towers):
            return False
        self.spots = [p for p in self.spots if t - p[2] <= GHOST_WINDOW_S]
        here = [p for p in self.spots
                if (p[0] - u.tile_x) ** 2 + (p[1] - u.tile_y) ** 2 <= GHOST_STILL ** 2]
        self.spots.append((u.tile_x, u.tile_y, t))
        return len(here) >= GHOST_HITS and t - min(p[2] for p in here) >= GHOST_S


def _dist(x0, y0, x1, y1) -> float:
    return ((x0 - x1) ** 2 + (y0 - y1) ** 2) ** 0.5


def towers_alive(gs) -> dict:
    """Tower centre -> standing, for `UnitStabilizer.apply`."""
    names = (("own_princess_left", OWN_TOWERS[0]), ("own_princess_right", OWN_TOWERS[1]),
             ("own_king", OWN_TOWERS[2]), ("opp_princess_left", ENEMY_TOWERS[0]),
             ("opp_princess_right", ENEMY_TOWERS[1]), ("opp_king", ENEMY_TOWERS[2]))
    out = {}
    for name, centre in names:
        obs = getattr(gs, name)
        out[centre] = not (obs.destroyed or obs.hp_fraction <= 0)
    return out


class TowerJumpGuard:
    """A King reading that falls by more than KING_JUMP in one frame is held at
    the previous value until a second consecutive frame reads it too."""

    KEYS = ("own_king", "opp_king")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev: dict = {}
        self.pending: dict = {}
        self.rises: dict = {}
        self.held = 0

    def apply(self, gs):
        changes = {}
        for key in self.KEYS:
            obs = getattr(gs, key)
            now, prev = obs.hp_fraction, self.prev.get(key)
            # A King never heals: a higher reading is a hit flash (white bar, read
            # as "no bar" = full; argmax_1434_g2 t185) unless it holds KING_RISE_READS frames.
            if prev is not None and now > prev.hp_fraction + 0.02:
                self.rises[key] = self.rises.get(key, 0) + 1
                if self.rises[key] < KING_RISE_READS:
                    self.held += 1
                    changes[key] = prev
                    continue
            self.rises.pop(key, None)
            if prev is not None and now < prev.hp_fraction - KING_JUMP:
                pend = self.pending.get(key)
                if pend is None or abs(pend - now) > 0.1:
                    self.pending[key] = now
                    self.held += 1
                    changes[key] = prev
                    continue
            self.pending.pop(key, None)
            self.prev[key] = obs
        return replace(gs, **changes) if changes else gs
