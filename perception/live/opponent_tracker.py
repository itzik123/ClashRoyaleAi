"""The opponent's elixir, estimated live from enemy units appearing on the board.

`track/opp_elixir.OpponentElixirTracker` does the arithmetic (start 5.0, the
real 2.8 s regen with the phase multiplier, debit, clamp). This module decides
which appearances are plays, the part that over-counts: units-appearing alone
reads 2.1x the true spend (contracts.GameState.opp_elixir_spent). Filters:

  (a) derived   bodies no card plays directly (Golemite, Lava Pup, ...): free.
  (b) spawner   a child class while a spawner that makes it was seen in the
                last SPAWNER_S (Witch -> Skeletons, Goblin Hut -> Spear Goblins).
  (c) cluster   the same card again within CLUSTER_S is one play (Skeleton Army,
                Minion Horde); Goblins + Spear Goblins within CLUSTER_S become one
                Goblin Gang (3).
  (d) relabel   a "new" unit within RELABEL_RADIUS of a just-vanished unit of
                another class is the same body renamed, not a play.
  (e) resync    after SILENCE_S with no play, a card costing >= RESYNC_COST means
                they waited on a full bar: the balance is set to 10 before the debit.

Enemy SPELLS are invisible here (no body on the board), so the estimate runs
high by whatever they cast.
"""
from __future__ import annotations

from dataclasses import dataclass

from contracts import Phase
from timebase import MAX_ELIXIR, seconds_to_ticks
from track.opp_elixir import OpponentElixirTracker

MATCH_RADIUS, TRACK_TTL_S = 3.0, 3.5     # a body moves <= ~2.9 tiles between 1.1 s samples
RELABEL_RADIUS, RELABEL_S = 1.5, 1.5
SPAWNER_S, CLUSTER_S = 10.0, 1.5
SILENCE_S, RESYNC_COST = 5.0, 6.0
# A body must be seen on this many frames before it counts as a play: a
# misread is not a card. Plays per match vs frames (live_195132 / live_200620):
# 1: 125/128, 2: 65/50, 3: 40/30, 4: 28/19; ~30-35 are affordable.
CONFIRM_FRAMES = 3
GANG = ("goblin", "spear_goblin")
GANG_CARD = "goblin_gang"
# shortcut: spawn tables listed by hand from the real cards; derive from the
# engine's death/periodic spawn stats if the opponent pool grows.
DERIVED = frozenset({"golemite", "lava_pup", "elixir_golemite", "elixir_blob", "cursed_hog",
                     "phoenix_egg", "fire_spirit_furnace"})
SPAWNERS = {
    "witch": {"skeleton"}, "tombstone": {"skeleton"}, "graveyard": {"skeleton"},
    "skeleton_barrel": {"skeleton"}, "giant_skeleton": {"skeleton"},
    "night_witch": {"bat"}, "goblin_hut": {"spear_goblin"}, "goblin_giant": {"spear_goblin"},
    "barbarian_hut": {"barbarian"}, "battle_ram": {"barbarian"}, "barbarian_barrel": {"barbarian"},
    "furnace": {"fire_spirit"}, "goblin_drill": {"goblin"}, "goblin_barrel": {"goblin"},
    "mother_witch": {"cursed_hog"}, "golem": {"golemite"}, "lava_hound": {"lava_pup"},
}


@dataclass
class _Seen:
    name: str
    x: float
    y: float
    last_t: float
    first_t: float = 0.0
    hits: int = 1
    counted: bool = False


class OpponentTracker:
    def __init__(self, cost_of):
        """cost_of(name) -> elixir or None; `name` is a detector class or GANG_CARD."""
        self.cost_of = cost_of
        self.reset()

    def reset(self) -> None:
        self.elixir = OpponentElixirTracker()
        self.seen: list[_Seen] = []
        self.spawner_t: dict[str, float] = {}
        self.plays: list[list] = []            # [t, card, cost]
        self.t0: float | None = None
        self.stats: dict[str, int] = {}

    def _count(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1

    @property
    def value(self) -> float:
        return self.elixir.value

    def update(self, units, t: float, phase: Phase = Phase.SINGLE,
               elapsed: float | None = None) -> float:
        """Enemy units of one frame (team 1 is used), at `t` seconds; returns the estimate.

        `elapsed`: the match clock at this frame, if read. The first frame of a
        match is rarely its first second, and regen before it is real.
        """
        if self.t0 is None:
            self.t0 = t - (elapsed if elapsed is not None and elapsed > 0 else 0.0)
        self.elixir.advance_to(max(self.elixir.last_tick, seconds_to_ticks(t - self.t0)), phase)
        self.seen = [s for s in self.seen if t - s.last_t <= TRACK_TTL_S]
        enemies = [u for u in units if u.team == 1]
        for u in enemies:
            if u.unit_name in SPAWNERS:
                self.spawner_t[u.unit_name] = t
        claimed: set[int] = set()
        # Same-name matches for the whole frame first: a relabel may only take a
        # track nobody kept this frame. One pass let a new unit dropped beside a
        # live one steal its track, so the new card was never booked.
        found = {id(u): self._match(u, claimed, t, relabel=False) for u in enemies}
        for u in enemies:
            s = found[id(u)] or self._match(u, claimed, t, relabel=True)
            if s is None:
                s = _Seen(u.unit_name, u.tile_x, u.tile_y, t, first_t=t, hits=0)
                self.seen.append(s)
                claimed.add(id(s))
            s.x, s.y, s.last_t, s.hits = u.tile_x, u.tile_y, t, s.hits + 1
            if not s.counted and s.hits >= CONFIRM_FRAMES:
                s.counted = True
                self._appeared(s.name, s.first_t)
        return self.elixir.value

    def _match(self, u, claimed, t, relabel):
        def d2(s):
            return (s.x - u.tile_x) ** 2 + (s.y - u.tile_y) ** 2
        if not relabel:
            same = [s for s in self.seen if id(s) not in claimed and s.name == u.unit_name
                    and d2(s) <= MATCH_RADIUS ** 2]
            if not same:
                return None
            s = min(same, key=d2)
            claimed.add(id(s))
            return s
        # (d) the same body under another name: it vanished as this one appeared
        moved = [s for s in self.seen if id(s) not in claimed and s.name != u.unit_name
                 and d2(s) <= RELABEL_RADIUS ** 2 and t - s.last_t <= RELABEL_S and s.last_t < t]
        if moved:
            s = min(moved, key=d2)
            claimed.add(id(s))
            s.name = u.unit_name
            self._count("relabel")
            return s
        return None

    def _appeared(self, name: str, t: float) -> None:
        if name in DERIVED:
            self._count("derived")
            return
        if any(name in kids and t - self.spawner_t.get(sp, -1e9) <= SPAWNER_S
               for sp, kids in SPAWNERS.items()):
            self._count("spawned")
            return
        recent = [p for p in self.plays if t - p[0] <= CLUSTER_S]
        if any(p[1] == name for p in recent):
            self._count("cluster")
            return
        if name in GANG:
            other = GANG[1 - GANG.index(name)]
            for p in recent:
                if p[1] in (other, GANG_CARD):
                    if p[1] == other:          # Goblins / Spear Goblins -> one Goblin Gang
                        gang = self.cost_of(GANG_CARD)
                        if gang is not None and p[2] is not None:
                            self.elixir.value = min(MAX_ELIXIR, self.elixir.value + p[2])
                            self.elixir.spent -= p[2]
                            self.elixir.on_play(gang, self.elixir.last_tick)
                        p[1], p[2] = GANG_CARD, gang
                        self._count("gang_merged")
                    else:
                        self._count("cluster")
                    return
        cost = self.cost_of(name)
        last = self.plays[-1][0] if self.plays else self.t0
        since = seconds_to_ticks(t - self.t0)
        if cost is not None and cost >= RESYNC_COST and t - last >= SILENCE_S:
            self.elixir.value = MAX_ELIXIR     # (e) they sat on a full bar
            self._count("resync")
            since = None                       # the bar is set, not regenerated
        self.elixir.on_play(cost, self.elixir.last_tick, since=since)
        self.plays.append([t, name, cost])
