"""Finish a nearly-dead enemy Princess Tower with The Log or Rocket.

The trained policy rarely aims Rocket (placement entropy 0.93 at ep 490k), so
the live loop overrides its decision when a confirmed tower HP is inside one
spell's kill window. The HP is `TowerObservation.hp_fraction` with
`hp_measured`; at 720x1280 that is `tower_hp._CrossCheckedTrack.confirmed`,
which only moves where the numeral and the bar pixels agree.

The windows are fractions of the tower's own maximum, set by the operator for
the Training Camp account (about 56 and 544 HP of ~4,860): our card level
against their tower level is not on screen, so they are not derived here.
"""
from __future__ import annotations

import math

import geometry
from live.decision import Decision

LOG_ID, ROCKET_ID = 33, 30          # simulator ids (live.unit_to_card)
LOG_LETHAL, ROCKET_LETHAL = 0.0115, 0.112
LOG_COST, ROCKET_COST = 2.0, 6.0
#: "Our tower falls within ~3 s": a confirmed own tower at or below this
#: fraction with an enemy body within EMERGENCY_RADIUS tiles of its centre.
#: Blocks Rocket only; a 2-elixir Log does not cost the defence.
EMERGENCY_HP, EMERGENCY_RADIUS = 0.15, 4.0
#: One finisher per tower per this many seconds, so the Log and then the Rocket
#: are not both fired at a tower whose HP has not been re-read yet.
RETARGET_S = 5.0

TARGETS = (("opp_princess_left", geometry.OPP_PRINCESS_LEFT),
           ("opp_princess_right", geometry.OPP_PRINCESS_RIGHT))
OWN = (("own_princess_left", geometry.OWN_PRINCESS_LEFT),
       ("own_princess_right", geometry.OWN_PRINCESS_RIGHT),
       ("own_king", geometry.OWN_KING))


def emergency(gs) -> bool:
    for name, (cx, cy) in OWN:
        t = getattr(gs, name)
        if t.destroyed or not t.hp_measured or t.hp_fraction > EMERGENCY_HP:
            continue
        if any(u.team == 1 and math.hypot(u.tile_x - cx, u.tile_y - cy) <= EMERGENCY_RADIUS
               for u in gs.units):
            return True
    return False


class Finisher:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._fired: dict[str, float] = {}

    def decide(self, gs, ready, now: float) -> Decision | None:
        hand = tuple(gs.my_hand or ())
        slot_of = {c: i for i, c in enumerate(hand) if i in set(ready or ())}
        urgent = None                      # computed only if Rocket is considered
        for name, (x, y) in TARGETS:
            t = getattr(gs, name)
            if (t.destroyed or not t.hp_measured or t.hp_fraction <= 0.0
                    or now - self._fired.get(name, -math.inf) < RETARGET_S):
                continue
            hp = t.hp_fraction
            pick = None
            if hp <= LOG_LETHAL and LOG_ID in slot_of and gs.my_elixir >= LOG_COST:
                pick = ("Log", LOG_ID)
            elif hp <= ROCKET_LETHAL and ROCKET_ID in slot_of:
                urgent = emergency(gs) if urgent is None else urgent
                if urgent:
                    continue
                if gs.my_elixir < ROCKET_COST:
                    # t1s_1243 g1: a 7% tower for 5 s while the net spent the bar on Gang and
                    # Ice Spirit, so the Rocket left at 0:04 and landed too late. Save for it.
                    return Decision(None, (int(x), int(y)), f"no-op (saving for Rocket -> {name} {hp:.4f})")
                pick = ("Rocket", ROCKET_ID)
            if pick:
                self._fired[name] = now
                tile = (int(x), int(y))
                return Decision(slot_of[pick[1]], tile,
                                f"finisher {pick[0]} -> {name} {hp:.4f} at {tile}")
        return None
