"""Princess Tower HP from the printed numeral, as the fraction GameState wants.

`readers/tower_numerals.py` reads the absolute HP printed above each Princess
bar (acceptance: 2030 on both enemy towers of the reference frame). The live
adapter used CRBAB's bar instead, whose `_calculate_hp` returns 0.0 both for an
empty bar and for one it cannot colour-match -- at 549x976 it read a
full-health Princess as 0.0 on every frame, so every Princess reached the
mirror as "not measured" and the teacher scored every candidate against full
towers (`MirrorGaps.towers_assumed_full`).

The numeral is ABSOLUTE and `TowerObservation` is a FRACTION of the tower's own
maximum, which depends on the account's tower level and is not on screen (1750
at level 4, 1890 at level 5, the engine's 2534 at level 9). So this tracks each
tower's maximum through the match:

  * Towers start full and never heal, so the maximum is the highest value
    read -- but only once it has been read at least CONFIRMATIONS times. One
    misread glyph ("2030" read as "8030") would otherwise set a ceiling that
    makes every later reading look like a damaged tower, for the rest of the
    match.
  * Started mid-match, the first readings are already below the true maximum
    and the fraction reads high until nothing better exists. Nothing on screen
    can fix that; `reset()` at match start is the remedy.

When the numeral cannot be read the bar's reading stands (and is "not
measured" when the bar failed too). Destruction is left to a caller with
history, as before: an unreadable numeral is not a destroyed tower.

Templates exist for 549x976 only (`config/templates/tower_549x976`). At
720x1280 (MuMu/BlueStacks, Training Camp layout) the numeral boxes are measured
directly (`NATIVE_ROIS`), because CRBAB's bar box does not scale onto that
layout: the enemy numeral sits ~14 px above where it lands, and our own towers
now print the numeral ON the lower half of the bar, not above it. The 549x976
digit templates read the 720x1280 glyphs (15 px tall) unchanged. A frame of
any other size is not read, and the bar reading stands.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from pathlib import Path

from contracts import TowerObservation

TEMPLATES_DIR = (Path(__file__).resolve().parent.parent
                 / "config" / "templates" / "tower_549x976")
TEMPLATE_FRAME_SIZE = (549, 976)            # (width, height) the templates fit

#: Numeral boxes (x1, y1, x2, y2) in native pixels, per frame size, measured on
#: assets/live/logbait_training_1 (digits at x 149-198 / 527-576, enemy rows
#: 155-169, ours 797-811) with a few pixels of margin. Not valid for the TV
#: replay layout (assets/live/tv_replay_*), which draws the towers elsewhere.
NATIVE_ROIS = {
    (720, 1280): {
        "own_princess_left": (147, 797, 201, 813),
        "own_princess_right": (525, 797, 579, 813),
        "opp_princess_left": (145, 152, 203, 172),
        "opp_princess_right": (523, 152, 581, 172),
    },
}

#: Bar boxes (x1, y1, x2, y2) at 720x1280, measured on full bars
#: (live_2116/000354 enemy, live_213510/000334 ours): the fill spans x 145-222
#: and 522-599. Only rows the numeral does not cover: its light glyphs read as
#: fill and stretched our bar past the true HP (2297 read as ~2900).
BAR_BOXES = {
    "own_princess_left": (145, 793, 223, 796),
    "own_princess_right": (522, 793, 600, 796),
    "opp_princess_left": (145, 172, 223, 179),
    "opp_princess_right": (522, 172, 600, 179),
}
#: Consecutive empty-bar columns that end the fill (stray pink beyond it is ignored).
BAR_EMPTY_RUN = 3
#: Columns that must show fill or empty-bar colour for the bar to count as present.
BAR_MIN_COLUMNS = 0.6


def bar_fraction(rgb_frame, name: str) -> float | None:
    """Filled share of a Princess bar from its pixels, or None when no bar is
    drawn (a destroyed tower, a frame of another size). A column is filled if it
    shows the fill colour (enemy pink, ours light blue), empty if it shows only
    the bar's dark remainder; the white numeral sits on both and is ignored.
    """
    h, w = rgb_frame.shape[:2]
    if (w, h) != (720, 1280):
        return None
    x1, y1, x2, y2 = BAR_BOXES[name]
    r, g, b = (rgb_frame[y1:y2, x1:x2, i].astype(np.int16) for i in range(3))
    if name.startswith("opp"):
        fill = (r > 170) & (r - g > 70) & (b > 80)
        empty = (r > 60) & (r < 140) & (g < 75) & (b > 45) & (b < 110)
    else:
        fill = (b > 190) & (g > 140) & (r < 170)
        empty = (r < 90) & (g < 100) & (b > 90) & (b < 140) & (b > r + 30)
    f_cols, e_cols = fill.any(axis=0), empty.any(axis=0) & ~fill.any(axis=0)
    seen = int(f_cols.sum() + e_cols.sum())
    if seen < BAR_MIN_COLUMNS * (x2 - x1):
        return None
    # The fill is one run from the left and ends where the empty part starts;
    # a stray pink pixel (a spell's range ring) past that point is ignored.
    run = 0
    for x, e in enumerate(e_cols):
        run = run + 1 if e else 0
        if run >= BAR_EMPTY_RUN:
            return float((x - run + 1) / (x2 - x1))
    xs = np.where(f_cols)[0]
    return 0.0 if xs.size == 0 else float(min(1.0, (xs.max() + 1) / (x2 - x1)))


#: Times a value must be read before it can be a tower's maximum.
CONFIRMATIONS = 2

#: The smallest value that can be a Princess Tower's MAXIMUM. Towers start full,
#: and the weakest real one starts at ~1400 (tower level 1; the recordings'
#: levels 4-5 are 1750/1890, the engine's level 9 is 2534), so a confirmed
#: "maximum" below this is a misread, not a tower. Found by a --frames run of
#: mvp_loop on the reference frame: our right Princess's numeral read "64" on
#: every frame, so repetition alone confirmed it. Any VALUE is still a fine
#: reading of a damaged tower; only the ceiling is floored.
MIN_PLAUSIBLE_MAX = 1000


def princess_bar_boxes() -> dict[str, tuple[int, int, int, int]]:
    """GameState field -> CRBAB's bar bbox in its detector frame, from CRBAB's
    own constants, so a tower's position has one definition."""
    from clashroyalebuildabot import constants as C  # noqa: PLC0415

    def box(x, y):
        return (x, y, x + C.HP_WIDTH, y + C.HP_HEIGHT)
    return {
        "own_princess_left": box(C.LEFT_PRINCESS_HP_X, C.ALLY_PRINCESS_HP_Y),
        "own_princess_right": box(C.RIGHT_PRINCESS_HP_X, C.ALLY_PRINCESS_HP_Y),
        "opp_princess_left": box(C.LEFT_PRINCESS_HP_X, C.ENEMY_PRINCESS_HP_Y),
        "opp_princess_right": box(C.RIGHT_PRINCESS_HP_X, C.ENEMY_PRINCESS_HP_Y),
    }


def detector_size() -> tuple[int, int]:
    from clashroyalebuildabot.constants import (  # noqa: PLC0415
        SCREENSHOT_HEIGHT,
        SCREENSHOT_WIDTH,
    )
    return (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)


class _TowerMax:
    """One tower's maximum, confirmed by repetition. With a bar reading, only a
    value printed over a FULL bar can be the maximum, and a tower first seen
    damaged (started mid-match) falls back to the median of value / bar."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.estimates: list[float] = []

    def observe(self, value: int) -> None:
        self.counts[int(value)] += 1

    def estimate(self, value: int, bar: float) -> None:
        if bar >= 0.2:
            self.estimates.append(value / bar)

    @property
    def value(self) -> int | None:
        confirmed = [v for v, n in self.counts.items()
                     if n >= CONFIRMATIONS and v >= MIN_PLAUSIBLE_MAX]
        if confirmed:
            return max(confirmed)
        if len(self.estimates) >= 3:
            est = float(np.median(self.estimates))
            if est >= MIN_PLAUSIBLE_MAX:
                return int(round(est))
        return None


#: A tower's HP never rises in a match: readings above the running minimum
#: are misreads (live_2116: 0.10 -> 1.0, and "9044").
RISE_TOLERANCE = 0.01
#: A drop larger than this needs a second agreeing reading (digit-drop misreads).
BIG_DROP = 0.5
#: A tower last seen at or below this whose numeral then stays unreadable for
#: LATCH_MISSES consecutive reads is destroyed, for the rest of the match.
LOW_FOR_LATCH = 0.35
LATCH_MISSES = 8                 # ~1.6 s at the live ~5 Hz perception rate


class _TowerTrack:
    """Monotonic, latched view of one tower's fraction."""

    def __init__(self):
        self.last: float | None = None
        self.pending: float | None = None
        self.misses = 0
        self.destroyed = False

    def update(self, frac: float | None, latch_misses: int) -> TowerObservation | None:
        if self.destroyed:
            return TowerObservation(0.0, hp_measured=True, destroyed=True)
        if frac is None:
            self.misses += 1
            low = min(x for x in (self.last, self.pending, 2.0) if x is not None)
            if low <= LOW_FOR_LATCH and self.misses >= latch_misses:
                self.destroyed = True
                return TowerObservation(0.0, hp_measured=True, destroyed=True)
            return None if self.last is None else TowerObservation(self.last, hp_measured=True)
        self.misses = 0
        if self.last is None:
            self.last = frac
        elif frac <= self.last + RISE_TOLERANCE:
            # A big drop is taken once a second reading agrees (or falls further).
            if self.last - frac > BIG_DROP and (self.pending is None
                                                or frac > self.pending + 0.05):
                self.pending = frac
            else:
                self.last, self.pending = min(self.last, frac), None
        return TowerObservation(self.last, hp_measured=True)


#: Numeral and bar agree when their fractions differ by at most this (measured
#: 2026-12-08 on both live matches: median 0.009, p90 0.023 over 277 pairs; the
#: only two beyond 0.06 were numeral misreads, 9858 and 413).
AGREE_TOL = 0.06
#: Two agreeing reads within this many updates, and within CONFIRM_TOL of each
#: other, confirm a new HP.
CONFIRM_WITHIN = 5
CONFIRM_TOL = 0.03
#: Destroyed only from a confirmed HP below this, after DESTROY_MISSES
#: consecutive reads with neither bar nor numeral on screen.
DESTROY_BELOW = 0.25
DESTROY_MISSES = 3
#: A one-shot kill from mid HP (a Balloon's death bomb from 0.35-0.45) never
#: confirms a value under 0.25: a tower confirmed below this whose bar and
#: numeral are gone for DESTROY_MISSES_WIDE reads is destroyed too.
DESTROY_BELOW_WIDE = 0.50
DESTROY_MISSES_WIDE = 5
#: A latched tower whose bar and numeral read again, agreeing, this many reads in a
#: row was never destroyed: rubble draws neither. argmax_1434_g2 latched a 396-HP
#: Princess after a card banner hid its bar ~1 s, and the finisher never fired.
REVIVE_READS = 3


#: Our own numeral (light blue on the blue bar) is unread on most frames
#: (live_093331: "3728" never read, bar 0.757), so our towers may confirm from the
#: bar alone: the same lower bar on this many consecutive reads, no numeral against it.
BAR_ONLY_CONFIRMS = 3
#: A drop of more than BIG_DROP_FRAC below the confirmed HP needs this many
#: consecutive agreeing reads of the same value (~0.8 s at 5 Hz), so a one-off
#: misread cannot trigger the Rocket finisher (2026-12-10 stage-11 rule).
BIG_DROP_FRAC = 0.25
BIG_DROP_CONFIRMS = 4


class _CrossCheckedTrack:
    """720x1280: HP is confirmed only where the numeral and the bar pixels agree,
    twice. Towers start full (1.0), never rise, and are destroyed only from a
    confirmed low HP whose bar and numeral both vanish for DESTROY_MISSES reads,
    so an unread or misread numeral can neither damage nor destroy a tower
    (live_213510: "3312" latched destroyed from one unconfirmed 0.02)."""

    def __init__(self, bar_only: bool = False):
        self.confirmed = 1.0
        self.bar_only = bar_only
        self.bar_run: tuple[float, int] | None = None    # (first bar, consecutive reads)
        self.pending: tuple[float, int] | None = None   # (fraction, updates ago)
        self.hits = 0                                   # agreeing reads of the pending value
        self.misses = 0
        self.destroyed = False
        self.revive = 0

    def update(self, frac: float | None, bar: float | None) -> TowerObservation:
        if self.destroyed:
            agree = frac is not None and bar is not None and abs(frac - bar) <= AGREE_TOL
            self.revive = self.revive + 1 if agree else 0
            if self.revive < REVIVE_READS:
                return TowerObservation(0.0, hp_measured=True, destroyed=True)
            self.destroyed, self.revive = False, 0
            self.confirmed = min(self.confirmed, frac)
        if frac is None and bar is None:
            self.misses += 1
            if ((self.confirmed < DESTROY_BELOW and self.misses >= DESTROY_MISSES)
                    or (self.confirmed < DESTROY_BELOW_WIDE
                        and self.misses >= DESTROY_MISSES_WIDE)):
                self.destroyed = True
                return TowerObservation(0.0, hp_measured=True, destroyed=True)
            return TowerObservation(self.confirmed, hp_measured=True)
        self.misses = 0
        if self.pending is not None:
            self.pending = (self.pending[0], self.pending[1] + 1)
            if self.pending[1] > CONFIRM_WITHIN:
                self.pending = None
        if (self.bar_only and frac is None and bar is not None
                and bar < self.confirmed - RISE_TOLERANCE):
            same = self.bar_run is not None and abs(bar - self.bar_run[0]) <= CONFIRM_TOL
            self.bar_run = (self.bar_run[0], self.bar_run[1] + 1) if same else (bar, 1)
            if self.bar_run[1] >= BAR_ONLY_CONFIRMS:
                self.confirmed = min(self.confirmed, max(bar, self.bar_run[0]))
                self.bar_run = None
        else:
            self.bar_run = None
        if frac is not None and bar is not None and abs(frac - bar) <= AGREE_TOL:
            big = frac < self.confirmed - BIG_DROP_FRAC
            if self.pending is not None and abs(frac - self.pending[0]) <= CONFIRM_TOL:
                self.hits += 1
                if self.hits >= (BIG_DROP_CONFIRMS if big else CONFIRMATIONS):
                    self.confirmed = min(self.confirmed, frac)
                    self.pending = None
                else:
                    self.pending = (self.pending[0], 0)   # consecutive: the window restarts
            elif frac < self.confirmed - RISE_TOLERANCE:
                self.pending, self.hits = (frac, 0), 1
        elif self.pending is not None and self.pending[0] < self.confirmed - BIG_DROP_FRAC:
            self.pending = None                           # a big drop must agree on every read
        return TowerObservation(self.confirmed, hp_measured=True)


class TowerHpTracker:
    """Per-match state: each Princess Tower's confirmed maximum, and a
    monotonic non-increasing, destruction-latched fraction."""

    latch_misses = LATCH_MISSES

    def __init__(self, reader=None, boxes=None, det_size=None):
        if reader is None:
            from readers.clock import DigitTemplates  # noqa: PLC0415
            from readers.tower_numerals import TowerNumeralReader  # noqa: PLC0415
            reader = TowerNumeralReader(DigitTemplates.load(TEMPLATES_DIR))
        self.reader = reader
        self.boxes = boxes if boxes is not None else princess_bar_boxes()
        self.det_size = det_size if det_size is not None else detector_size()
        self.reset()

    def reset(self) -> None:
        """A new match: every maximum is forgotten."""
        self._max = {name: _TowerMax() for name in self.boxes}
        self._track = {name: _TowerTrack() for name in self.boxes}
        self._checked = {name: _CrossCheckedTrack(bar_only=name.startswith("own"))
                         for name in self.boxes}
        self.numeral_reads = 0
        self.fallbacks = 0

    def read(self, native_frame, fallback: dict) -> dict:
        """The four Princess TowerObservations, numeral first.

        `fallback` holds the bar's TowerObservation per field; a field this
        cannot improve keeps it.
        """
        out = dict(fallback)
        h, w = native_frame.shape[:2]
        rois = NATIVE_ROIS.get((w, h))
        if (w, h) != TEMPLATE_FRAME_SIZE and rois is None:
            self.fallbacks += len(self.boxes)
            return out
        with_bar = (w, h) == (720, 1280)
        for name, bar in self.boxes.items():
            reading = (self.reader.read_roi(native_frame, rois[name]) if rois
                       else self.reader.read(native_frame, bar, self.det_size))
            tower = self._max[name]
            pixels = bar_fraction(native_frame, name) if with_bar else None
            if reading.measured and not with_bar:
                tower.observe(reading.value)
            elif reading.measured and pixels is not None:
                if pixels >= 0.97:
                    tower.observe(reading.value)
                else:
                    tower.estimate(reading.value, pixels)
            top = tower.value
            frac = None
            if reading.measured and top and reading.value <= top:
                self.numeral_reads += 1
                frac = reading.value / top
            else:
                self.fallbacks += 1
            if with_bar:
                out[name] = self._checked[name].update(frac, pixels)
                continue
            tracked = self._track[name].update(frac, self.latch_misses)
            if tracked is not None:
                out[name] = tracked
        return out

    def maxima(self) -> dict:
        return {name: t.value for name, t in self._max.items()}
