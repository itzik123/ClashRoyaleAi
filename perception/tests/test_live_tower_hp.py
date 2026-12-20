"""Tests for live/tower_hp.py: Princess Tower HP from the printed numeral.

The numeral is absolute and the contract wants a fraction of the tower's own
maximum, which is not on screen; the tracker learns it. Each case pins a way
that goes quietly wrong: a single misread setting the ceiling, an unreadable
numeral reported as damage, a frame the templates do not fit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="opencv not installed")
pytest.importorskip("clashroyalebuildabot", reason="vendored bot not importable")

import cv2  # noqa: E402

from contracts import TowerObservation  # noqa: E402
from live.tower_hp import (  # noqa: E402
    CONFIRMATIONS,
    TEMPLATE_FRAME_SIZE,
    TEMPLATES_DIR,
    TowerHpTracker,
)
from readers.tower_numerals import TowerNumeralReading  # noqa: E402

_ASSETS = Path(__file__).resolve().parent / "assets"
BAR = TowerObservation(1.0, False)                 # what the bar reader gives
FIELDS = ("own_princess_left", "own_princess_right",
          "opp_princess_left", "opp_princess_right")
FRAME = np.zeros((TEMPLATE_FRAME_SIZE[1], TEMPLATE_FRAME_SIZE[0], 3), np.uint8)


class ScriptedReader:
    """Returns the next scripted value for each tower, None for unreadable."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.boxes = {}

    def read(self, frame, bar, det_size):
        name = self.boxes[bar]
        value = self.script[name].pop(0) if self.script.get(name) else None
        if value is None:
            return TowerNumeralReading(None, "", 0.0)
        return TowerNumeralReading(value, str(value), 0.9)


def tracker(script):
    reader = ScriptedReader(script)
    boxes = {name: (i, 0, i + 1, 1) for i, name in enumerate(FIELDS)}
    reader.boxes = {box: name for name, box in boxes.items()}
    return TowerHpTracker(reader=reader, boxes=boxes, det_size=(368, 652))


def fallback():
    return {k: BAR for k in FIELDS}


def test_a_tower_is_its_own_maximum_once_confirmed():
    t = tracker({"opp_princess_left": [1750] * CONFIRMATIONS + [1400]})
    for _ in range(CONFIRMATIONS - 1):
        out = t.read(FRAME, fallback())
        assert out["opp_princess_left"] is BAR      # not confirmed yet
    out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1.0)
    assert out["opp_princess_left"].hp_measured
    out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1400 / 1750)


def test_one_misread_cannot_set_the_ceiling():
    """'2030' read once as '8030' would make every later reading look like a
    tower at a quarter HP, for the rest of the match."""
    t = tracker({"opp_princess_left": [2030, 8030, 2030, 1800]})
    for _ in range(3):
        t.read(FRAME, fallback())
    assert t.maxima()["opp_princess_left"] == 2030
    out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1800 / 2030)


def test_an_unreadable_numeral_keeps_the_last_numeral_reading():
    """A healthy tower whose numeral is hidden keeps its last value, never the
    bar's 1.0 (live_2116: 0.10 -> 1.0), and is not latched destroyed."""
    t = tracker({"opp_princess_left": [2030, 2030] + [None] * 20})
    for _ in range(22):
        out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1.0)
    assert not out["opp_princess_left"].destroyed


def test_hp_never_rises_within_a_match():
    t = tracker({"opp_princess_left": [2030, 2030, 1500, 2030, 9044]})
    for _ in range(5):
        out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1500 / 2030)


def test_a_low_tower_whose_numeral_vanishes_is_latched_destroyed():
    from live.tower_hp import LATCH_MISSES
    t = tracker({"own_princess_left": [4858, 4858, 486, 486] + [None] * LATCH_MISSES
                 + [4858]})
    for _ in range(4 + LATCH_MISSES):
        out = t.read(FRAME, fallback())
    assert out["own_princess_left"].destroyed and out["own_princess_left"].hp_fraction == 0.0
    out = t.read(FRAME, fallback())          # a later full reading cannot revive it
    assert out["own_princess_left"].destroyed


def test_a_frame_the_templates_do_not_fit_is_not_read():
    t = tracker({"opp_princess_left": [2030] * 4})
    # 720x1280 is read through NATIVE_ROIS since 2026-12-07; this size is not.
    wrong = np.zeros((1080, 600, 3), np.uint8)
    for _ in range(3):
        assert t.read(wrong, fallback())["opp_princess_left"] is BAR
    assert t.numeral_reads == 0


def test_a_new_match_forgets_the_maxima():
    t = tracker({"opp_princess_left": [2030, 2030, 1750, 1750]})
    t.read(FRAME, fallback())
    t.read(FRAME, fallback())
    t.reset()
    t.read(FRAME, fallback())
    out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1.0)
    assert t.maxima()["opp_princess_left"] == 1750


# --- end to end, against the frame the numeral templates were accepted on ----

@pytest.fixture(scope="module")
def frame_2030():
    path = _ASSETS / "tower_numerals_2030_549x976.jpg"
    if not path.exists() or not (TEMPLATES_DIR / "digits.json").exists():
        pytest.skip("reference frame or tower templates missing")
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def test_the_reference_frame_reads_both_enemy_princesses_full(frame_2030):
    t = TowerHpTracker()
    for _ in range(CONFIRMATIONS):
        out = t.read(frame_2030, fallback())
    assert t.maxima()["opp_princess_left"] == 2030
    assert t.maxima()["opp_princess_right"] == 2030
    for name in ("opp_princess_left", "opp_princess_right"):
        assert out[name].hp_measured and out[name].hp_fraction == 1.0


def test_the_adapter_uses_the_numeral_where_the_bar_failed(frame_2030):
    """The live failure this fixes: CRBAB's bar read 0.0 on a full Princess,
    which the adapter correctly reports as unmeasured -- and the mirror then
    assumed every tower full. With the tracker the same frame is measured."""
    from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH
    from live.adapter import build_game_state
    from test_live_adapter import state  # noqa: PLC0415  (its fake CRBAB State)

    small = cv2.resize(frame_2030, (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT))
    st = state()
    for attr in ("left_enemy_princess_hp", "right_enemy_princess_hp"):
        getattr(st.numbers, attr).number = 0.0          # the bar failed
    t = TowerHpTracker()
    for _ in range(CONFIRMATIONS):
        gs, _ = build_game_state(st, frame_2030, small, tower_hp=t)
    assert gs.opp_princess_left.hp_measured and gs.opp_princess_right.hp_measured
    control, _ = build_game_state(st, frame_2030, small)
    assert not control.opp_princess_left.hp_measured


def test_a_repeated_misread_below_any_real_tower_is_not_a_maximum():
    """A --frames run read our right Princess as "64" on every frame, so
    repetition confirmed it as that tower's maximum. No real Princess Tower
    starts below ~1400."""
    from live.tower_hp import MIN_PLAUSIBLE_MAX
    t = tracker({"own_princess_right": [64] * 4 + [1890] * 2 + [1500]})
    for _ in range(4):
        assert t.read(FRAME, fallback())["own_princess_right"] is BAR
    assert t.maxima()["own_princess_right"] is None
    t.read(FRAME, fallback())
    t.read(FRAME, fallback())
    out = t.read(FRAME, fallback())
    assert t.maxima()["own_princess_right"] == 1890 >= MIN_PLAUSIBLE_MAX
    assert out["own_princess_right"].hp_fraction == pytest.approx(1500 / 1890)


def test_a_damaged_tower_still_reads_below_the_floor():
    """The floor bounds the ceiling, not the reading: 64 HP left is real. A drop
    this large is taken on the second agreeing reading (digit-drop guard)."""
    t = tracker({"opp_princess_left": [1750, 1750, 64, 64]})
    for _ in range(3):
        out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(1.0)
    out = t.read(FRAME, fallback())
    assert out["opp_princess_left"].hp_fraction == pytest.approx(64 / 1750)


# --- 720x1280: numeral cross-checked against the bar's pixels (2026-12-08) ---

def _jpg(name):
    from PIL import Image
    return np.array(Image.open(_ASSETS / "live_720" / name).convert("RGB"))


def test_bar_fraction_reads_full_damaged_and_missing_bars():
    from live.tower_hp import bar_fraction
    full = _jpg("full_2116_000354.jpg")
    for name in FIELDS:
        assert bar_fraction(full, name) == pytest.approx(1.0, abs=0.02), name
    damaged = _jpg("damaged_213510_001205.jpg")         # enemy right prints 3312 of 4858
    assert bar_fraction(damaged, "opp_princess_right") == pytest.approx(3312 / 4858, abs=0.04)
    down = _jpg("owndown_213510_001239.jpg")            # both our Princesses are rubble
    assert bar_fraction(down, "own_princess_left") is None
    assert bar_fraction(down, "own_princess_right") is None


def test_cross_checked_track_needs_agreement_twice_and_a_confirmed_low_to_destroy():
    from live.tower_hp import DESTROY_MISSES, _CrossCheckedTrack
    t = _CrossCheckedTrack()
    assert t.update(None, None).hp_fraction == 1.0       # untouched: full
    for _ in range(10):                                  # a full tower that vanishes is not destroyed
        assert not t.update(None, None).destroyed
    # A numeral misread ("3312" -> 0.02) against a bar still at 0.68: never taken.
    for _ in range(5):
        assert t.update(0.02, 0.68).hp_fraction == 1.0
    assert t.update(0.68, 0.68).hp_fraction == 1.0       # agreeing once is pending
    for _ in range(2):                                   # a 0.32 drop needs four reads in a row
        assert t.update(0.68, 0.68).hp_fraction == 1.0
    assert t.update(0.68, 0.69).hp_fraction == pytest.approx(0.68)
    for _ in range(10):                                  # confirmed 0.68 then gone: still alive
        assert not t.update(None, None).destroyed
    for _ in range(4):
        t.update(0.2, 0.21)
    assert t.confirmed == pytest.approx(0.2)
    for i in range(DESTROY_MISSES - 1):
        assert not t.update(None, None).destroyed
    assert t.update(None, None).destroyed
    assert t.update(0.9, 0.9).destroyed                  # a latch is final


def test_hp_never_rises_on_the_cross_checked_path():
    from live.tower_hp import _CrossCheckedTrack
    t = _CrossCheckedTrack()
    for _ in range(4):
        t.update(0.5, 0.5)
    t.update(0.9, 0.9); t.update(0.9, 0.9)
    assert t.confirmed == pytest.approx(0.5)


def test_a_mid_hp_tower_that_vanishes_long_enough_is_destroyed():
    """Balloon death bomb: confirmed 0.40, then rubble. Needs the longer run."""
    from live.tower_hp import DESTROY_MISSES_WIDE, _CrossCheckedTrack
    t = _CrossCheckedTrack()
    for _ in range(4):
        t.update(0.4, 0.41)
    for _ in range(DESTROY_MISSES_WIDE - 1):
        assert not t.update(None, None).destroyed
    assert t.update(None, None).destroyed


def test_own_tower_confirms_from_three_equal_bars_without_a_numeral():
    from live.tower_hp import _CrossCheckedTrack
    t = _CrossCheckedTrack(bar_only=True)
    t.update(None, 0.70)                       # one occluded frame (an emote over the bar)
    assert t.update(None, 1.0).hp_fraction == 1.0
    for _ in range(2):
        assert t.update(None, 0.76).hp_fraction == 1.0
    assert abs(t.update(None, 0.765).hp_fraction - 0.765) < 1e-9
    opp = _CrossCheckedTrack()                 # enemy towers still need the numeral
    for _ in range(5):
        assert opp.update(None, 0.5).hp_fraction == 1.0


def test_a_big_drop_needs_four_consecutive_agreeing_reads():
    """live_191941: 0.476 -> 0.0148 in one second. Real that time (72 HP on
    screen), but one bad pair must not feed the Rocket finisher."""
    from live.tower_hp import BIG_DROP_CONFIRMS, _CrossCheckedTrack
    t = _CrossCheckedTrack()
    for _ in range(4):
        t.update(0.476, 0.476)
    assert t.confirmed == pytest.approx(0.476)
    for _ in range(BIG_DROP_CONFIRMS - 1):               # three in a row: not yet
        assert t.update(0.015, 0.015).hp_fraction == pytest.approx(0.476)
    t.update(None, 0.40)                                 # the run breaks: start over
    for _ in range(BIG_DROP_CONFIRMS - 1):
        assert t.update(0.015, 0.015).hp_fraction == pytest.approx(0.476)
    assert t.update(0.015, 0.015).hp_fraction == pytest.approx(0.015)


def test_a_small_drop_still_confirms_on_two_reads():
    from live.tower_hp import _CrossCheckedTrack
    t = _CrossCheckedTrack()
    t.update(0.80, 0.80)
    assert t.update(0.80, 0.81).hp_fraction == pytest.approx(0.80)


def test_a_false_latch_revives_when_bar_and_numeral_agree_again():
    """argmax_1434_g2: a card banner hid a 396-HP Princess ~1 s, the track latched
    it destroyed, and the finisher never fired at it for the last 90 s."""
    from live.tower_hp import DESTROY_MISSES, REVIVE_READS, _CrossCheckedTrack
    t = _CrossCheckedTrack()
    for _ in range(4):
        t.update(0.16, 0.15)
    for _ in range(DESTROY_MISSES):
        t.update(None, None)
    assert t.update(None, None).destroyed
    assert t.update(0.08, 0.30).destroyed                # disagreeing reads never revive
    for _ in range(REVIVE_READS - 1):
        assert t.update(0.08, 0.07).destroyed
    back = t.update(0.08, 0.07)
    assert not back.destroyed and back.hp_fraction == pytest.approx(0.08)
