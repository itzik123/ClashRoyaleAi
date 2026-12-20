"""live/ability_button.py: the Hero/Champion button reader, the adapter's
false-positive drop, and mvp_loop's ready-gated tap.

Synthetic frames pin the rules; the real-frame test pins the calibration on
the 203 frames it was measured from (skipped where they are absent).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from live.ability_button import (
    DEFAULT_ABILITY_TAP,
    is_in_ability_button,
    read_ability_button,
)

CX, CY = DEFAULT_ABILITY_TAP
BADGE = (590, 912, 628, 952)


def frame(kind: str, w: int = 720, h: int = 1280) -> np.ndarray:
    """Paint a button at 720x1280, then resize to (w, h) by nearest pixel."""
    img = np.full((1280, 720, 3), (40, 90, 30), np.uint8)  # arena green
    yy, xx = np.mgrid[:1280, :720]
    disc = np.hypot(xx - CX, yy - CY) <= 45
    if kind == "ready":
        img[disc] = (60, 160, 250)                  # blue
        x0, y0, x1, y1 = BADGE
        img[y0:y0 + 12, x0:x1 + 1] = (240, 30, 220)  # pink, ~30% of the badge
    elif kind == "dim":
        img[disc] = (120, 120, 120)
    if (w, h) != (720, 1280):
        ys = (np.arange(h) * 1280 / h).astype(int)
        xs = (np.arange(w) * 720 / w).astype(int)
        img = img[ys][:, xs]
    return img


@pytest.mark.parametrize("kind", ["ready", "dim", "absent"])
def test_classifies_synthetic_button(kind):
    r = read_ability_button(frame(kind))
    assert r.state == kind
    assert r.ready == (kind == "ready")
    assert r.present == (kind != "absent")


@pytest.mark.parametrize("kind", ["ready", "dim", "absent"])
def test_classifies_at_549x976(kind):
    assert read_ability_button(frame(kind, 549, 976)).state == kind


def test_blue_without_badge_is_not_ready():
    """The 134 absent frames reach blue 0.108; blue alone must never say ready."""
    img = frame("ready")
    x0, y0, x1, y1 = BADGE
    img[y0:y1 + 1, x0:x1 + 1] = (40, 90, 30)
    assert read_ability_button(img).state != "ready"


def test_hit_test_scales_and_misses_the_board():
    assert is_in_ability_button((CX - 20, CY - 25, CX + 20, CY + 25), 720, 1280)
    assert is_in_ability_button((600, 920, 615, 940), 720, 1280)  # the badge
    assert not is_in_ability_button((340, 500, 380, 540), 720, 1280)
    s = 549 / 720
    assert is_in_ability_button((CX * s - 10, CY * s - 10, CX * s + 10, CY * s + 10), 549, 976)
    assert not is_in_ability_button((0, 0, 20, 20), 549, 976)


# --- adapter ---

def _state(detections):
    num = SimpleNamespace
    numbers = num(left_enemy_princess_hp=num(number=0.5), right_enemy_princess_hp=num(number=0.5),
                  left_ally_princess_hp=num(number=1.0), right_ally_princess_hp=num(number=1.0),
                  elixir=num(number=5.0))
    cards = tuple(num(name=n) for n in ("minions", "giant", "fireball", "valkyrie", "archers"))
    return num(allies=[], enemies=detections, numbers=numbers, cards=cards)


@pytest.mark.parametrize("present, kept", [(True, 0), (False, 1)])
def test_adapter_drops_button_detection_only_when_present(engine, present, kept):
    pytest.importorskip("cv2")
    from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH
    from live.adapter import build_game_state
    sx, sy = SCREENSHOT_WIDTH / 720, SCREENSHOT_HEIGHT / 1280
    bbox = ((CX - 30) * sx, (CY - 30) * sy, (CX + 30) * sx, (CY + 30) * sy)
    # The leak the drop exists for: a "Battle Ram" box at tile_x 17, on the board.
    det = SimpleNamespace(unit=SimpleNamespace(name="battle_ram"),
                          position=SimpleNamespace(bbox=bbox, conf=0.8, tile_x=17, tile_y=25))
    native = np.zeros((1280, 720, 3), np.uint8)
    small = np.zeros((SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH, 3), np.uint8)
    gs, rep = build_game_state(_state([det]), native, small, ability_button_present=present)
    assert len(gs.units) == kept
    assert rep.off_board == 1 - kept


# --- mvp_loop ---

def test_ability_tap_parsing():
    from live.mvp_loop import parse_ability_tap
    assert parse_ability_tap(None) is None
    assert parse_ability_tap("auto") == DEFAULT_ABILITY_TAP == (648, 966)
    assert parse_ability_tap("600,900") == (600, 900)


class _Gate:
    def __init__(self):
        self.recorded = []

    def check(self, board_index, age_ms):
        return True

    def record(self, board_index):
        self.recorded.append(board_index)


class _Act:
    def __init__(self, ok=True):
        self.ok, self.taps = ok, []

    def tap_ability(self, tap):
        self.taps.append(tap)
        return self.ok


def _tap(button, act, gate, wants=(True,)):
    from live.mvp_loop import maybe_tap_ability
    return maybe_tap_ability(act, gate, DEFAULT_ABILITY_TAP, button, wants, 7, 50.0, False)


@pytest.mark.parametrize("kind", ["dim", "absent"])
def test_no_tap_unless_ready(kind):
    act, gate = _Act(), _Gate()
    assert not _tap(read_ability_button(frame(kind)), act, gate)
    assert act.taps == [] and gate.recorded == []


def test_no_tap_without_reading_or_wish():
    act, gate = _Act(), _Gate()
    assert not _tap(None, act, gate)
    assert not _tap(read_ability_button(frame("ready")), act, gate, wants=(False,))
    assert act.taps == []


def test_ready_taps_and_records_only_if_queued():
    ready = read_ability_button(frame("ready"))
    act, gate = _Act(ok=True), _Gate()
    assert _tap(ready, act, gate)
    assert (act.taps[0].x, act.taps[0].y) == DEFAULT_ABILITY_TAP and gate.recorded == [7]
    act, gate = _Act(ok=False), _Gate()
    assert not _tap(ready, act, gate)
    assert len(act.taps) == 1 and gate.recorded == []


# --- the 203 frames it was calibrated on ---

ROOT = Path.home() / "clash-ai"
DIRS = [ROOT / "human_1220_g1_steps", ROOT / "human_1220_g2_steps"]


def _read(path):
    from PIL import Image
    return read_ability_button(np.asarray(Image.open(path).convert("RGB")))


@pytest.mark.skipif(not all(d.is_dir() for d in DIRS), reason="1220 human-play frames absent")
def test_real_frames():
    paths = sorted(p for d in DIRS for p in d.glob("*.jpg"))
    assert len(paths) == 203
    assert Counter(_read(p).state for p in paths) == {"ready": 54, "dim": 15, "absent": 134}
    assert _read(DIRS[0] / "000201.jpg").state == "ready"
    assert _read(DIRS[1] / "000262.jpg").state == "dim"
    assert _read(DIRS[0] / "000055.jpg").state == "absent"
    assert _read(DIRS[0] / "001288.jpg").state == "absent"


# --- the ability head's probability, logged per decision ---

BEST_A = Path(__file__).resolve().parents[2] / "python_ai" / "league_v2" / "BEST_A.pth"


@pytest.mark.skipif(not BEST_A.exists(), reason="BEST_A.pth absent")
def test_neural_policy_stores_ability_probs(engine):
    """One P(activate) per ability head, a rounded float in [0, 1]."""
    from contracts import GameState, Phase, TowerObservation
    from live.mvp_loop import NeuralPolicy
    full = TowerObservation(1.0, True, False)
    gs = GameState(units=(), my_elixir=7.0, my_hand=(72, 30, 166, 28), seconds_elapsed=30.0,
                   phase=Phase.SINGLE, **{k: full for k in (
                       "own_king", "own_princess_left", "own_princess_right",
                       "opp_king", "opp_princess_left", "opp_princess_right")})
    pol = NeuralPolicy(BEST_A, deck_ability_slots=1, tactical=False)
    pol._u = 0.5
    pol._decide_step(gs, [True] * 4, 0.0)
    assert isinstance(pol.ability_probs, tuple) and len(pol.ability_probs) == 1
    p = pol.ability_probs[0]
    assert isinstance(p, float) and 0.0 <= p <= 1.0 and round(p, 4) == p
    assert pol.ability_wants == (p > 0.5, False)
