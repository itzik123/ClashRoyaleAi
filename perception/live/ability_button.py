"""Read the Champion/Hero ability button (bottom right, above the hand).

Calibrated 2026-12-21 on 203 real 720x1280 MuMu frames
(`human_1220_g1_steps/`, `human_1220_g2_steps/`): a blue disc centred at
(648, 966), radius 45, with a pink elixir-cost badge at x 590-628, y 912-952.

  ready   blue 0.428-0.502, pink 0.272-0.330   (54 frames)
  dim     blue 0, pink 0, grey 1.0              (15 frames: on cooldown)
  absent  blue <= 0.108, pink 0, grey <= 0.217 (134 frames: no Hero on board)

Blue and grey are fractions of a ring (r 26-46, y < 1020), which skips the
hero portrait in the middle and the hand cards below; pink is a fraction of
the badge box (over the ring it reads only ~0.03 on a ready button).

The button also sits inside UnitDetector's crop, where it is detected as a
Battle Ram or Hog; `is_in_ability_button` lets the adapter drop those.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CALIBRATION_WIDTH = 720
CALIBRATION_HEIGHT = 1280
DEFAULT_ABILITY_TAP = (648, 966)

_CX, _CY = DEFAULT_ABILITY_TAP
_RING_IN, _RING_OUT, _RING_Y_MAX = 26, 46, 1020
_HIT_RADIUS = 49
_BADGE = (590, 912, 628, 952)  # x0, y0, x1, y1


@dataclass(frozen=True)
class AbilityButtonReading:
    state: str  # "ready" | "dim" | "absent"
    blue_frac: float
    pink_frac: float
    grey_frac: float

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def present(self) -> bool:
        return self.state != "absent"


def read_ability_button(frame_rgb: np.ndarray) -> AbilityButtonReading:
    """Classify the button from an RGB frame of any size (scaled from 720x1280)."""
    h, w = frame_rgb.shape[:2]
    sx, sy = w / CALIBRATION_WIDTH, h / CALIBRATION_HEIGHT
    # One crop covering both the ring and the badge.
    x0, x1 = int(_BADGE[0] * sx), int(np.ceil((_CX + _RING_OUT) * sx)) + 1
    y0, y1 = int(_BADGE[1] * sy), int(np.ceil((_CY + _RING_OUT) * sy)) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    crop = frame_rgb[y0:y1, x0:x1, :3].astype(np.int16)

    # Pixel centres back in calibration coordinates.
    ys = (np.arange(y0, y1) + 0.5) / sy
    xs = (np.arange(x0, x1) + 0.5) / sx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    r = np.hypot(xx - _CX, yy - _CY)
    ring = (r >= _RING_IN) & (r <= _RING_OUT) & (yy < _RING_Y_MAX)
    bx0, by0, bx1, by1 = _BADGE
    badge = (xx >= bx0) & (xx <= bx1) & (yy >= by0) & (yy <= by1)
    if not ring.any() or not badge.any():
        return AbilityButtonReading("absent", 0.0, 0.0, 0.0)

    R, G, B = crop[..., 0], crop[..., 1], crop[..., 2]
    blue = ((B > 170) & ((B - R) > 80) & (G > 110))[ring].mean()
    pink = ((R > 170) & (B > 140) & (G < 100))[badge].mean()
    grey = ((crop.max(axis=2) - crop.min(axis=2)) < 35)[ring].mean()

    if blue >= 0.30 and pink >= 0.15:
        state = "ready"
    elif blue < 0.10 and grey >= 0.55:
        state = "dim"
    else:
        state = "absent"
    return AbilityButtonReading(state, float(blue), float(pink), float(grey))


def is_in_ability_button(bbox, width: int, height: int) -> bool:
    """True if a bbox (native pixels) is centred on the button or its badge."""
    left, top, right, bottom = bbox
    sx, sy = width / CALIBRATION_WIDTH, height / CALIBRATION_HEIGHT
    cx, cy = (left + right) / 2 / sx, (top + bottom) / 2 / sy
    if np.hypot(cx - _CX, cy - _CY) <= _HIT_RADIUS:
        return True
    bx0, by0, bx1, by1 = _BADGE
    return bx0 <= cx <= bx1 and by0 <= cy <= by1
