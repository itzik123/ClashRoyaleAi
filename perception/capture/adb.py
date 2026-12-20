"""Live frames over adb, for macOS (WindowSource is Windows-only).

`adb exec-out screencap` without -p returns the raw framebuffer: a 12-byte
header (width, height, format) plus, on Android 9+, a 4-byte colour space,
then RGBA rows. Skipping PNG encoding measured ~120 ms/frame on MuMu (Apple
M4) against ~295 ms with -p. The whole display is the game area, so no crop.
"""
from __future__ import annotations

import struct
import subprocess
import time
from typing import Iterator

import numpy as np

from capture.source import Frame, FrameSource


def _grab(serial: str | None) -> np.ndarray:
    cmd = ["adb"] + (["-s", serial] if serial else []) + ["exec-out", "screencap"]
    # MuMu occasionally stalls or truncates one screencap; one bad grab must not end a recording.
    for attempt in range(3):
        try:
            raw = subprocess.run(cmd, capture_output=True, check=True, timeout=5).stdout
            w, h, _fmt = struct.unpack_from("<III", raw)
            n = w * h * 4
            header = len(raw) - n
            if header not in (12, 16):
                raise RuntimeError(f"unexpected screencap size {len(raw)} for {w}x{h}")
            break
        except (subprocess.TimeoutExpired, RuntimeError, struct.error):
            if attempt == 2:
                raise
    rgba = np.frombuffer(raw, np.uint8, n, header).reshape(h, w, 4)
    return np.ascontiguousarray(rgba[..., 2::-1])  # RGBA -> BGR


class AdbSource(FrameSource):
    def __init__(self, serial: str | None = None):
        self.serial = serial
        self._t0 = time.monotonic()
        self._index = 0
        self._closed = False
        self._size = _grab(serial).shape[1::-1]

    @property
    def fps(self) -> float:
        return 0.0  # pull-based: every Frame carries its own capture time

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    @property
    def frame_count(self) -> int:
        return -1

    def read(self) -> Frame:
        t = time.monotonic()
        img = _grab(self.serial)
        f = Frame(index=self._index, wall_time_ms=(t - self._t0) * 1000.0, image=img)
        self._index += 1
        return f

    def read_new(self, timeout_s: float = 1.0) -> Frame:
        return self.read()  # every screencap is a fresh grab

    def __iter__(self) -> Iterator[Frame]:
        while not self._closed:
            yield self.read()

    def close(self) -> None:
        self._closed = True
