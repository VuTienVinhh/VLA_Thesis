"""Backward-compatible wrapper around pc.floor_projection for legacy 3-mark callers."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .floor_projection import (
    DEFAULT_CAMERA_FORWARD_M,
    DEFAULT_CX_160,
    DEFAULT_FOCAL_160,
    DEFAULT_GROUND_SCALE_160,
    DEFAULT_HALF_LENGTH_M,
    DEFAULT_HORIZON_160,
    LEGACY_3MARK_CONFIG,
    fit_three_mark_params,
)

CONFIG = LEGACY_3MARK_CONFIG


class FloorCamera:
    """Thin compatibility shim preserving the R21 3-mark FloorCamera interface."""

    def __init__(self) -> None:
        self.horizon = DEFAULT_HORIZON_160
        self.scale = DEFAULT_GROUND_SCALE_160
        self.bias = 0.0
        self.half_length = DEFAULT_HALF_LENGTH_M
        self.rows: tuple[float, float] = ()

    def configure(self, half_length: float, marks=None) -> None:
        self.__init__()
        self.half_length = float(half_length)
        if marks is None:
            return
        params = fit_three_mark_params(marks, half_length_m=self.half_length)
        self.horizon = params.horizon_160
        self.scale = params.scale_160
        self.bias = params.bias_m
        self.rows = params.valid_rows_160

    def depth(self, row: float) -> float:
        return max(0.06, min(2.5, self.scale / max(1.0, row - self.horizon) + self.bias))

    def row(self, z: float) -> float:
        return self.horizon + self.scale / max(0.025, z - self.bias)

    def calibrated_contact(self, row: float, col: float, radius: float, half_width: float):
        if not self.rows or not self.rows[0] - 1 <= row <= self.rows[1] + 2:
            return None

        def gap(r: float) -> float:
            z = self.depth(r)
            return math.hypot(
                max(0.0, z + DEFAULT_CAMERA_FORWARD_M - self.half_length),
                max(0.0, abs((DEFAULT_CX_160 - col) * z / DEFAULT_FOCAL_160) - half_width - radius),
            )

        return gap(row), max(0.018, abs(gap(row - 1.5) - gap(row)) + 0.01)


ground = FloorCamera()


def load_camera(web, half_length: float) -> None:
    path = Path(web) / CONFIG
    marks = json.loads(path.read_text("utf-8-sig"))["marks"] if path.is_file() else None
    ground.configure(half_length, marks)
