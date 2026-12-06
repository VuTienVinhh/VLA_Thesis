"""Single-Margin swept rectangular footprint geometry for local safety verification.

Follows docs/ARCHITECTURE.md §3.2:
- Single safety margin layer:
    W_half = body_width_mm / 2 + safety_margin_mm
    L_half = body_length_mm / 2 + safety_margin_mm
- Occupied grid cells use their true geometric half-cell radius r_cell = 10 mm.
- Fine pose sampling (ds <= 15 mm, dtheta <= 0.04 rad) guarantees interpolation
  allowance <= 5 mm.
- Legacy R22 heuristics (visible_tracks, front_strip, TravelTrail, ApproachTrail,
  hardcoded FOCAL/HORIZON constants) are removed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

from .velocity_geometry import rotate, wrap

CELL_RADIUS_M = 0.010      # Half of a 20 mm occupancy grid cell
MAX_STEP_S_M = 0.015       # Maximum translational step between swept poses
MAX_STEP_YAW_RAD = 0.04    # Maximum yaw step between swept poses
MAX_ALLOWANCE_M = 0.005    # Guaranteed upper bound on discretization allowance


@dataclass(frozen=True)
class SingleMarginFootprint:
    """Robot rigid-body half-extents with exactly one safety margin layer."""

    half_width_m: float
    half_length_m: float
    cell_radius_m: float = CELL_RADIUS_M
    body_width_mm: int = 220
    body_length_mm: int = 204
    safety_margin_mm: int = 35

    @property
    def corner_radius_m(self) -> float:
        return math.hypot(self.half_width_m, self.half_length_m)

    @classmethod
    def from_geometry(cls, geometry, *, cell_radius_m: float = CELL_RADIUS_M) -> "SingleMarginFootprint":
        body_w = int(getattr(geometry, "body_width_mm", 220))
        body_l = int(getattr(geometry, "body_length_mm", 204))
        margin = int(getattr(geometry, "safety_margin_mm", 35))
        return cls(
            half_width_m=body_w / 2000.0 + margin / 1000.0,
            half_length_m=body_l / 2000.0 + margin / 1000.0,
            cell_radius_m=float(cell_radius_m),
            body_width_mm=body_w,
            body_length_mm=body_l,
            safety_margin_mm=margin,
        )


def rect_gap(
    x: float,
    y: float,
    radius: float,
    half_width: float,
    half_length: float,
    distance: float = 0.0,
) -> float:
    """Signed clearance of a disk (x, y, radius) from a rectangle translating along +x."""
    lo = min(distance, 0.0) - half_length
    hi = max(distance, 0.0) + half_length
    ex = max(lo - x, x - hi)
    ey = abs(y) - half_width
    outside = math.hypot(max(ex, 0.0), max(ey, 0.0))
    inside = min(max(ex, ey), 0.0)
    return outside + inside - radius


def _segment_sample_count(dist: float, dtheta: float, corner_radius: float) -> int:
    total_corner_arc = dist + corner_radius * abs(dtheta)
    return max(
        1,
        math.ceil(dist / MAX_STEP_S_M),
        math.ceil(abs(dtheta) / MAX_STEP_YAW_RAD),
        math.ceil(total_corner_arc / (2.0 * MAX_ALLOWANCE_M)),
    )


def turn_gap(
    x: float,
    y: float,
    radius: float,
    half_width: float,
    half_length: float,
    angle: float,
) -> float:
    """Signed clearance for an in-place rotation by `angle` rad about the robot center."""
    corner_r = math.hypot(half_width, half_length)
    count = _segment_sample_count(0.0, angle, corner_r)
    allowance = min(MAX_ALLOWANCE_M, corner_r * abs(angle) / (2.0 * count))
    min_gap = min(
        rect_gap(*rotate(x, y, -angle * i / count), radius, half_width, half_length)
        for i in range(count + 1)
    )
    return min_gap - allowance


def swept_poses(
    forward: float,
    left: float,
    yaw: float,
    *,
    corner_radius: float = 0.25,
) -> Iterable[tuple[float, float, float]]:
    """Fine rigid-body pose samples along a constant body-frame twist."""
    dist = math.hypot(forward, left)
    n = _segment_sample_count(dist, yaw, corner_radius)
    for i in range(n + 1):
        f = i / n
        a = yaw * f
        if abs(yaw) < 1e-4:
            yield f * forward, f * left, a
        else:
            s = math.sin(a) / yaw
            c = 2.0 * (math.sin(a * 0.5) ** 2) / yaw
            yield s * forward - c * left, c * forward + s * left, a


def twist_endpoint(forward: float, left: float, yaw: float) -> tuple[float, float, float]:
    """Exact end pose (dx, dy, yaw) of a constant body-frame twist."""
    if abs(yaw) < 1e-4:
        return (forward, left, yaw)
    s = math.sin(yaw) / yaw
    c = 2.0 * (math.sin(yaw * 0.5) ** 2) / yaw
    return (s * forward - c * left, c * forward + s * left, yaw)


def _min_clearance_poses_vs_points(
    poses: np.ndarray,
    occupied_xy: np.ndarray,
    footprint: SingleMarginFootprint,
    allowance: float,
) -> float:
    """Vectorized Single-Margin signed clearance across P poses and M occupied cell centers."""
    if occupied_xy.size == 0 or len(poses) == 0:
        return math.inf

    # poses: (P, 3), occupied_xy: (M, 2)
    dx = occupied_xy[None, :, 0] - poses[:, None, 0]
    dy = occupied_xy[None, :, 1] - poses[:, None, 1]
    cos_a = np.cos(poses[:, 2])[:, None]
    sin_a = np.sin(poses[:, 2])[:, None]

    # Transform obstacle centers into each robot pose's local frame
    u = cos_a * dx + sin_a * dy
    v = -sin_a * dx + cos_a * dy

    ex = np.abs(u) - footprint.half_length_m
    ey = np.abs(v) - footprint.half_width_m
    outside = np.hypot(np.maximum(ex, 0.0), np.maximum(ey, 0.0))
    inside = np.minimum(np.maximum(ex, ey), 0.0)
    signed = outside + inside - footprint.cell_radius_m
    return float(np.min(signed)) - allowance


def path_gap(
    disks: Sequence[tuple[float, float, float]],
    half_width: float,
    half_length: float,
    forward: float,
    left: float,
    yaw: float,
) -> float:
    """Signed clearance of a constant twist against a list of (x, y, radius) disks."""
    if not disks:
        return math.inf
    corner_r = math.hypot(half_width, half_length)
    samples = list(swept_poses(forward, left, yaw, corner_radius=corner_r))
    n = max(1, len(samples) - 1)
    allowance = min(
        MAX_ALLOWANCE_M,
        (math.hypot(forward, left) + corner_r * abs(yaw)) / (2.0 * n),
    )
    clearance = math.inf
    for dx, dy, a in samples:
        for x, y, r in disks:
            u, v = rotate(x - dx, y - dy, -a)
            clearance = min(clearance, rect_gap(u, v, r, half_width, half_length))
    return clearance - allowance


def twist_clearance(
    occupied_xy: np.ndarray,
    footprint: SingleMarginFootprint,
    forward: float,
    left: float,
    yaw: float,
) -> float:
    """Vectorized Single-Margin clearance for a constant body-frame twist."""
    if occupied_xy.size == 0:
        return math.inf
    corner_r = footprint.corner_radius_m
    samples = list(swept_poses(forward, left, yaw, corner_radius=corner_r))
    n = max(1, len(samples) - 1)
    allowance = min(
        MAX_ALLOWANCE_M,
        (math.hypot(forward, left) + corner_r * abs(yaw)) / (2.0 * n),
    )
    poses = np.asarray(samples, dtype=np.float64)
    return _min_clearance_poses_vs_points(poses, occupied_xy, footprint, allowance)


def turn_clearance(
    occupied_xy: np.ndarray,
    footprint: SingleMarginFootprint,
    angle_rad: float,
) -> float:
    """Vectorized Single-Margin clearance for an in-place rotation (vx=0, vy=0)."""
    return twist_clearance(occupied_xy, footprint, 0.0, 0.0, float(angle_rad))


def clip_local_polyline(
    waypoints_local: Sequence[tuple[float, float, float]],
    max_length_m: float = 0.45,
) -> list[tuple[float, float, float]]:
    """Prepend origin (0, 0, 0) and clip a body-frame waypoint polyline to `max_length_m`."""
    poly: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    if not waypoints_local or max_length_m <= 0.0:
        return poly

    accum = 0.0
    prev_x, prev_y, prev_yaw = 0.0, 0.0, 0.0
    for wx, wy, wyaw in waypoints_local:
        seg = math.hypot(wx - prev_x, wy - prev_y)
        dyaw = wrap(wyaw - prev_yaw)
        if seg < 1e-6:
            poly.append((wx, wy, prev_yaw + dyaw))
            prev_x, prev_y, prev_yaw = wx, wy, prev_yaw + dyaw
            continue
        if accum + seg <= max_length_m:
            poly.append((wx, wy, prev_yaw + dyaw))
            accum += seg
            prev_x, prev_y, prev_yaw = wx, wy, prev_yaw + dyaw
        else:
            frac = max(0.0, (max_length_m - accum) / seg)
            poly.append(
                (
                    prev_x + frac * (wx - prev_x),
                    prev_y + frac * (wy - prev_y),
                    prev_yaw + frac * dyaw,
                )
            )
            break
    return poly


def polyline_clearance(
    waypoints_local: Sequence[tuple[float, float, float]],
    occupied_xy: np.ndarray,
    footprint: SingleMarginFootprint,
    *,
    lookahead_m: float = 0.45,
) -> float:
    """Single-Margin swept clearance along a local LightNav waypoint chunk (clipped to lookahead)."""
    if occupied_xy.size == 0:
        return math.inf

    poly = clip_local_polyline(waypoints_local, max_length_m=lookahead_m)
    corner_r = footprint.corner_radius_m
    sampled: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    max_allow = 0.0

    for (x0, y0, a0), (x1, y1, a1) in zip(poly, poly[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        da = wrap(a1 - a0)
        n = _segment_sample_count(seg, da, corner_r)
        seg_allow = min(MAX_ALLOWANCE_M, (seg + corner_r * abs(da)) / (2.0 * n))
        max_allow = max(max_allow, seg_allow)
        for i in range(1, n + 1):
            f = i / n
            sampled.append((x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * da))

    poses = np.asarray(sampled, dtype=np.float64)
    return _min_clearance_poses_vs_points(poses, occupied_xy, footprint, max_allow)
