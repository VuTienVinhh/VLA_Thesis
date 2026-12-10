"""Layer P2: Safety Checker & Local Mecanum Trajectory Rollout Planner.

Follows docs/ARCHITECTURE.md §1.2 and §3.3 (Phase 3.2 smooth-roll primitives):
- Evaluates the native LightNav trajectory first with Single-Margin Swept-Footprint.
- Passes through to P3 whenever native clearance >= 0.
- Activates 13 fixed smooth-roll primitives (vy = 0: straight, multi-radius arcs,
  in-place turn fallback only when all straight/arcs are blocked, + standstill)
  ONLY when native clearance < 0.
- Eliminates pure strafe / high-|vy| diagonals that caused wheel drag and Hub
  ENCODER_STALL on real hardware.
- Returns control to P3 after 4 consecutive safe ticks (~320 ms hysteresis) and
  maintains Side Commitment (w_flip = 1.20) to prevent left-right oscillation.
- Holds (0, 0, 0) in LOCAL_BLOCKED if all moving candidates are unsafe; never performs
  blind reverse.
- For in-place SEARCH_SPIN (vx=0, vy=0), checks only the in-place rotation footprint.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .local_freespace import CELL_UNKNOWN, FreeSpaceGrid
from .obstacle_memory import LocalObstacleMemory
from .passage_geometry import (
    SingleMarginFootprint,
    clip_local_polyline,
    polyline_clearance,
    turn_clearance,
    twist_clearance,
    twist_endpoint,
)
from .velocity_geometry import rotate, wrap

ZERO: tuple[int, int, int] = (0, 0, 0)

LOOKAHEAD_CHECK_M = 0.45
ROLLOUT_HORIZON_S = 0.60
ROLLOUT_LOOKAHEAD_M = 0.36
HANDBACK_HYSTERESIS_TICKS = 4
ENTRY_DEBOUNCE_CLEARANCE_M = -0.03
ENTRY_DEBOUNCE_TICKS = 2
STANDSTILL_GHOST_PURGE_S = 1.0
STANDSTILL_GHOST_MAX_AGE_S = 1.2
TERRAIN_EXIT_VX_MM_S = 85
TERRAIN_EXIT_CHECK_DIST_M = 0.16
TERRAIN_EXIT_GUARD_DIST_M = 0.08
TERRAIN_EXIT_HARD_STOP_CLEARANCE_M = -0.02
TERRAIN_EXIT_REV_HARD_STOP_CLEARANCE_M = -0.05
ROLLING_TURN_MIN_CHECK_DIST_M = 0.16
ROLLING_TURN_MIN_CLEARANCE_M = 0.02
SIDE_COMMIT_FLIP_WEIGHT = 1.20
CLOSE_OBSTACLE_TURN_CLR_M = -0.10
LOCAL_BLOCKED_TIMEOUT_S = 8.0
UNKNOWN_NEAR_SPEED_SCALE = 0.65


@dataclass(frozen=True)
class MecanumPrimitive:
    """One fixed holonomic velocity primitive (m/s, m/s, rad/s)."""

    name: str
    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float

    @property
    def is_standstill(self) -> bool:
        return self.vx_m_s == 0.0 and self.vy_m_s == 0.0 and self.wz_rad_s == 0.0

    @property
    def is_in_place_turn(self) -> bool:
        return self.vx_m_s == 0.0 and self.vy_m_s == 0.0 and self.wz_rad_s != 0.0

    def hub_cmd(self) -> tuple[int, int, int]:
        return (
            round(1000.0 * self.vx_m_s),
            round(1000.0 * self.vy_m_s),
            round(1000.0 * self.wz_rad_s),
        )


def build_default_primitives() -> tuple[MecanumPrimitive, ...]:
    """Build the 13 smooth-roll primitives (vy = 0) for Phase 3.2.

    Zero pure-strafe or diagonal primitives (prevents wheel drag & ENCODER_STALL):
    - 2 Straight (reduced speed): (100, 0, 0), (60, 0, 0)
    - 8 Multi-radius smooth arcs: (80, 0, +-150/+-250/+-350), (50, 0, +-320)
    - 2 In-place turn fallbacks: (0, 0, +-280) (selected only if all arcs/straights blocked)
    - 1 Standstill fallback: (0, 0, 0)
    """
    primitives: list[MecanumPrimitive] = [
        # 2 Straight (reduced speed)
        MecanumPrimitive("straight_100", 0.10, 0.0, 0.0),
        MecanumPrimitive("straight_060", 0.06, 0.0, 0.0),
    ]
    # 6 Arcs at vx=0.08 m/s: wz in {-0.35, -0.25, -0.15, +0.15, +0.25, +0.35}
    for wz in (-0.35, -0.25, -0.15, 0.15, 0.25, 0.35):
        side = "l" if wz > 0 else "r"
        primitives.append(MecanumPrimitive(f"arc_080_{side}{round(abs(wz) * 1000):03d}", 0.08, 0.0, wz))
    # 2 Tighter arcs at vx=0.05 m/s: wz in {-0.32, +0.32}
    for wz in (-0.32, 0.32):
        side = "l" if wz > 0 else "r"
        primitives.append(MecanumPrimitive(f"arc_050_{side}{round(abs(wz) * 1000):03d}", 0.05, 0.0, wz))
    # 2 In-place turn fallbacks: (0, 0, +-280 mrad/s)
    for wz in (-0.28, 0.28):
        side = "l" if wz > 0 else "r"
        primitives.append(MecanumPrimitive(f"turn_{side}{round(abs(wz) * 1000):03d}", 0.0, 0.0, wz))
    # 1 Standstill fallback
    primitives.append(MecanumPrimitive("standstill", 0.0, 0.0, 0.0))
    return tuple(primitives)


DEFAULT_PRIMITIVES: tuple[MecanumPrimitive, ...] = build_default_primitives()


def build_mecanum_diagonal_primitives() -> tuple[MecanumPrimitive, ...]:
    """Build the 17 Phase 6 primitives: 13 smooth-roll primitives + 4 gentle forward-dominant diagonals."""
    return DEFAULT_PRIMITIVES + (
        MecanumPrimitive("diag_090_l050", 0.09, +0.050, 0.0),
        MecanumPrimitive("diag_090_r050", 0.09, -0.050, 0.0),
        MecanumPrimitive("diag_075_l045", 0.075, +0.045, 0.0),
        MecanumPrimitive("diag_075_r045", 0.075, -0.045, 0.0),
    )


MECANUM_DIAGONAL_PRIMITIVES: tuple[MecanumPrimitive, ...] = build_mecanum_diagonal_primitives()


def _primitive_side(prim: MecanumPrimitive) -> int:
    """Return +1 for left-curving/strafing, -1 for right, 0 for straight/standstill."""
    if prim.wz_rad_s > 1e-4:
        return 1
    if prim.wz_rad_s < -1e-4:
        return -1
    if prim.vy_m_s > 1e-4:
        return 1
    if prim.vy_m_s < -1e-4:
        return -1
    return 0


@dataclass(frozen=True)
class SafetyDecision:
    """Layer P2 arbitration result and telemetry fields for safety_eval JSONL."""

    action: str                        # "PASS_THROUGH" | "ROLLOUT" | "BLOCKED"
    active_layer: str                  # "P3_TRACKER" | "P2_ROLLOUT" | "P2_BLOCKED"
    mode: str | None                   # None (P3 decides) | "LOCAL_AVOID" | "LOCAL_BLOCKED"
    cmd: tuple[int, int, int] | None   # None for PASS_THROUGH, else (vx, vy, wz)
    lightnav_safe: bool
    min_clearance_m: float | None
    occupied_cells: int
    free_ratio: float | None
    unknown_ratio: float | None
    rollout_active: bool
    chosen_primitive: str | None
    handback_count: int
    memory_cells: int = 0
    avoid_side: int = 0
    speed_scale: float = 1.0
    timed_out: bool = False
    finish_reason: str | None = None

    def safety_eval_fields(self) -> dict:
        return {
            "lightnav_safe": self.lightnav_safe,
            "min_clearance_m": (
                None
                if (self.min_clearance_m is None or not math.isfinite(self.min_clearance_m))
                else round(self.min_clearance_m, 4)
            ),
            "occupied_cells": self.occupied_cells,
            "memory_cells": self.memory_cells,
            "free_ratio": self.free_ratio,
            "unknown_ratio": self.unknown_ratio,
            "rollout_active": self.rollout_active,
            "chosen_primitive": self.chosen_primitive,
            "handback_count": self.handback_count,
        }


def odom_trajectory_to_local(
    trajectory_odom: Sequence[tuple[float, float, float]],
    robot_pose: tuple[float, float, float],
) -> list[tuple[float, float, float]]:
    """Transform an odom-frame waypoint sequence into the current robot body frame."""
    px, py, pyaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    local: list[tuple[float, float, float]] = []
    for wx, wy, wyaw in trajectory_odom:
        lx, ly = rotate(float(wx) - px, float(wy) - py, -pyaw)
        local.append((lx, ly, wrap(float(wyaw) - pyaw)))
    return local


class LocalPlanner:
    """Layer P2 Single-Margin safety verifier, obstacle memory, and smooth-roll planner."""

    def __init__(
        self,
        geometry,
        *,
        primitives: Sequence[MecanumPrimitive] = DEFAULT_PRIMITIVES,
        obstacle_memory: LocalObstacleMemory | None = None,
        lookahead_m: float = LOOKAHEAD_CHECK_M,
        horizon_s: float = ROLLOUT_HORIZON_S,
        handback_cycles: int = HANDBACK_HYSTERESIS_TICKS,
        blocked_timeout_s: float = LOCAL_BLOCKED_TIMEOUT_S,
        w_pos: float = 3.0,
        w_yaw: float = 0.6,
        w_clear: float = 0.04,
        w_smooth: float = 1.5,
        w_flip: float = SIDE_COMMIT_FLIP_WEIGHT,
    ) -> None:
        self.footprint = SingleMarginFootprint.from_geometry(geometry)
        self.memory = (
            obstacle_memory
            if obstacle_memory is not None
            else LocalObstacleMemory(footprint=self.footprint)
        )
        self.primitives = tuple(primitives)
        self.lookahead_m = float(lookahead_m)
        self.horizon_s = float(horizon_s)
        self.handback_cycles = max(1, int(handback_cycles))
        self.blocked_timeout_s = float(blocked_timeout_s)
        self.w_pos = float(w_pos)
        self.w_yaw = float(w_yaw)
        self.w_clear = float(w_clear)
        self.w_smooth = float(w_smooth)
        self.w_flip = float(w_flip)

        self.rollout_active: bool = False
        self.handback_count: int = 0
        self.unsafe_entry_count: int = 0
        self.blocked_since: float | None = None
        self.prev_u: tuple[float, float, float] | None = None
        self.avoid_side: int = 0

    def reset(self) -> None:
        """Clear rollout, side commitment, memory, and block timers (on STOP or session reset)."""
        self.rollout_active = False
        self.handback_count = 0
        self.unsafe_entry_count = 0
        self.blocked_since = None
        self.prev_u = None
        self.avoid_side = 0
        self.memory.reset()

    def _near_unknown_speed_scale(
        self,
        local_poly: Sequence[tuple[float, float, float]],
        grid: FreeSpaceGrid,
    ) -> float:
        """Slow gently if near-field path passes through UNKNOWN cells in a calibrated live grid."""
        if grid.calibration_mode == "uncalibrated" or grid.stale or grid.free_cells == 0:
            return 1.0
        near = clip_local_polyline(local_poly[1:], max_length_m=0.30)
        if len(near) < 2:
            return 1.0
        unk_hits = 0
        total_pts = 0
        for (x0, y0, _), (x1, y1, _) in zip(near, near[1:]):
            steps = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / 0.04))
            for i in range(1, steps + 1):
                f = i / steps
                sx = x0 + f * (x1 - x0)
                sy = y0 + f * (y1 - y0)
                # Skip blind zone directly under the chassis (< 0.16 m)
                if sx < 0.16:
                    continue
                total_pts += 1
                if grid.cell_state_at(sx, sy) == CELL_UNKNOWN:
                    unk_hits += 1
        if total_pts >= 3 and (unk_hits / total_pts) >= 0.65:
            return UNKNOWN_NEAR_SPEED_SCALE
        return 1.0

    def _rollout_lookahead_clearance(
        self,
        occupied_xy: np.ndarray,
        prim: MecanumPrimitive,
    ) -> float:
        """Curve-plus-tangent clearance over `ROLLOUT_LOOKAHEAD_M` so straight primitives do
        not drive blindly into an obstacle 25-40 cm ahead before initiating smooth arcs.
        """
        if prim.vx_m_s <= 1e-4 or occupied_xy.size == 0:
            return math.inf
        if abs(prim.vy_m_s) > 1e-4 and abs(prim.wz_rad_s) <= 1e-4:
            t_curve = min(1.60, ROLLOUT_LOOKAHEAD_M / prim.vx_m_s)
        else:
            t_curve = 0.90
        if abs(prim.wz_rad_s) > 1e-4:
            t_curve = min(t_curve, 0.36 / abs(prim.wz_rad_s))
        t_curve = max(t_curve, self.horizon_s)
        d_curve = prim.vx_m_s * t_curve
        l_curve = prim.vy_m_s * t_curve
        yaw_c = prim.wz_rad_s * t_curve
        clr_c = twist_clearance(occupied_xy, self.footprint, d_curve, l_curve, yaw_c)
        rem = ROLLOUT_LOOKAHEAD_M - d_curve
        if rem <= 0.01:
            return clr_c
        ex, ey, eyaw = twist_endpoint(d_curve, l_curve, yaw_c)
        c, s = math.cos(eyaw), math.sin(eyaw)
        dx = occupied_xy[:, 0] - ex
        dy = occupied_xy[:, 1] - ey
        obs_end = np.column_stack((c * dx + s * dy, -s * dx + c * dy))
        clr_ext = twist_clearance(obs_end, self.footprint, rem, 0.0, 0.0)
        return min(clr_c, clr_ext)

    def _score_candidates(
        self,
        candidates: Sequence[MecanumPrimitive],
        ref_point: tuple[float, float, float],
        occupied_xy: np.ndarray,
        *,
        native_clr: float = 0.0,
    ) -> tuple[MecanumPrimitive | None, float]:
        """Score a group of collision-free primitives and return the lowest-cost match."""
        ref_x, ref_y, ref_yaw = ref_point
        best_prim: MecanumPrimitive | None = None
        best_cost = math.inf
        best_clr = -math.inf

        for prim in candidates:
            fwd = prim.vx_m_s * self.horizon_s
            left = prim.vy_m_s * self.horizon_s
            yaw = prim.wz_rad_s * self.horizon_s
            clr = twist_clearance(occupied_xy, self.footprint, fwd, left, yaw)
            if clr < 0.0:
                continue

            prim_side = _primitive_side(prim)
            look_pen = 0.0
            if prim.vx_m_s > 1e-4:
                clr_look = self._rollout_lookahead_clearance(occupied_xy, prim)
                if clr_look < 0.0:
                    if native_clr < CLOSE_OBSTACLE_TURN_CLR_M and (
                        prim.name.startswith(("arc_050_", "straight_", "diag_075_"))
                        or (self.avoid_side != 0 and prim_side != 0 and prim_side != self.avoid_side)
                    ):
                        continue
                    look_pen = 1.2 + 5.0 * abs(clr_look)

            end_x, end_y, end_yaw = twist_endpoint(fwd, left, yaw)
            pos_err = math.hypot(end_x - ref_x, end_y - ref_y)
            yaw_err = abs(wrap(end_yaw - ref_yaw))
            clr_pen = 1.0 / max(min(clr, 0.20), 0.02)
            if self.prev_u is not None:
                smooth_err = math.sqrt(
                    (prim.vx_m_s - self.prev_u[0]) ** 2
                    + (prim.vy_m_s - self.prev_u[1]) ** 2
                    + 0.15 * (prim.wz_rad_s - self.prev_u[2]) ** 2
                )
            else:
                smooth_err = 0.0

            flip_pen = (
                self.w_flip
                if (self.avoid_side != 0 and prim_side != 0 and prim_side != self.avoid_side)
                else 0.0
            )

            holonomic_bonus = (
                -0.10
                if (
                    abs(prim.vy_m_s) > 1e-4
                    and abs(prim.wz_rad_s) <= 1e-4
                    and look_pen == 0.0
                    and abs(ref_yaw) < 0.45
                )
                else 0.0
            )
            cost = (
                self.w_pos * pos_err
                + self.w_yaw * yaw_err
                + self.w_clear * clr_pen
                + self.w_smooth * smooth_err
                + flip_pen
                + look_pen
                + holonomic_bonus
            )
            if cost < best_cost:
                best_cost = cost
                best_prim = prim
                best_clr = clr

        return best_prim, best_clr

    def _select_primitive(
        self,
        ref_point: tuple[float, float, float],
        occupied_xy: np.ndarray,
        *,
        native_clr: float = 0.0,
    ) -> tuple[MecanumPrimitive, float]:
        """Score smooth forward/arc primitives first; use in-place turn only if all blocked."""
        rolling = [
            p for p in self.primitives if not p.is_standstill and not p.is_in_place_turn
        ]
        best_prim, best_clr = self._score_candidates(
            rolling, ref_point, occupied_xy, native_clr=native_clr
        )
        if best_prim is not None:
            return best_prim, best_clr

        turns = [p for p in self.primitives if p.is_in_place_turn]
        best_turn, best_turn_clr = self._score_candidates(
            turns, ref_point, occupied_xy, native_clr=native_clr
        )
        if best_turn is not None:
            return best_turn, best_turn_clr

        standstill = next(
            (p for p in self.primitives if p.is_standstill),
            MecanumPrimitive("standstill", 0.0, 0.0, 0.0),
        )
        return standstill, -math.inf

    def evaluate(
        self,
        trajectory_odom: Sequence[tuple[float, float, float]],
        robot_pose: tuple[float, float, float],
        grid: FreeSpaceGrid | None,
        now: float,
        *,
        capture_pose: tuple[float, float, float] | None = None,
    ) -> SafetyDecision:
        """Evaluate native LightNav trajectory on the local 3-state grid + obstacle memory."""
        if grid is None:
            self.reset()
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=None,
                occupied_cells=0,
                free_ratio=None,
                unknown_ratio=None,
                rollout_active=False,
                chosen_primitive=None,
                handback_count=0,
                memory_cells=0,
            )

        mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
        local_wps = odom_trajectory_to_local(trajectory_odom, robot_pose)
        return self._evaluate_with_occupied(
            local_wps,
            grid,
            mem_snap.occupied_xy,
            mem_snap.memory_cells,
            now,
            robot_pose=robot_pose,
            capture_pose=capture_pose,
        )

    def evaluate_local(
        self,
        waypoints_local: Sequence[tuple[float, float, float]],
        grid: FreeSpaceGrid | None,
        now: float,
        *,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        capture_pose: tuple[float, float, float] | None = None,
    ) -> SafetyDecision:
        """Evaluate a body-frame LightNav waypoint sequence against the local grid + memory."""
        if grid is None:
            self.reset()
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=None,
                occupied_cells=0,
                free_ratio=None,
                unknown_ratio=None,
                rollout_active=False,
                chosen_primitive=None,
                handback_count=0,
                memory_cells=0,
            )

        mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
        return self._evaluate_with_occupied(
            waypoints_local,
            grid,
            mem_snap.occupied_xy,
            mem_snap.memory_cells,
            now,
            robot_pose=robot_pose,
            capture_pose=capture_pose,
        )

    def _evaluate_with_occupied(
        self,
        waypoints_local: Sequence[tuple[float, float, float]],
        grid: FreeSpaceGrid,
        occ_xy: np.ndarray,
        memory_cells: int,
        now: float,
        *,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        capture_pose: tuple[float, float, float] | None = None,
    ) -> SafetyDecision:
        clipped = clip_local_polyline(waypoints_local, max_length_m=self.lookahead_m)
        native_clr = polyline_clearance(
            waypoints_local, occ_xy, self.footprint, lookahead_m=self.lookahead_m
        )
        lightnav_safe = native_clr >= 0.0
        speed_scale = self._near_unknown_speed_scale(clipped, grid) if lightnav_safe else 1.0

        # Case 1: Not currently in rollout and native path is safe -> immediate pass-through
        if not self.rollout_active and lightnav_safe:
            self.blocked_since = None
            self.handback_count = 0
            self.unsafe_entry_count = 0
            self.avoid_side = 0
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=native_clr,
                occupied_cells=grid.occupied_cells,
                free_ratio=grid.free_ratio,
                unknown_ratio=grid.unknown_ratio,
                rollout_active=False,
                chosen_primitive=None,
                handback_count=0,
                memory_cells=memory_cells,
                avoid_side=0,
                speed_scale=speed_scale,
            )

        # Case 1b: Entry debounce for mild boundary noise (-0.03 <= min_clearance_m < 0.0)
        if not self.rollout_active and not lightnav_safe:
            self.unsafe_entry_count += 1
            if (
                native_clr >= ENTRY_DEBOUNCE_CLEARANCE_M
                and self.unsafe_entry_count < ENTRY_DEBOUNCE_TICKS
            ):
                self.blocked_since = None
                self.handback_count = 0
                self.avoid_side = 0
                return SafetyDecision(
                    action="PASS_THROUGH",
                    active_layer="P3_TRACKER",
                    mode=None,
                    cmd=None,
                    lightnav_safe=False,
                    min_clearance_m=native_clr,
                    occupied_cells=grid.occupied_cells,
                    free_ratio=grid.free_ratio,
                    unknown_ratio=grid.unknown_ratio,
                    rollout_active=False,
                    chosen_primitive=None,
                    handback_count=0,
                    memory_cells=memory_cells,
                    avoid_side=0,
                    speed_scale=speed_scale,
                )
            self.rollout_active = True
            self.handback_count = 0
            self.unsafe_entry_count = 0
        elif self.rollout_active and lightnav_safe:
            # Case 2: Currently in rollout and native path became safe -> hysteresis handback
            self.unsafe_entry_count = 0
            self.handback_count += 1
            if self.handback_count >= self.handback_cycles:
                hb = self.handback_count
                self.rollout_active = False
                self.handback_count = 0
                self.blocked_since = None
                self.prev_u = None
                self.avoid_side = 0
                return SafetyDecision(
                    action="PASS_THROUGH",
                    active_layer="P3_TRACKER",
                    mode=None,
                    cmd=None,
                    lightnav_safe=True,
                    min_clearance_m=native_clr,
                    occupied_cells=grid.occupied_cells,
                    free_ratio=grid.free_ratio,
                    unknown_ratio=grid.unknown_ratio,
                    rollout_active=False,
                    chosen_primitive=None,
                    handback_count=hb,
                    memory_cells=memory_cells,
                    avoid_side=0,
                    speed_scale=speed_scale,
                )
        else:
            self.rollout_active = True
            self.handback_count = 0
            self.unsafe_entry_count = 0

        # Case 3: Native path unsafe (or awaiting safe handback ticks) -> Local Mecanum Rollout
        ref_point = clipped[-1] if clipped else (0.25, 0.0, 0.0)
        chosen, chosen_clr = self._select_primitive(ref_point, occ_xy, native_clr=native_clr)

        # Escape stale blind-spot ghost obstacles if stuck in standstill > 1.0 s with clear live camera
        if (
            chosen.is_standstill
            and self.blocked_since is not None
            and (now - self.blocked_since) > STANDSTILL_GHOST_PURGE_S
            and not grid.stale
            and grid.occupied_cells == 0
        ):
            evicted = self.memory.purge_older_than(now, max_age_s=STANDSTILL_GHOST_MAX_AGE_S)
            if evicted > 0:
                mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
                occ_xy = mem_snap.occupied_xy
                memory_cells = mem_snap.memory_cells
                native_clr = polyline_clearance(
                    waypoints_local, occ_xy, self.footprint, lookahead_m=self.lookahead_m
                )
                lightnav_safe = native_clr >= 0.0
                if lightnav_safe:
                    self.handback_count += 1
                    if self.handback_count >= self.handback_cycles:
                        hb = self.handback_count
                        self.rollout_active = False
                        self.handback_count = 0
                        self.blocked_since = None
                        self.prev_u = None
                        self.avoid_side = 0
                        return SafetyDecision(
                            action="PASS_THROUGH",
                            active_layer="P3_TRACKER",
                            mode=None,
                            cmd=None,
                            lightnav_safe=True,
                            min_clearance_m=native_clr,
                            occupied_cells=grid.occupied_cells,
                            free_ratio=grid.free_ratio,
                            unknown_ratio=grid.unknown_ratio,
                            rollout_active=False,
                            chosen_primitive=None,
                            handback_count=hb,
                            memory_cells=memory_cells,
                            avoid_side=0,
                            speed_scale=self._near_unknown_speed_scale(clipped, grid),
                        )
                chosen, chosen_clr = self._select_primitive(ref_point, occ_xy, native_clr=native_clr)

        if chosen.is_standstill:
            if self.blocked_since is None:
                self.blocked_since = now
            timed_out = (now - self.blocked_since) >= self.blocked_timeout_s
            self.prev_u = (0.0, 0.0, 0.0)
            return SafetyDecision(
                action="BLOCKED",
                active_layer="P2_BLOCKED",
                mode="LOCAL_BLOCKED",
                cmd=ZERO,
                lightnav_safe=lightnav_safe,
                min_clearance_m=native_clr,
                occupied_cells=grid.occupied_cells,
                free_ratio=grid.free_ratio,
                unknown_ratio=grid.unknown_ratio,
                rollout_active=True,
                chosen_primitive=chosen.name,
                handback_count=self.handback_count,
                memory_cells=memory_cells,
                avoid_side=self.avoid_side,
                timed_out=timed_out,
                finish_reason="LOCAL_PATH_BLOCKED" if timed_out else None,
            )

        chosen_side = _primitive_side(chosen)
        if chosen_side != 0:
            self.avoid_side = chosen_side
        self.blocked_since = None
        self.prev_u = (chosen.vx_m_s, chosen.vy_m_s, chosen.wz_rad_s)
        return SafetyDecision(
            action="ROLLOUT",
            active_layer="P2_ROLLOUT",
            mode="LOCAL_AVOID",
            cmd=chosen.hub_cmd(),
            lightnav_safe=lightnav_safe,
            min_clearance_m=native_clr if not lightnav_safe else chosen_clr,
            occupied_cells=grid.occupied_cells,
            free_ratio=grid.free_ratio,
            unknown_ratio=grid.unknown_ratio,
            rollout_active=True,
            chosen_primitive=chosen.name,
            handback_count=self.handback_count,
            memory_cells=memory_cells,
            avoid_side=self.avoid_side,
        )

    def evaluate_in_place_spin(
        self,
        wz_mrad_s: int,
        grid: FreeSpaceGrid | None,
        now: float,
        *,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        capture_pose: tuple[float, float, float] | None = None,
    ) -> SafetyDecision:
        """Check only the in-place rotation swept footprint during SEARCH_SPIN (vx=0, vy=0).

        Obstacles 40-45 cm ahead are outside the rotation footprint and do not block spinning.
        """
        if grid is None:
            self.blocked_since = None
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=None,
                occupied_cells=0,
                free_ratio=None,
                unknown_ratio=None,
                rollout_active=False,
                chosen_primitive=None,
                handback_count=0,
                memory_cells=0,
            )

        mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
        # By symmetry of a centered rectangle, a 90-deg sweep checks the full in-place
        # rotation envelope (~corner_radius ~25 cm) while ignoring obstacles 40-45 cm ahead.
        spin_sign = 1.0 if wz_mrad_s >= 0 else -1.0
        angle_rad = spin_sign * max(abs(float(wz_mrad_s) / 1000.0) * self.horizon_s, math.pi * 0.5)
        spin_clr = turn_clearance(mem_snap.occupied_xy, self.footprint, angle_rad)
        if (
            spin_clr < 0.0
            and self.blocked_since is not None
            and (now - self.blocked_since) > STANDSTILL_GHOST_PURGE_S
            and not grid.stale
            and grid.occupied_cells == 0
        ):
            if self.memory.purge_older_than(now, max_age_s=STANDSTILL_GHOST_MAX_AGE_S) > 0:
                mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
                spin_clr = turn_clearance(mem_snap.occupied_xy, self.footprint, angle_rad)

        if spin_clr >= 0.0:
            self.blocked_since = None
            self.rollout_active = False
            self.handback_count = 0
            self.unsafe_entry_count = 0
            self.avoid_side = 0
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=spin_clr,
                occupied_cells=grid.occupied_cells,
                free_ratio=grid.free_ratio,
                unknown_ratio=grid.unknown_ratio,
                rollout_active=False,
                chosen_primitive=None,
                handback_count=0,
                memory_cells=mem_snap.memory_cells,
            )

        if self.blocked_since is None:
            self.blocked_since = now
        timed_out = (now - self.blocked_since) >= self.blocked_timeout_s
        return SafetyDecision(
            action="BLOCKED",
            active_layer="P2_BLOCKED",
            mode="LOCAL_BLOCKED",
            cmd=ZERO,
            lightnav_safe=False,
            min_clearance_m=spin_clr,
            occupied_cells=grid.occupied_cells,
            free_ratio=grid.free_ratio,
            unknown_ratio=grid.unknown_ratio,
            rollout_active=True,
            chosen_primitive="standstill",
            handback_count=0,
            memory_cells=mem_snap.memory_cells,
            timed_out=timed_out,
            finish_reason="LOCAL_PATH_BLOCKED" if timed_out else None,
        )

    def evaluate_rolling_turn(
        self,
        vx_mm_s: int,
        wz_mrad_s: int,
        grid: FreeSpaceGrid | None,
        now: float,
        *,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        capture_pose: tuple[float, float, float] | None = None,
    ) -> SafetyDecision:
        """Check whether a gentle rolling-turn (vx>0, vy=0, wz!=0) is clear ahead during spin-stall."""
        if grid is None:
            self.blocked_since = None
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=None,
                occupied_cells=0,
                free_ratio=None,
                unknown_ratio=None,
                rollout_active=False,
                chosen_primitive="rolling_turn",
                handback_count=0,
                memory_cells=0,
            )

        mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
        fwd = (float(vx_mm_s) / 1000.0) * self.horizon_s
        yaw = (float(wz_mrad_s) / 1000.0) * self.horizon_s
        clr_short = twist_clearance(mem_snap.occupied_xy, self.footprint, fwd, 0.0, yaw)
        look_fwd = max(fwd, ROLLING_TURN_MIN_CHECK_DIST_M)
        look_yaw = yaw * (look_fwd / fwd) if fwd > 1e-4 else yaw
        clr_look = twist_clearance(mem_snap.occupied_xy, self.footprint, look_fwd, 0.0, look_yaw)
        clr = min(clr_short, clr_look)
        if clr >= ROLLING_TURN_MIN_CLEARANCE_M:
            self.blocked_since = None
            self.rollout_active = False
            self.handback_count = 0
            self.avoid_side = 0
            return SafetyDecision(
                action="PASS_THROUGH",
                active_layer="P3_TRACKER",
                mode=None,
                cmd=None,
                lightnav_safe=True,
                min_clearance_m=clr,
                occupied_cells=grid.occupied_cells,
                free_ratio=grid.free_ratio,
                unknown_ratio=grid.unknown_ratio,
                rollout_active=False,
                chosen_primitive="rolling_turn",
                handback_count=0,
                memory_cells=mem_snap.memory_cells,
            )

        return SafetyDecision(
            action="BLOCKED",
            active_layer="P2_BLOCKED",
            mode="LOCAL_BLOCKED",
            cmd=ZERO,
            lightnav_safe=False,
            min_clearance_m=clr,
            occupied_cells=grid.occupied_cells,
            free_ratio=grid.free_ratio,
            unknown_ratio=grid.unknown_ratio,
            rollout_active=True,
            chosen_primitive="standstill",
            handback_count=0,
            memory_cells=mem_snap.memory_cells,
        )

    def evaluate_terrain_exit(
        self,
        grid: FreeSpaceGrid | None,
        now: float,
        *,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        capture_pose: tuple[float, float, float] | None = None,
        vx_mm_s: int = TERRAIN_EXIT_VX_MM_S,
        check_dist_m: float = TERRAIN_EXIT_GUARD_DIST_M,
        locked_sign: int = 0,
        hard_stop_clearance_m: float = TERRAIN_EXIT_HARD_STOP_CLEARANCE_M,
    ) -> SafetyDecision:
        """Check short straight clearance (vy=0, wz=0) for Hub TURN_BIND -> TERRAIN_EXIT.

        Phase 6 forward-only unlock policy:
        - locked_sign >= 0 (default & Hub forward lock): ALWAYS uses forward (+speed, 0, 0)
          ("terrain_exit_fwd") and NEVER self-selects (-speed, 0, 0). Holds ZERO
          ("terrain_exit_hold") if near-field clearance over check_dist_m (0.08 m) is
          below hard_stop_clearance_m (-0.02 m).
        - locked_sign < 0 (ONLY when Hub explicitly emits TERRAIN_AXIS with vx < 0):
          keeps (-speed, 0, 0) ("terrain_exit_rev").
        """
        speed = abs(int(vx_mm_s))
        mem_snap = self.memory.update(grid, robot_pose, now, capture_pose=capture_pose)
        guard_dist = max(0.0, float(check_dist_m))
        fwd_clr = twist_clearance(mem_snap.occupied_xy, self.footprint, guard_dist, 0.0, 0.0)
        rev_clr = twist_clearance(mem_snap.occupied_xy, self.footprint, -guard_dist, 0.0, 0.0)
        hard_stop = float(hard_stop_clearance_m)
        rev_hard_stop = float(TERRAIN_EXIT_REV_HARD_STOP_CLEARANCE_M)

        if locked_sign == 0:
            if fwd_clr >= hard_stop:
                cmd: tuple[int, int, int] = (speed, 0, 0)
                prim_name = "terrain_exit_fwd"
                active_clr = fwd_clr
            elif rev_clr >= hard_stop:
                cmd = (-speed, 0, 0)
                prim_name = "terrain_exit_rev"
                active_clr = rev_clr
            elif max(fwd_clr, rev_clr) >= rev_hard_stop:
                if fwd_clr >= rev_clr:
                    cmd = (speed, 0, 0)
                    prim_name = "terrain_exit_fwd"
                    active_clr = fwd_clr
                else:
                    cmd = (-speed, 0, 0)
                    prim_name = "terrain_exit_rev"
                    active_clr = rev_clr
            else:
                cmd = ZERO
                prim_name = "terrain_exit_hold"
                active_clr = max(fwd_clr, rev_clr)
        elif locked_sign < 0:
            if rev_clr < rev_hard_stop:
                cmd = ZERO
                prim_name = "terrain_exit_hold"
            else:
                cmd = (-speed, 0, 0)
                prim_name = "terrain_exit_rev"
            active_clr = rev_clr
        else:
            if fwd_clr < hard_stop:
                cmd = ZERO
                prim_name = "terrain_exit_hold"
            else:
                cmd = (speed, 0, 0)
                prim_name = "terrain_exit_fwd"
            active_clr = fwd_clr

        return SafetyDecision(
            action="TERRAIN_EXIT",
            active_layer="P2_TERRAIN",
            mode="TERRAIN_EXIT",
            cmd=cmd,
            lightnav_safe=active_clr >= 0.0,
            min_clearance_m=None if (grid is None and mem_snap.occupied_xy.size == 0) else active_clr,
            occupied_cells=0 if grid is None else grid.occupied_cells,
            free_ratio=None if grid is None else grid.free_ratio,
            unknown_ratio=None if grid is None else grid.unknown_ratio,
            rollout_active=self.rollout_active,
            chosen_primitive=prim_name,
            handback_count=self.handback_count,
            memory_cells=mem_snap.memory_cells,
            avoid_side=self.avoid_side,
        )
