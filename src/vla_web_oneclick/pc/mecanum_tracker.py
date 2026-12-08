"""Layer P3: Holonomic Mecanum Trajectory Tracker (NumPy SQP/Gauss-Newton) + CommandRamp."""
from __future__ import annotations

from collections import deque
import math
import time
from typing import Sequence

import numpy as np

from .velocity_geometry import rotate, wrap

ZERO: tuple[int, int, int] = (0, 0, 0)

# Hub hardware velocity envelope (VLA_VELOCITY_V1)
VX_MIN_M_S = -0.06
VX_MAX_M_S = 0.12
VY_MAX_M_S = 0.04
VY_SUPPRESS_WZ_RAD_S = 0.15
VY_SUPPRESS_MIN_VX_M_S = 0.04
V_NORM_MAX_M_S = 0.12
WZ_MAX_DEFAULT_RAD_S = 0.35
WZ_MAX_MIN_RAD_S = 0.35
WZ_MAX_MAX_RAD_S = 0.75

# Gentle in-place turn / search spin parameters
APOS_ROT_LEFT_ID = 1297
APOS_ROT_RIGHT_ID = 1298
APOS_TURN_RATE_RAD_S = 0.30
SEARCH_SPIN_MRAD_S = 300
SEARCH_ROLLING_VX_MM_S = 45
SEARCH_ROLLING_WZ_MRAD_S = 280
SEARCH_SPIN_STALL_WINDOW_S = 2.0
SEARCH_SPIN_STALL_MIN_YAW_RAD = 0.08
SEARCH_TIMEOUT_S = 25.0
SEARCH_STUCK_MIN_SWEEP_DEG = 90.0
SEARCH_FULL_SWEEP_DEG = 320.0
SEARCH_SPIN_CYCLE_TIMEOUT_S = 30.0
EXPLORE_MOVE_TARGET_DIST_M = 1.6
EXPLORE_MOVE_MAX_DURATION_S = 16.0
EXPLORE_MAX_CYCLES = 3
SEARCH_TOTAL_TIMEOUT_S = 120.0
EXPLORE_BLOCKED_TIMEOUT_S = 3.0
EXPLORE_NO_PROGRESS_TIMEOUT_S = 4.0
EXPLORE_NO_PROGRESS_MIN_DIST_M = 0.08
EXPLORE_ALIGN_TOL_RAD = 0.22
EXPLORE_ALIGN_MIN_TURN_RAD = 0.26
EXPLORE_ALIGN_TIMEOUT_S = 12.0
EXPLORE_NUM_SECTORS = 12
EXPLORE_ANTI_BACKTRACK_FACTOR = 0.65
EXPLORE_ANTI_BACKTRACK_HALF_ANGLE_RAD = math.pi / 4.0
SEARCH_LOST_CONFIRM_PREDS = 4
SEARCH_TARGET_YAW_DEADBAND_RAD = 0.08
NEAR_ZERO_DIST_M = 0.03
NEAR_ZERO_YAW_RAD = 0.05

# Deadbands to avoid micro-oscillation at the waypoint
POS_DEADBAND_M = 0.006
YAW_DEADBAND_RAD = 0.015


class CommandRamp:
    """Limit changes to velocity commands across successive PC control ticks."""

    DRIVE_ACCEL = 240.0  # mm/s^2 as a body-frame vector
    YAW_ACCEL = 760.0    # mrad/s^2

    def __init__(self) -> None:
        self.axes: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.at: float | None = None

    def reset(self) -> None:
        self.axes = (0.0, 0.0, 0.0)
        self.at = None

    def update(self, axes: tuple[int, int, int], now: float, run: bool) -> tuple[int, int, int]:
        dt = min(0.12, max(0.0, now - self.at)) if self.at is not None else 0.08
        self.at = now
        if not run:
            self.axes = (0.0, 0.0, 0.0)
            return ZERO

        x, y, yaw = self.axes
        dx, dy, dw = (float(target) - old for target, old in zip(axes, self.axes))
        if dt > 0.0:
            scale = max(1.0, math.hypot(dx, dy) / (self.DRIVE_ACCEL * dt))
            dyaw = self.YAW_ACCEL * dt
            self.axes = (
                x + dx / scale,
                y + dy / scale,
                yaw + min(dyaw, max(-dyaw, dw)),
            )
        return tuple(round(value) for value in self.axes)  # type: ignore[return-value]


def build_pose_aligned_reference(
    trajectory_odom: Sequence[tuple[float, float, float]],
    robot_pose: tuple[float, float, float],
    *,
    horizon: int = 5,
    weights: tuple[float, float, float] = (1.0, 1.0, 0.25),
) -> np.ndarray:
    """Build an N-step pose-aligned reference in odom frame for K=1 or K=2..10 chunks."""
    points = np.asarray(trajectory_odom, dtype=np.float64)
    pose = np.asarray(robot_pose, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("trajectory_odom must be a non-empty Kx3 sequence")
    if pose.shape != (3,) or not np.all(np.isfinite(pose)):
        raise ValueError("robot_pose must be a finite 3-vector")
    if not np.all(np.isfinite(points)):
        raise ValueError("trajectory_odom must contain only finite values")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    # K = 1 fallback: linearly interpolate N steps from current pose to the single waypoint.
    if len(points) == 1:
        gx, gy, gyaw = float(points[0, 0]), float(points[0, 1]), float(points[0, 2])
        px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
        dyaw = wrap(gyaw - pyaw)
        alphas = np.linspace(1.0 / horizon, 1.0, horizon)
        ref = np.empty((horizon, 3), dtype=np.float64)
        ref[:, 0] = px + alphas * (gx - px)
        ref[:, 1] = py + alphas * (gy - py)
        ref[:, 2] = pyaw + alphas * dyaw
        return ref

    cost_weights = np.asarray(weights, dtype=np.float64)
    errors = points - pose
    errors[:, 2] = [wrap(float(v)) for v in errors[:, 2]]
    nearest_index = int(np.argmin(np.sum(errors * errors * cost_weights, axis=1)))

    # Because origin_in_rows=False, points[0] is already one step ahead of capture_pose.
    # Avoid skipping points[0] while the robot has not yet reached it.
    if nearest_index == 0:
        d0 = math.hypot(float(errors[0, 0]), float(errors[0, 1]))
        y0 = abs(float(errors[0, 2]))
        start_index = 1 if (d0 <= 0.02 and y0 <= 0.04) else 0
    else:
        start_index = nearest_index + 1

    indices = np.minimum(start_index + np.arange(horizon, dtype=np.int64), len(points) - 1)
    reference = points[indices].copy()
    previous_yaw = float(pose[2])
    for row in reference:
        row[2] = previous_yaw + wrap(float(row[2]) - previous_yaw)
        previous_yaw = float(row[2])
    return reference


def project_odom_to_local(
    reference_odom: np.ndarray,
    robot_pose: tuple[float, float, float],
) -> np.ndarray:
    """Express an odom-frame reference trajectory in the current body frame (x0 = [0, 0, 0])."""
    px, py, pyaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    local = np.empty_like(reference_odom, dtype=np.float64)
    for i, (x, y, yaw) in enumerate(reference_odom):
        lx, ly = rotate(float(x) - px, float(y) - py, -pyaw)
        local[i, 0] = lx
        local[i, 1] = ly
        local[i, 2] = float(yaw) - pyaw
    return local


class MecanumTracker:
    """Holonomic Mecanum trajectory tracker (horizon N=5, dt=0.10 s, pure NumPy SQP)."""

    def __init__(
        self,
        *,
        horizon: int = 5,
        dt_s: float = 0.10,
        vx_min: float = VX_MIN_M_S,
        vx_max: float = VX_MAX_M_S,
        vy_max: float = VY_MAX_M_S,
        v_norm_max: float = V_NORM_MAX_M_S,
        wz_max: float = WZ_MAX_DEFAULT_RAD_S,
        q_weights: tuple[float, float, float] = (20.0, 20.0, 6.0),
        r_weights: tuple[float, float, float] = (0.15, 0.25, 0.08),
        rd_weights: tuple[float, float, float] = (0.80, 0.80, 0.30),
        sqp_iters: int = 3,
        apos_turn_rad_s: float = APOS_TURN_RATE_RAD_S,
    ) -> None:
        if horizon <= 0 or dt_s <= 0.0:
            raise ValueError("horizon and dt_s must be positive")
        if not (WZ_MAX_MIN_RAD_S <= wz_max <= WZ_MAX_MAX_RAD_S):
            raise ValueError(f"wz_max must be in [{WZ_MAX_MIN_RAD_S}, {WZ_MAX_MAX_RAD_S}]")
        self.horizon = int(horizon)
        self.dt_s = float(dt_s)
        self.vx_min = float(vx_min)
        self.vx_max = float(vx_max)
        self.vy_max = float(vy_max)
        self.v_norm_max = float(v_norm_max)
        self.wz_max = float(wz_max)
        self.q_weights = np.asarray(q_weights, dtype=np.float64)
        self.r_weights = np.asarray(r_weights, dtype=np.float64)
        self.rd_weights = np.asarray(rd_weights, dtype=np.float64)
        self.sqp_iters = max(1, int(sqp_iters))
        self.apos_turn_rad_s = min(float(apos_turn_rad_s), self.wz_max)

        # Prebuild block-diagonal cost and first-difference matrices for speed (< 1 ms).
        n = self.horizon
        self._Q_blk = np.diag(np.tile(self.q_weights, n))
        self._R_blk = np.diag(np.tile(self.r_weights, n))
        self._D = np.zeros((3 * max(0, n - 1), 3 * n), dtype=np.float64)
        for k in range(n - 1):
            r0 = 3 * k
            self._D[r0 : r0 + 3, 3 * k : 3 * k + 3] = -np.eye(3)
            self._D[r0 : r0 + 3, 3 * (k + 1) : 3 * (k + 1) + 3] = np.eye(3)
        self._Rd_blk = np.diag(np.tile(self.rd_weights, max(0, n - 1)))
        self._reg_term = self._R_blk + (self._D.T @ self._Rd_blk @ self._D) + 1e-6 * np.eye(3 * n)

    def saturate(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        """Bound (vx, vy, wz) to Hub hardware limits while preserving proportions."""
        if vx < 0.0 and self.vx_min >= 0.0:
            vx = 0.0
        scale = 1.0
        if vx > self.vx_max:
            scale = max(scale, vx / self.vx_max)
        elif vx < self.vx_min and self.vx_min < 0.0:
            scale = max(scale, vx / self.vx_min)
        scale = max(
            scale,
            abs(vy) / self.vy_max,
            math.hypot(vx, vy) / self.v_norm_max,
            abs(wz) / self.wz_max,
        )
        return vx / scale, vy / scale, wz / scale

    def _rollout_and_jacobian(self, controls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward holonomic rollout from x0=[0,0,0] and exact Jacobian dX/dU."""
        n = self.horizon
        dt = self.dt_s
        states = np.zeros((n + 1, 3), dtype=np.float64)
        J = np.zeros((3 * n, 3 * n), dtype=np.float64)

        for k in range(n):
            vx, vy, wz = controls[k]
            th = states[k, 2]
            c, s = math.cos(th), math.sin(th)
            states[k + 1, 0] = states[k, 0] + dt * (vx * c - vy * s)
            states[k + 1, 1] = states[k, 1] + dt * (vx * s + vy * c)
            states[k + 1, 2] = th + dt * wz

            A_k = np.array(
                [
                    [1.0, 0.0, dt * (-vx * s - vy * c)],
                    [0.0, 1.0, dt * (vx * c - vy * s)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            B_k = dt * np.array(
                [
                    [c, -s, 0.0],
                    [s, c, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            row = slice(3 * k, 3 * (k + 1))
            if k > 0:
                prev_row = slice(3 * (k - 1), 3 * k)
                J[row, : 3 * k] = A_k @ J[prev_row, : 3 * k]
            J[row, 3 * k : 3 * (k + 1)] = B_k

        return states[1:], J

    def _initial_guess(self, ref_local: np.ndarray) -> np.ndarray:
        n = self.horizon
        dt = self.dt_s
        pts = np.vstack((np.zeros((1, 3), dtype=np.float64), ref_local))
        controls = np.zeros((n, 3), dtype=np.float64)
        for k in range(n):
            dx = float(pts[k + 1, 0] - pts[k, 0])
            dy = float(pts[k + 1, 1] - pts[k, 1])
            dth = float(pts[k + 1, 2] - pts[k, 2])
            th = float(pts[k, 2])
            vx_b, vy_b = rotate(dx / dt, dy / dt, -th)
            controls[k] = self.saturate(vx_b, vy_b, dth / dt)
        return controls

    def _cost(self, states: np.ndarray, ref_local: np.ndarray, u_vec: np.ndarray) -> float:
        err = (states - ref_local).reshape(-1)
        du = self._D @ u_vec
        return float(
            err @ (self._Q_blk @ err)
            + u_vec @ (self._R_blk @ u_vec)
            + du @ (self._Rd_blk @ du)
        )

    def _solve_local(self, ref_local: np.ndarray) -> tuple[float, float, float]:
        n = self.horizon
        controls = self._initial_guess(ref_local)
        ref_vec = ref_local.reshape(-1)

        for _ in range(self.sqp_iters):
            states, J = self._rollout_and_jacobian(controls)
            u_vec = controls.reshape(-1)
            base_cost = self._cost(states, ref_local, u_vec)
            err = states.reshape(-1) - ref_vec
            H = J.T @ self._Q_blk @ J + self._reg_term
            g = J.T @ (self._Q_blk @ err) + self._reg_term @ u_vec
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break

            # Projected backtracking line search
            improved = False
            for alpha in (1.0, 0.5, 0.25):
                cand_vec = u_vec + alpha * step
                cand = cand_vec.reshape((n, 3))
                for k in range(n):
                    cand[k] = self.saturate(float(cand[k, 0]), float(cand[k, 1]), float(cand[k, 2]))
                cand_states, _ = self._rollout_and_jacobian(cand)
                if self._cost(cand_states, ref_local, cand.reshape(-1)) <= base_cost + 1e-9:
                    controls = cand
                    improved = True
                    break
            if not improved or float(np.linalg.norm(step)) < 1e-4:
                break

        vx, vy, wz = self.saturate(float(controls[0, 0]), float(controls[0, 1]), float(controls[0, 2]))
        return vx, vy, wz

    def compute(
        self,
        trajectory_odom: Sequence[tuple[float, float, float]],
        robot_pose: tuple[float, float, float],
        *,
        apos_id: int | None = None,
    ) -> tuple[int, int, int]:
        """Compute bounded Hub command (vx_mm_s, vy_mm_s, wz_mrad_s) for the active chunk."""
        ref_odom = build_pose_aligned_reference(
            trajectory_odom,
            robot_pose,
            horizon=self.horizon,
        )
        ref_local = project_odom_to_local(ref_odom, robot_pose)

        # Check near-zero target for gentle apos_id=1297/1298 rotation (target behind robot)
        max_dist = float(np.max(np.hypot(ref_local[:, 0], ref_local[:, 1])))
        max_yaw = float(np.max(np.abs(ref_local[:, 2])))

        if max_dist <= NEAR_ZERO_DIST_M and max_yaw <= NEAR_ZERO_YAW_RAD:
            if apos_id == APOS_ROT_LEFT_ID:
                return (0, 0, round(1000.0 * self.apos_turn_rad_s))
            if apos_id == APOS_ROT_RIGHT_ID:
                return (0, 0, -round(1000.0 * self.apos_turn_rad_s))

        # Apply small position/yaw deadbands against the lookahead target
        if max_dist < POS_DEADBAND_M and max_yaw < YAW_DEADBAND_RAD:
            return ZERO

        vx, vy, wz = self._solve_local(ref_local)

        # Suppress sub-deadband residual noise on individual axes
        if max_dist < POS_DEADBAND_M:
            vx = 0.0
            vy = 0.0
        if max_yaw < YAW_DEADBAND_RAD:
            wz = 0.0

        # Phase 3.2: suppress lateral strafe during turns or near-zero forward speed
        # to avoid wheel drag and Hub ENCODER_STALL on curved trajectories.
        if abs(wz) > VY_SUPPRESS_WZ_RAD_S or abs(vx) < VY_SUPPRESS_MIN_VX_M_S:
            vy = 0.0

        vx, vy, wz = self.saturate(vx, vy, wz)
        return (round(1000.0 * vx), round(1000.0 * vy), round(1000.0 * wz))


def _waypoint_target_yaw_offset(waypoints: Sequence[tuple[float, float, float]]) -> float:
    """Extract body-frame angular offset toward the visible target from a LightNav chunk."""
    if not waypoints:
        return 0.0
    wp = waypoints[min(4, len(waypoints) - 1)]
    yaw_off = float(wp[2])
    dist = math.hypot(float(wp[0]), float(wp[1]))
    pos_bearing = math.atan2(float(wp[1]), float(wp[0])) if dist > 0.05 else 0.0
    return yaw_off if abs(yaw_off) >= abs(pos_bearing) else pos_bearing


class InPlaceSearchController:
    """Active search & exploration controller when target is not visible (visible=False).

    Phase 4.3 behavior:
    - Never activates on STOP (Layer P1 has strict priority).
    - If target has never been seen in the session (ever_seen_target=False):
      enters SEARCH_SPIN immediately on visible=False.
    - If target was already seen (ever_seen_target=True): requires >= 4 consecutive
      visible=False predictions so transient flickers do not abort target approach.
    - Pauses search & cycle timers via hold_stall_window() / resume_clock() while Hub
      unlocks TERRAIN_ARM / TERRAIN_EXIT / WAIT_NEW_VIEW so terrain unlock does not eat
      the search budget.
    - Alternates SEARCH_SPIN (>= 320 deg or 30 s cycle) <-> EXPLORE_MOVE (1.6 m odom,
      16 s max duration, 3.0 s continuous LOCAL_BLOCKED, or 4.0 s < 0.08 m no-progress
      dither guard) up to EXPLORE_MAX_CYCLES = 3 within SEARCH_TOTAL_TIMEOUT_S = 120.0 s.
    - Spin-stuck guard: if a single SEARCH_SPIN cycle runs >= search_timeout_s (25.0 s
      effective) while sweeping < stuck_min_sweep_deg (90.0 deg), raises SEARCH_TIMEOUT.
    """

    def __init__(
        self,
        *,
        spin_rate_mrad_s: int = SEARCH_SPIN_MRAD_S,
        rolling_vx_mm_s: int = SEARCH_ROLLING_VX_MM_S,
        rolling_wz_mrad_s: int = SEARCH_ROLLING_WZ_MRAD_S,
        spin_stall_window_s: float = SEARCH_SPIN_STALL_WINDOW_S,
        spin_stall_min_yaw_rad: float = SEARCH_SPIN_STALL_MIN_YAW_RAD,
        search_timeout_s: float = SEARCH_TIMEOUT_S,
        stuck_min_sweep_deg: float = SEARCH_STUCK_MIN_SWEEP_DEG,
        full_sweep_deg: float = SEARCH_FULL_SWEEP_DEG,
        spin_cycle_timeout_s: float = SEARCH_SPIN_CYCLE_TIMEOUT_S,
        explore_target_dist_m: float = EXPLORE_MOVE_TARGET_DIST_M,
        explore_max_duration_s: float = EXPLORE_MOVE_MAX_DURATION_S,
        explore_max_cycles: int = EXPLORE_MAX_CYCLES,
        total_timeout_s: float = SEARCH_TOTAL_TIMEOUT_S,
        explore_blocked_timeout_s: float = EXPLORE_BLOCKED_TIMEOUT_S,
        explore_no_progress_timeout_s: float = EXPLORE_NO_PROGRESS_TIMEOUT_S,
        explore_no_progress_min_dist_m: float = EXPLORE_NO_PROGRESS_MIN_DIST_M,
        align_tol_rad: float = EXPLORE_ALIGN_TOL_RAD,
        align_min_turn_rad: float = EXPLORE_ALIGN_MIN_TURN_RAD,
        align_timeout_s: float = EXPLORE_ALIGN_TIMEOUT_S,
        lost_confirm_preds: int = SEARCH_LOST_CONFIRM_PREDS,
    ) -> None:
        self.spin_rate_mrad_s = abs(int(spin_rate_mrad_s))
        self.rolling_vx_mm_s = max(0, int(rolling_vx_mm_s))
        self.rolling_wz_mrad_s = abs(int(rolling_wz_mrad_s))
        self.spin_stall_window_s = max(0.2, float(spin_stall_window_s))
        self.spin_stall_min_yaw_rad = max(0.01, float(spin_stall_min_yaw_rad))
        self.search_timeout_s = max(0.2, float(search_timeout_s))
        self.stuck_min_sweep_rad = math.radians(max(0.0, float(stuck_min_sweep_deg)))
        self.full_sweep_rad = math.radians(float(full_sweep_deg))
        self.spin_cycle_timeout_s = max(0.2, float(spin_cycle_timeout_s))
        self.explore_target_dist_m = max(0.01, float(explore_target_dist_m))
        self.explore_max_duration_s = max(0.2, float(explore_max_duration_s))
        self.explore_max_cycles = max(0, int(explore_max_cycles))
        self.total_timeout_s = max(0.2, float(total_timeout_s))
        self.explore_blocked_timeout_s = max(0.1, float(explore_blocked_timeout_s))
        self.explore_no_progress_timeout_s = max(0.1, float(explore_no_progress_timeout_s))
        self.explore_no_progress_min_dist_m = max(0.0, float(explore_no_progress_min_dist_m))
        self.align_tol_rad = max(0.01, float(align_tol_rad))
        self.align_min_turn_rad = max(0.0, float(align_min_turn_rad))
        self.align_timeout_s = max(0.2, float(align_timeout_s))
        self.lost_confirm_preds = max(1, int(lost_confirm_preds))
        self.reset()

    def _clear_sectors(self) -> None:
        self._sector_score_sum: list[float] = [0.0] * EXPLORE_NUM_SECTORS
        self._sector_count: list[int] = [0] * EXPLORE_NUM_SECTORS
        self._sector_best_score: list[float] = [-1.0] * EXPLORE_NUM_SECTORS
        self._sector_best_yaw: list[float | None] = [None] * EXPLORE_NUM_SECTORS
        self._sector_best_depth: list[float] = [0.0] * EXPLORE_NUM_SECTORS

    def reset(self) -> None:
        self.ever_seen_target: bool = False
        self.consec_invisible_preds: int = 0
        self.active: bool = False
        self.align_active: bool = False
        self.explore_active: bool = False
        self.phase: str = "IDLE"
        self.sweep_completed: bool = False
        self.timed_out: bool = False
        self.spin_sign: int = 1
        self.swept_rad: float = 0.0
        self.last_yaw: float | None = None
        self.last_xy: tuple[float, float] | None = None
        self.last_pred_job_id: str | None = None
        self.active_since: float | None = None
        self.align_since: float | None = None
        self.align_target_yaw_rad: float | None = None
        self.best_corridor_yaw_rad: float | None = None
        self.best_corridor_score: float = 0.0
        self.last_explore_yaw_rad: float | None = None
        self._clear_sectors()
        self.search_started_at: float | None = None
        self.explore_since: float | None = None
        self.explore_dist_m: float = 0.0
        self.explore_blocked_since: float | None = None
        self._explore_dist_history: deque[tuple[float, float]] = deque()
        self.explore_cycles_done: int = 0
        self.paused_at: float | None = None
        self.paused_total_s: float = 0.0
        self.stall_window_start_at: float | None = None
        self.stall_window_start_yaw: float | None = None
        self.spin_stalled: bool = False
        self.rolling_turn_active: bool = False
        self.stall_recoveries: int = 0
        self.last_target_yaw_odom: float | None = None
        self.last_avoid_side: int = 0
        self._transitions: list[dict] = []

    def record_heading_openness(
        self,
        yaw_rad: float,
        openness_score: float,
        clear_depth_m: float = 0.0,
    ) -> None:
        """Record forward corridor openness sample for the current heading during SEARCH_SPIN."""
        if not self.active or self.paused_at is not None:
            return
        w_yaw = wrap(float(yaw_rad))
        score = max(0.0, float(openness_score))
        depth = max(0.0, float(clear_depth_m))
        angle = (w_yaw + math.pi) % (2.0 * math.pi)
        sector_width = (2.0 * math.pi) / float(EXPLORE_NUM_SECTORS)
        idx = min(EXPLORE_NUM_SECTORS - 1, int(math.floor(angle / sector_width)))
        self._sector_score_sum[idx] += score
        self._sector_count[idx] += 1
        if (
            self._sector_best_yaw[idx] is None
            or score > self._sector_best_score[idx]
            or (score == self._sector_best_score[idx] and depth > self._sector_best_depth[idx])
        ):
            self._sector_best_score[idx] = score
            self._sector_best_yaw[idx] = w_yaw
            self._sector_best_depth[idx] = depth

    def snapshot(self, *, now: float | None = None) -> dict:
        """Return a serializable diagnostic snapshot of search & exploration state."""
        t = time.monotonic() if now is None else float(now)
        t_eff = self._effective_now(t)
        return {
            "phase": self.phase,
            "active": self.active,
            "align_active": self.align_active,
            "explore_active": self.explore_active,
            "ever_seen_target": self.ever_seen_target,
            "consec_invisible_preds": self.consec_invisible_preds,
            "sweep_completed": self.sweep_completed,
            "timed_out": self.timed_out,
            "spin_sign": self.spin_sign,
            "swept_deg": round(math.degrees(self.swept_rad), 2),
            "explore_dist_m": round(self.explore_dist_m, 4),
            "explore_cycles_done": self.explore_cycles_done,
            "paused": self.paused_at is not None,
            "paused_total_s": round(self.paused_total_s, 3),
            "search_elapsed_s": round(self._search_elapsed_s(t_eff), 3),
            "spin_stalled": self.spin_stalled,
            "rolling_turn_active": self.rolling_turn_active,
            "stall_recoveries": self.stall_recoveries,
            "align_target_yaw_rad": (
                round(self.align_target_yaw_rad, 4)
                if self.align_target_yaw_rad is not None
                else None
            ),
            "best_corridor_yaw_rad": (
                round(self.best_corridor_yaw_rad, 4)
                if self.best_corridor_yaw_rad is not None
                else None
            ),
            "best_corridor_score": round(self.best_corridor_score, 4),
        }

    def _effective_now(self, t: float) -> float:
        if self.paused_at is not None:
            return min(t, self.paused_at)
        return t

    def _search_elapsed_s(self, t_eff: float) -> float:
        if self.search_started_at is None:
            return 0.0
        return max(0.0, t_eff - self.search_started_at)

    def _push_transition(self, from_phase: str, to_phase: str, reason: str, t_eff: float) -> None:
        payload = {
            "from": from_phase,
            "to": to_phase,
            "reason": reason,
            "cycle": self.explore_cycles_done,
            "swept_deg": round(math.degrees(self.swept_rad), 2),
            "explore_dist_m": round(self.explore_dist_m, 4),
            "search_elapsed_s": round(self._search_elapsed_s(t_eff), 3),
            "paused_total_s": round(self.paused_total_s, 3),
        }
        if self.best_corridor_yaw_rad is not None:
            payload["best_corridor_yaw_rad"] = round(float(self.best_corridor_yaw_rad), 4)
            payload["best_corridor_score"] = round(float(self.best_corridor_score), 4)
        self._transitions.append(payload)

    def pop_transitions(self) -> list[dict]:
        """Drain queued phase transitions for JSONL `explore_phase_change` logging."""
        if not self._transitions:
            return []
        items = list(self._transitions)
        self._transitions.clear()
        return items

    def on_stop(self) -> None:
        """Immediately cancel any active spin or explore phase when P1 STOP triggers."""
        prev_phase = self.phase
        t_eff = self._effective_now(time.monotonic())
        self.active = False
        self.align_active = False
        self.explore_active = False
        self.phase = "IDLE"
        self.sweep_completed = False
        self.rolling_turn_active = False
        self.spin_stalled = False
        self.active_since = None
        self.align_since = None
        self.align_target_yaw_rad = None
        self.best_corridor_yaw_rad = None
        self.best_corridor_score = 0.0
        self._clear_sectors()
        self.explore_since = None
        self.explore_dist_m = 0.0
        self.explore_blocked_since = None
        self._explore_dist_history.clear()
        self.paused_at = None
        self.last_avoid_side = 0
        if prev_phase != "IDLE":
            self._push_transition(prev_phase, "IDLE", "stop", t_eff)

    def record_avoid_side(self, avoid_side: int) -> None:
        """Record most recent P2 avoidance side (+1 = avoided left, -1 = avoided right)."""
        if avoid_side > 0:
            self.last_avoid_side = 1
        elif avoid_side < 0:
            self.last_avoid_side = -1

    def hold_stall_window(
        self,
        current_yaw: float,
        *,
        now: float | None = None,
        pose_xy: tuple[float, float] | None = None,
    ) -> None:
        """Pause search timers & spin-stall detection during Hub unlock (TERRAIN_ARM/EXIT, WAIT_NEW_VIEW)."""
        t = time.monotonic() if now is None else float(now)
        yaw = float(current_yaw)
        self.last_yaw = yaw
        if pose_xy is not None:
            self.last_xy = (float(pose_xy[0]), float(pose_xy[1]))
        if self.active or self.align_active or self.explore_active or self.search_started_at is not None:
            if self.paused_at is None:
                self.paused_at = t
        if self.active or self.align_active:
            self.stall_window_start_at = t
            self.stall_window_start_yaw = yaw

    def resume_clock(self, now: float | None = None) -> float:
        """Resume paused search timers, shifting active clocks forward by the pause duration."""
        if self.paused_at is None:
            return 0.0
        t = time.monotonic() if now is None else float(now)
        delta = max(0.0, t - self.paused_at)
        self.paused_at = None
        if delta > 0.0:
            self.paused_total_s += delta
            if self.active_since is not None:
                self.active_since += delta
            if self.align_since is not None:
                self.align_since += delta
            if self.search_started_at is not None:
                self.search_started_at += delta
            if self.explore_since is not None:
                self.explore_since += delta
            if self.explore_blocked_since is not None:
                self.explore_blocked_since += delta
            if self.stall_window_start_at is not None:
                self.stall_window_start_at = t
                if self.last_yaw is not None:
                    self.stall_window_start_yaw = self.last_yaw
        return delta

    def _pick_spin_sign(self, apos_id: int | None, waypoints: Sequence[tuple[float, float, float]]) -> int:
        if apos_id == APOS_ROT_LEFT_ID:
            return 1
        if apos_id == APOS_ROT_RIGHT_ID:
            return -1
        if waypoints:
            wp_yaw = float(waypoints[0][2])
            if abs(wp_yaw) > NEAR_ZERO_YAW_RAD:
                return 1 if wp_yaw > 0.0 else -1
        return self.spin_sign

    def _select_initial_spin_sign(
        self,
        *,
        current_yaw: float | None,
        apos_id: int | None,
        waypoints: Sequence[tuple[float, float, float]],
    ) -> int:
        """Pick initial SEARCH_SPIN direction: turn back toward last seen target yaw if ever seen."""
        if self.ever_seen_target:
            if self.last_target_yaw_odom is not None and current_yaw is not None:
                delta_yaw = wrap(self.last_target_yaw_odom - float(current_yaw))
                if abs(delta_yaw) >= SEARCH_TARGET_YAW_DEADBAND_RAD:
                    return 1 if delta_yaw > 0.0 else -1
                if self.last_avoid_side != 0:
                    return -1 if self.last_avoid_side > 0 else 1
            elif self.last_avoid_side != 0:
                return -1 if self.last_avoid_side > 0 else 1
        return self._pick_spin_sign(apos_id, waypoints)

    def _enter_explore_align(self, t_eff: float, reason: str, target_yaw: float) -> None:
        self.active = False
        self.align_active = True
        self.explore_active = False
        self.phase = "EXPLORE_ALIGN"
        self.sweep_completed = True
        self.rolling_turn_active = False
        self.spin_stalled = False
        self.align_target_yaw_rad = float(target_yaw)
        self.align_since = t_eff
        self.stall_window_start_at = t_eff
        self.stall_window_start_yaw = self.last_yaw
        self._clear_sectors()
        self._push_transition("SEARCH_SPIN", "EXPLORE_ALIGN", reason, t_eff)

    def _enter_explore_move(self, t_eff: float, reason: str) -> None:
        prev_phase = self.phase if self.phase in ("SEARCH_SPIN", "EXPLORE_ALIGN") else "SEARCH_SPIN"
        self.active = False
        self.align_active = False
        self.align_since = None
        self.align_target_yaw_rad = None
        self.explore_active = True
        self.phase = "EXPLORE_MOVE"
        self.sweep_completed = True
        self.rolling_turn_active = False
        self.spin_stalled = False
        self.explore_since = t_eff
        self.explore_dist_m = 0.0
        self.explore_blocked_since = None
        self._explore_dist_history.clear()
        self._explore_dist_history.append((0.0, 0.0))
        if self.last_yaw is not None:
            self.last_explore_yaw_rad = float(self.last_yaw)
        self._clear_sectors()
        self._push_transition(prev_phase, "EXPLORE_MOVE", reason, t_eff)

    def _finish_spin_cycle(self, t_eff: float, cur_yaw: float, reason: str) -> None:
        best_yaw: float | None = None
        best_score: float = -1.0
        best_turn: float = float("inf")
        backtrack_yaw = (
            wrap(self.last_explore_yaw_rad + math.pi)
            if self.last_explore_yaw_rad is not None
            else None
        )
        for idx in range(EXPLORE_NUM_SECTORS):
            cnt = self._sector_count[idx]
            rep_yaw = self._sector_best_yaw[idx]
            if cnt <= 0 or rep_yaw is None:
                continue
            score = self._sector_score_sum[idx] / float(cnt)
            if backtrack_yaw is not None:
                if abs(wrap(rep_yaw - backtrack_yaw)) <= EXPLORE_ANTI_BACKTRACK_HALF_ANGLE_RAD + 1e-9:
                    score *= EXPLORE_ANTI_BACKTRACK_FACTOR
            turn_err = abs(wrap(rep_yaw - cur_yaw))
            if score > best_score + 1e-12 or (
                abs(score - best_score) <= 1e-12 and turn_err < best_turn
            ):
                best_score = score
                best_yaw = rep_yaw
                best_turn = turn_err

        if best_yaw is None:
            self._enter_explore_move(t_eff, reason)
            return

        self.best_corridor_yaw_rad = float(best_yaw)
        self.best_corridor_score = max(0.0, float(best_score))
        if (
            self.best_corridor_score > 0.0
            and abs(wrap(best_yaw - cur_yaw)) > self.align_min_turn_rad
        ):
            self._enter_explore_align(t_eff, reason, float(best_yaw))
        else:
            self._enter_explore_move(t_eff, reason)

    def _enter_next_spin_cycle(self, t_eff: float, yaw: float | None, reason: str) -> None:
        self.explore_cycles_done += 1
        self.explore_active = False
        self.align_active = False
        self.align_since = None
        self.align_target_yaw_rad = None
        self.best_corridor_yaw_rad = None
        self.best_corridor_score = 0.0
        self._clear_sectors()
        self.active = True
        self.phase = "SEARCH_SPIN"
        self.sweep_completed = False
        self.swept_rad = 0.0
        self.active_since = t_eff
        self.explore_since = None
        self.explore_blocked_since = None
        self._explore_dist_history.clear()
        self.spin_stalled = False
        self.rolling_turn_active = False
        self.stall_recoveries = 0
        self.stall_window_start_at = t_eff
        if yaw is not None:
            self.last_yaw = yaw
        self.stall_window_start_yaw = self.last_yaw
        self._push_transition("EXPLORE_MOVE", "SEARCH_SPIN", reason, t_eff)

    def _trigger_timeout(self, from_phase: str, reason: str, t_eff: float) -> None:
        self.active = False
        self.align_active = False
        self.align_since = None
        self.align_target_yaw_rad = None
        self._clear_sectors()
        self.explore_active = False
        self.phase = "IDLE"
        self.timed_out = True
        self.rolling_turn_active = False
        self.spin_stalled = False
        self.explore_blocked_since = None
        self._explore_dist_history.clear()
        self._push_transition(from_phase, "SEARCH_TIMEOUT", reason, t_eff)

    def on_prediction(
        self,
        pred,
        current_yaw: float | None = None,
        *,
        now: float | None = None,
        capture_yaw: float | None = None,
        avoid_side: int | None = None,
        clear_avoid_on_visible: bool = False,
    ) -> bool:
        """Update search state on a newly received LightNavPrediction. Returns active spin flag."""
        if avoid_side is not None and avoid_side != 0:
            self.record_avoid_side(avoid_side)

        if getattr(pred, "job_id", None) == self.last_pred_job_id:
            return self.active
        self.last_pred_job_id = getattr(pred, "job_id", None)

        if getattr(pred, "stop", False):
            self.on_stop()
            return False

        t = time.monotonic() if now is None else float(now)
        t_eff = self._effective_now(t)
        visible = getattr(pred, "visible", None)
        if visible is True:
            prev_phase = self.phase
            self.ever_seen_target = True
            base_yaw = capture_yaw if capture_yaw is not None else current_yaw
            if base_yaw is not None:
                wp_off = _waypoint_target_yaw_offset(getattr(pred, "waypoints", ()))
                self.last_target_yaw_odom = wrap(float(base_yaw) + wp_off)
            if clear_avoid_on_visible:
                self.last_avoid_side = 0
            if prev_phase != "IDLE":
                self._push_transition(prev_phase, "IDLE", "visible", t_eff)
            self.consec_invisible_preds = 0
            self.active = False
            self.align_active = False
            self.explore_active = False
            self.phase = "IDLE"
            self.sweep_completed = False
            self.timed_out = False
            self.swept_rad = 0.0
            self.active_since = None
            self.align_since = None
            self.align_target_yaw_rad = None
            self.best_corridor_yaw_rad = None
            self.best_corridor_score = 0.0
            self.last_explore_yaw_rad = None
            self._clear_sectors()
            self.search_started_at = None
            self.explore_since = None
            self.explore_dist_m = 0.0
            self.explore_blocked_since = None
            self._explore_dist_history.clear()
            self.explore_cycles_done = 0
            self.paused_at = None
            self.paused_total_s = 0.0
            self.stall_window_start_at = None
            self.stall_window_start_yaw = None
            self.spin_stalled = False
            self.rolling_turn_active = False
            self.stall_recoveries = 0
            if current_yaw is not None:
                self.last_yaw = float(current_yaw)
            return False

        if visible is False:
            self.consec_invisible_preds += 1
            threshold = 1 if not self.ever_seen_target else self.lost_confirm_preds
            if (
                self.consec_invisible_preds >= threshold
                and not self.active
                and not self.align_active
                and not self.explore_active
                and not self.timed_out
            ):
                self.spin_sign = self._select_initial_spin_sign(
                    current_yaw=current_yaw,
                    apos_id=getattr(pred, "apos_id", None),
                    waypoints=getattr(pred, "waypoints", ()),
                )
                start_t = t if self.paused_at is None else self.paused_at
                if self.paused_at is not None:
                    self.paused_at = t
                    start_t = t
                self.active = True
                self.align_active = False
                self.align_since = None
                self.align_target_yaw_rad = None
                self._clear_sectors()
                self.explore_active = False
                self.phase = "SEARCH_SPIN"
                self.sweep_completed = False
                self.swept_rad = 0.0
                self.active_since = start_t
                if self.search_started_at is None:
                    self.search_started_at = start_t
                self.stall_window_start_at = start_t
                self.spin_stalled = False
                self.rolling_turn_active = False
                self.stall_recoveries = 0
                if current_yaw is not None:
                    self.last_yaw = float(current_yaw)
                self.stall_window_start_yaw = self.last_yaw
            return self.active

        # visible is None -> do not override tracker
        return self.active

    def report_explore_blocked(self, blocked: bool, *, now: float | None = None) -> bool:
        """Update continuous LOCAL_BLOCKED timer during EXPLORE_MOVE; transitions back to spin at 3.0 s."""
        if not self.explore_active or self.paused_at is not None:
            return False
        t = time.monotonic() if now is None else float(now)
        t_eff = self._effective_now(t)
        if not blocked:
            self.explore_blocked_since = None
            return False
        if self.explore_blocked_since is None:
            self.explore_blocked_since = t_eff
            return False
        if (t_eff - self.explore_blocked_since) >= self.explore_blocked_timeout_s:
            if self._search_elapsed_s(t_eff) >= self.total_timeout_s:
                self._trigger_timeout("EXPLORE_MOVE", "total_timeout", t_eff)
            else:
                self._enter_next_spin_cycle(t_eff, self.last_yaw, "explore_blocked")
            return True
        return False

    def update_odometry(
        self,
        current_yaw: float,
        *,
        now: float | None = None,
        pose_xy: tuple[float, float] | None = None,
    ) -> None:
        """Accumulate swept yaw / explore distance, detect spin-stall, and drive phase transitions."""
        yaw = float(current_yaw)
        t = time.monotonic() if now is None else float(now)

        # While paused by Hub unlock (TERRAIN_ARM / TERRAIN_EXIT / WAIT_NEW_VIEW), freeze clocks
        # and do NOT count unlock motion toward swept_rad or explore_dist_m.
        if self.paused_at is not None:
            self.last_yaw = yaw
            if pose_xy is not None:
                self.last_xy = (float(pose_xy[0]), float(pose_xy[1]))
            return

        t_eff = t
        step_dist = 0.0
        if pose_xy is not None:
            cur_xy = (float(pose_xy[0]), float(pose_xy[1]))
            if self.last_xy is not None:
                step_dist = math.hypot(cur_xy[0] - self.last_xy[0], cur_xy[1] - self.last_xy[1])
            self.last_xy = cur_xy

        if self.active:
            if self.active_since is None:
                self.active_since = t_eff
            if self.search_started_at is None:
                self.search_started_at = self.active_since

            if self.last_yaw is not None:
                self.swept_rad += abs(wrap(yaw - self.last_yaw))
            self.last_yaw = yaw

            total_elapsed = self._search_elapsed_s(t_eff)
            if total_elapsed >= self.total_timeout_s:
                self._trigger_timeout("SEARCH_SPIN", "total_timeout", t_eff)
                return

            cycle_elapsed = t_eff - self.active_since
            # Spin-stuck guard (backward compatible with 25.0 s hard stuck timeout):
            if cycle_elapsed >= self.search_timeout_s and self.swept_rad < self.stuck_min_sweep_rad:
                self._trigger_timeout("SEARCH_SPIN", "spin_stuck", t_eff)
                return

            if self.swept_rad >= self.full_sweep_rad or cycle_elapsed >= self.spin_cycle_timeout_s:
                reason = "sweep_done" if self.swept_rad >= self.full_sweep_rad else "spin_cycle_timeout"
                if (
                    self.explore_cycles_done < self.explore_max_cycles
                    and total_elapsed < self.total_timeout_s
                ):
                    self._finish_spin_cycle(t_eff, yaw, reason)
                else:
                    self._trigger_timeout("SEARCH_SPIN", "max_cycles", t_eff)
                return

            if self.stall_window_start_at is None or self.stall_window_start_yaw is None:
                self.stall_window_start_at = t_eff
                self.stall_window_start_yaw = yaw
            else:
                yaw_delta = abs(wrap(yaw - self.stall_window_start_yaw))
                if yaw_delta >= self.spin_stall_min_yaw_rad:
                    self.stall_window_start_at = t_eff
                    self.stall_window_start_yaw = yaw
                    self.spin_stalled = False
                    self.rolling_turn_active = False
                elif (t_eff - self.stall_window_start_at) >= self.spin_stall_window_s:
                    self.spin_stalled = True
                    self.stall_recoveries += 1
                    self.stall_window_start_at = t_eff
                    self.stall_window_start_yaw = yaw
                    if not self.rolling_turn_active:
                        self.rolling_turn_active = True
                    else:
                        self.spin_sign = -self.spin_sign
        elif self.align_active:
            self.last_yaw = yaw
            if self.align_since is None:
                self.align_since = t_eff
            if self.search_started_at is None:
                self.search_started_at = self.align_since

            total_elapsed = self._search_elapsed_s(t_eff)
            if total_elapsed >= self.total_timeout_s:
                self._trigger_timeout("EXPLORE_ALIGN", "total_timeout", t_eff)
                return

            if (
                self.align_target_yaw_rad is None
                or abs(wrap(self.align_target_yaw_rad - yaw)) <= self.align_tol_rad
            ):
                self._enter_explore_move(t_eff, "aligned_open_corridor")
                return

            if (t_eff - self.align_since) >= self.align_timeout_s:
                self._enter_explore_move(t_eff, "align_timeout")
                return

            if self.stall_window_start_at is None or self.stall_window_start_yaw is None:
                self.stall_window_start_at = t_eff
                self.stall_window_start_yaw = yaw
            else:
                yaw_delta = abs(wrap(yaw - self.stall_window_start_yaw))
                if yaw_delta >= self.spin_stall_min_yaw_rad:
                    self.stall_window_start_at = t_eff
                    self.stall_window_start_yaw = yaw
                    self.spin_stalled = False
                    self.rolling_turn_active = False
                elif (t_eff - self.stall_window_start_at) >= self.spin_stall_window_s:
                    self.spin_stalled = True
                    self.stall_recoveries += 1
                    self.stall_window_start_at = t_eff
                    self.stall_window_start_yaw = yaw
                    self.rolling_turn_active = not self.rolling_turn_active
        elif self.explore_active:
            self.last_yaw = yaw
            if self.explore_since is None:
                self.explore_since = t_eff
            if self.search_started_at is None:
                self.search_started_at = self.explore_since
            if not self._explore_dist_history:
                self._explore_dist_history.append((0.0, self.explore_dist_m))

            self.explore_dist_m += step_dist
            total_elapsed = self._search_elapsed_s(t_eff)
            if total_elapsed >= self.total_timeout_s:
                self._trigger_timeout("EXPLORE_MOVE", "total_timeout", t_eff)
                return

            explore_elapsed = max(0.0, t_eff - self.explore_since)
            self._explore_dist_history.append((explore_elapsed, self.explore_dist_m))
            cutoff = explore_elapsed - self.explore_no_progress_timeout_s
            while (
                len(self._explore_dist_history) >= 2
                and self._explore_dist_history[1][0] <= cutoff + 1e-9
            ):
                self._explore_dist_history.popleft()

            if self.explore_dist_m >= self.explore_target_dist_m:
                self._enter_next_spin_cycle(t_eff, yaw, "dist_reached")
                return
            if explore_elapsed >= self.explore_max_duration_s:
                self._enter_next_spin_cycle(t_eff, yaw, "explore_duration")
                return
            if explore_elapsed >= self.explore_no_progress_timeout_s:
                dist_gain = self.explore_dist_m - self._explore_dist_history[0][1]
                if dist_gain < self.explore_no_progress_min_dist_m:
                    self._enter_next_spin_cycle(t_eff, yaw, "explore_no_progress")
                    return
        else:
            self.last_yaw = yaw

    def spin_command(self, *, front_clear: bool = False) -> tuple[int, int, int] | None:
        """Return rotation command while in SEARCH_SPIN or EXPLORE_ALIGN, else None.

        - Normal spin / shortest-turn align: (0, 0, +-300)
        - Spin-stall with P2 front clear: gentle rolling-turn (45, 0, +-280)
        - Spin-stall with front blocked: reversed in-place spin (0, 0, -+300)
        """
        if self.align_active:
            if self.align_target_yaw_rad is not None and self.last_yaw is not None:
                sign = 1 if wrap(self.align_target_yaw_rad - self.last_yaw) > 0.0 else -1
            else:
                sign = self.spin_sign
            if self.rolling_turn_active:
                if front_clear:
                    return (self.rolling_vx_mm_s, 0, sign * self.rolling_wz_mrad_s)
                return (0, 0, -sign * self.spin_rate_mrad_s)
            return (0, 0, sign * self.spin_rate_mrad_s)
        if not self.active:
            return None
        if self.rolling_turn_active:
            if front_clear:
                return (self.rolling_vx_mm_s, 0, self.spin_sign * self.rolling_wz_mrad_s)
            return (0, 0, -self.spin_sign * self.spin_rate_mrad_s)
        return (0, 0, self.spin_sign * self.spin_rate_mrad_s)
