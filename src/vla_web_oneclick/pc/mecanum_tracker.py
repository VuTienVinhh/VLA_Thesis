"""Layer P3: Holonomic Mecanum Trajectory Tracker (NumPy SQP/Gauss-Newton) + CommandRamp."""
from __future__ import annotations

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
SEARCH_FULL_SWEEP_DEG = 330.0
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
    """Clean in-place spin search when target is not visible (visible=False).

    Phase 3.2 behavior:
    - Never activates on STOP (Layer P1 has strict priority).
    - If target has never been seen in the session (ever_seen_target=False):
      enters SEARCH_SPIN immediately on visible=False.
    - If target was already seen (ever_seen_target=True): requires >= 4 consecutive
      visible=False predictions so transient flickers do not abort target approach.
    - Rotates smoothly in place at (0, 0, +-300 mrad/s), picking direction from
      apos_id=1297/1298 or waypoint yaw sign and holding a steady scan direction.
    - Spin-stall escape: if active >= 2.0 s with < 0.08 rad yaw progress from odometry,
      switches to a gentle rolling-turn (45 mm/s, 0, +-280 mrad/s) when P2 confirms
      front clearance, or reverses spin direction when blocked/stalled again.
    - Hard search timeout: stops safely with timed_out=True (SEARCH_TIMEOUT) after
      25.0 s of continuous searching without finding the target.
    - Releases to cautious forward exploration after sweeping >= 330 deg
      (which still passes through P2 safety checking).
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
        full_sweep_deg: float = SEARCH_FULL_SWEEP_DEG,
        lost_confirm_preds: int = SEARCH_LOST_CONFIRM_PREDS,
    ) -> None:
        self.spin_rate_mrad_s = abs(int(spin_rate_mrad_s))
        self.rolling_vx_mm_s = max(0, int(rolling_vx_mm_s))
        self.rolling_wz_mrad_s = abs(int(rolling_wz_mrad_s))
        self.spin_stall_window_s = max(0.2, float(spin_stall_window_s))
        self.spin_stall_min_yaw_rad = max(0.01, float(spin_stall_min_yaw_rad))
        self.search_timeout_s = max(1.0, float(search_timeout_s))
        self.full_sweep_rad = math.radians(float(full_sweep_deg))
        self.lost_confirm_preds = max(1, int(lost_confirm_preds))
        self.reset()

    def reset(self) -> None:
        self.ever_seen_target: bool = False
        self.consec_invisible_preds: int = 0
        self.active: bool = False
        self.sweep_completed: bool = False
        self.timed_out: bool = False
        self.spin_sign: int = 1
        self.swept_rad: float = 0.0
        self.last_yaw: float | None = None
        self.last_pred_job_id: str | None = None
        self.active_since: float | None = None
        self.stall_window_start_at: float | None = None
        self.stall_window_start_yaw: float | None = None
        self.spin_stalled: bool = False
        self.rolling_turn_active: bool = False
        self.stall_recoveries: int = 0
        self.last_target_yaw_odom: float | None = None
        self.last_avoid_side: int = 0

    def on_stop(self) -> None:
        """Immediately cancel any search spin when P1 STOP triggers."""
        self.active = False
        self.rolling_turn_active = False
        self.spin_stalled = False
        self.active_since = None
        self.last_avoid_side = 0

    def record_avoid_side(self, avoid_side: int) -> None:
        """Record most recent P2 avoidance side (+1 = avoided left, -1 = avoided right)."""
        if avoid_side > 0:
            self.last_avoid_side = 1
        elif avoid_side < 0:
            self.last_avoid_side = -1

    def hold_stall_window(self, current_yaw: float, *, now: float | None = None) -> None:
        """Pause spin-stall detection while higher-priority modes enforce wz = 0 (e.g. TERRAIN_EXIT)."""
        t = time.monotonic() if now is None else float(now)
        yaw = float(current_yaw)
        self.last_yaw = yaw
        if self.active:
            self.stall_window_start_at = t
            self.stall_window_start_yaw = yaw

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
        """Update search state on a newly received LightNavPrediction. Returns active flag."""
        if avoid_side is not None and avoid_side != 0:
            self.record_avoid_side(avoid_side)

        if getattr(pred, "job_id", None) == self.last_pred_job_id:
            return self.active
        self.last_pred_job_id = getattr(pred, "job_id", None)

        if getattr(pred, "stop", False):
            self.on_stop()
            return False

        t = time.monotonic() if now is None else float(now)
        visible = getattr(pred, "visible", None)
        if visible is True:
            self.ever_seen_target = True
            base_yaw = capture_yaw if capture_yaw is not None else current_yaw
            if base_yaw is not None:
                wp_off = _waypoint_target_yaw_offset(getattr(pred, "waypoints", ()))
                self.last_target_yaw_odom = wrap(float(base_yaw) + wp_off)
            if clear_avoid_on_visible:
                self.last_avoid_side = 0
            self.consec_invisible_preds = 0
            self.active = False
            self.sweep_completed = False
            self.timed_out = False
            self.swept_rad = 0.0
            self.active_since = None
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
                and not self.sweep_completed
                and not self.timed_out
            ):
                if not self.active:
                    self.spin_sign = self._select_initial_spin_sign(
                        current_yaw=current_yaw,
                        apos_id=getattr(pred, "apos_id", None),
                        waypoints=getattr(pred, "waypoints", ()),
                    )
                    self.active = True
                    self.swept_rad = 0.0
                    self.active_since = t
                    self.stall_window_start_at = t
                    self.spin_stalled = False
                    self.rolling_turn_active = False
                    self.stall_recoveries = 0
                    if current_yaw is not None:
                        self.last_yaw = float(current_yaw)
                    self.stall_window_start_yaw = self.last_yaw
            return self.active

        # visible is None -> do not override tracker
        return self.active

    def update_odometry(self, current_yaw: float, *, now: float | None = None) -> None:
        """Accumulate real swept yaw angle, detect spin-stall, and enforce SEARCH_TIMEOUT."""
        yaw = float(current_yaw)
        t = time.monotonic() if now is None else float(now)
        if self.active:
            if self.active_since is None:
                self.active_since = t
            if (t - self.active_since) >= self.search_timeout_s:
                self.active = False
                self.timed_out = True
                self.rolling_turn_active = False
                self.last_yaw = yaw
                return

            if self.last_yaw is not None:
                self.swept_rad += abs(wrap(yaw - self.last_yaw))
            self.last_yaw = yaw

            if self.swept_rad >= self.full_sweep_rad:
                self.active = False
                self.sweep_completed = True
                self.rolling_turn_active = False
                self.spin_stalled = False
                return

            if self.stall_window_start_at is None or self.stall_window_start_yaw is None:
                self.stall_window_start_at = t
                self.stall_window_start_yaw = yaw
            else:
                yaw_delta = abs(wrap(yaw - self.stall_window_start_yaw))
                if yaw_delta >= self.spin_stall_min_yaw_rad:
                    self.stall_window_start_at = t
                    self.stall_window_start_yaw = yaw
                    self.spin_stalled = False
                    self.rolling_turn_active = False
                elif (t - self.stall_window_start_at) >= self.spin_stall_window_s:
                    self.spin_stalled = True
                    self.stall_recoveries += 1
                    self.stall_window_start_at = t
                    self.stall_window_start_yaw = yaw
                    if not self.rolling_turn_active:
                        self.rolling_turn_active = True
                    else:
                        self.spin_sign = -self.spin_sign
        else:
            self.last_yaw = yaw

    def spin_command(self, *, front_clear: bool = False) -> tuple[int, int, int] | None:
        """Return search command while active, else None.

        - Normal spin: (0, 0, +-300)
        - Spin-stall with P2 front clear: gentle rolling-turn (45, 0, +-280)
        - Spin-stall with front blocked: reversed in-place spin (0, 0, -+300)
        """
        if not self.active:
            return None
        if self.rolling_turn_active:
            if front_clear:
                return (self.rolling_vx_mm_s, 0, self.spin_sign * self.rolling_wz_mrad_s)
            return (0, 0, -self.spin_sign * self.spin_rate_mrad_s)
        return (0, 0, self.spin_sign * self.spin_rate_mrad_s)
