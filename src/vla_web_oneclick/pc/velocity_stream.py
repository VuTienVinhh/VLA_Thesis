"""Track LightNav waypoint chunks (H=1..10) over one persistent SSH/USB session.

Phase 4.3 clean control architecture:
- Single Command Arbitrator with strict priority: P0 > P1 > P2 > P3.
- Layer P2: FloorProjection + 3-state LocalFreeSpaceEstimator + LocalObstacleMemory
  (odom-aligned 3.5 s TTL, 1.2 m radius, free-space clearing) + Single-Margin
  Swept-Footprint Checker + 13 smooth-roll primitives + Side Commitment + 4-tick Handback.
- Hub R17_DIRECTIONAL_EXIT forward-only unlock (`[+60, 0, 0]`, `0.036 m / -0.05 m` near-bumper
  hold, 5.0 s timeout with 1x re-arm retry -> `TERRAIN_LOCK_TIMEOUT`, preserved across non-terminal
  `STOP_UNVERIFIED` holds) + search clock pause during Hub unlock.
- Active exploration (`SEARCH_SPIN` <-> `EXPLORE_MOVE` 1.6 m / 16 s / 4 s no-progress guard)
  when target is occluded.
- Preserves VLA_VELOCITY_V1 / HUB_BUILD / STOP->STOPPED,QUIT protocol and Web UI stdout.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from threading import Thread
import time

from .floor_projection import FloorProjection, load_floor_projection
from .lightnav_client import (
    LightNavClient,
    LightNavPrediction,
    create_lightnav_client,
)
from .local_freespace import LocalFreeSpaceEstimator, score_forward_corridor
from .local_planner import (
    MECANUM_DIAGONAL_PRIMITIVES,
    TERRAIN_EXIT_CHECK_DIST_M,
    TERRAIN_EXIT_GUARD_DIST_M,
    TERRAIN_EXIT_HARD_STOP_CLEARANCE_M,
    LocalPlanner,
    SafetyDecision,
    odom_trajectory_to_local,
)
from .mecanum_tracker import (
    CommandRamp,
    InPlaceSearchController,
    MecanumTracker,
    ZERO,
)
from .stop_supervisor import StopSupervisor
from .velocity_geometry import Odometry, world_trajectory, wrap

PERIOD = 0.08
MAX_PLAN_AGE = 1.65
MOTION_PLAN_MAX_AGE = 2.0
PLAN_SLOWDOWN_S = 0.40
PLAN_REFRESH_GRACE = 2.0
NO_WAYPOINT_TIMEOUT_S = 4.0
TERRAIN_EXIT_VX_MM_S = 85
TERRAIN_EXIT_TIMEOUT_S = 5.0
TERRAIN_EXIT_HOLD_RETRY_S = 1.2
TERRAIN_EXIT_MAX_RETRIES = 1
EXPLORE_STATIONARY_WP_DIST_M = 0.08
EXPLORE_FALLBACK_WAYPOINTS_BODY: tuple[tuple[float, float, float], ...] = (
    (0.25, 0.0, 0.0),
    (0.50, 0.0, 0.0),
    (0.75, 0.0, 0.0),
    (1.00, 0.0, 0.0),
)
SEARCH_CLOCK_PAUSE_MODES = ("TERRAIN_ARM", "TERRAIN_EXIT", "WAIT_NEW_VIEW")

MOTION_STALL_MIN_VX_MM_S = 40
MOTION_STALL_MIN_WZ_MRAD_S = 150
MOTION_STALL_WINDOW_S = 3.5
MOTION_STALL_MAX_POS_M = 0.005
MOTION_STALL_MAX_YAW_RAD = 0.03
MOTION_STALL_EXCLUDED_MODES = (
    "WAIT",
    "WAIT_NEW_VIEW",
    "AI_STOP",
    "AI_STOP_CHECK",
    "STOP_UNVERIFIED",
)

# Receipt times on the PC include USB, the Pi relay, and Wi-Fi.
ODOM_HOLD_S = 0.30
ACK_HOLD_S = 0.34
LINK_LOST_S = 1.10

STOPPED = ("STOPPED,", "HUB_STOP_UNCONFIRMED", "BRIDGE_EOF")
PROTOCOL = "VLA_VELOCITY_V1"
HUB_BUILD = "R17_DIRECTIONAL_EXIT"
PC_BUILD = "VLA_DEV_PHASE6_6"

BLOCKED_TEXT = {
    "TARGET_STOP_NOT_VERIFIED": "Xe đã dừng vì chưa xác nhận được mục tiêu tại vị trí AI báo STOP.",
    "LOCAL_PATH_BLOCKED": "Xe đã dừng vì lối đi phía trước bị chặn.",
    "SEARCH_TIMEOUT": "Xe đã dừng vì hết thời gian tìm kiếm (xoay + thăm dò) mà không thấy đối tượng.",
    "TERRAIN_LOCK_TIMEOUT": "Xe đã dừng an toàn vì Hub chưa mở khóa hướng thoát địa hình (TERRAIN_CLEAR) sau khi thử lại.",
}

# Surface PHASE lines in the existing Web UI status bar.
STATUS = {
    "FOLLOW": "Đang bám quỹ đạo LightNav",
    "FOLLOW_SLOWDOWN": "Đang giảm tốc chờ cập nhật LightNav",
    "SEARCH_SPIN": "Đang xoay tại chỗ tìm mục tiêu",
    "EXPLORE_ALIGN": "Đang xoay hướng về hành lang thoáng nhất để thăm dò",
    "EXPLORE_MOVE": "Đang di chuyển thăm dò sang góc nhìn mới để tìm mục tiêu",
    "SEARCH_TIMEOUT": "Hết thời gian xoay tìm mục tiêu, dừng xe an toàn",
    "LOCAL_AVOID": "Đang né vật cản cục bộ (Mecanum rollout)",
    "LOCAL_BLOCKED": "Lối đi phía trước bị chặn, đang chờ đường thoáng",
    "STOP_UNVERIFIED": "Xe đang chờ: AI báo STOP nhưng chưa xác nhận đúng mục tiêu",
    "AI_STOP_CHECK": "Đã nhận STOP hợp lệ từ LightNav, dừng xe",
    "HUB_FEEDBACK_WAIT": "Đang chờ phản hồi ổn định từ Hub",
    "TERRAIN_ARM": "Hub phát hiện bánh bị ghì, đang xác nhận dừng",
    "TERRAIN_EXIT": "Đang nhích thẳng/lùi chậm để mở khóa hướng từ Hub",
    "TERRAIN_LOCK_TIMEOUT": "Quá thời gian mở khóa địa hình từ Hub, dừng xe an toàn",
    "WAIT_NEW_VIEW": "Đang chờ ảnh mới sau chuyển động",
    "WAIT": "Xe đang chờ dự đoán mới",
    "USER_STOP": "Người dùng yêu cầu dừng xe",
    "P0_FAULT": "Cắt vận tốc khẩn cấp (P0)",
}
STATUS_TEXT = STATUS


def read_relay(source, inbox: SimpleQueue) -> None:
    try:
        for line in source:
            inbox.put((time.monotonic(), line.strip().decode("utf-8", errors="replace")))
    finally:
        inbox.put((time.monotonic(), "BRIDGE_EOF"))


class ControlLoop:
    """12.5 Hz Single Command Arbitrator (P0 > P1 > P2 > P3)."""

    def __init__(
        self,
        process,
        inbox: SimpleQueue,
        client: LightNavClient,
        geometry,
        identity,
        log,
        halt,
        *,
        tracker: MecanumTracker | None = None,
        stop_supervisor: StopSupervisor | None = None,
        planner: LocalPlanner | None = None,
        freespace: LocalFreeSpaceEstimator | None = None,
        projection: FloorProjection | None = None,
        search_controller: InPlaceSearchController | None = None,
        config_dir: Path | None = None,
        ready_timeout_s: float = 12.0,
        period_s: float = PERIOD,
        no_waypoint_timeout_s: float = NO_WAYPOINT_TIMEOUT_S,
        odom_hold_s: float = ODOM_HOLD_S,
        ack_hold_s: float = ACK_HOLD_S,
        link_lost_s: float = LINK_LOST_S,
        terrain_exit_timeout_s: float = TERRAIN_EXIT_TIMEOUT_S,
        terrain_exit_max_retries: int = TERRAIN_EXIT_MAX_RETRIES,
        motion_stall_window_s: float = MOTION_STALL_WINDOW_S,
    ) -> None:
        self.process = process
        self.inbox = inbox
        self.client = client
        self.geometry = geometry
        self.odom = Odometry(geometry)
        self.identity = identity
        self.log = log
        self.halt = halt

        cfg_root = Path(config_dir) if config_dir is not None else Path(__file__).resolve().parents[1]
        if projection is not None:
            self.projection = projection
        elif freespace is not None:
            self.projection = freespace.projection
        else:
            self.projection = load_floor_projection(
                cfg_root,
                half_length_m=getattr(geometry, "body_length_mm", 204) / 2000.0,
            )

        self.freespace = freespace
        self.planner = planner or LocalPlanner(geometry, primitives=MECANUM_DIAGONAL_PRIMITIVES)
        self.tracker = tracker or MecanumTracker()
        self.search_ctrl = search_controller or InPlaceSearchController()
        self.stop_sup = stop_supervisor or StopSupervisor()
        self.ramp = CommandRamp()

        self.ready_timeout_s = float(ready_timeout_s)
        self.period_s = float(period_s)
        self.no_waypoint_timeout_s = float(no_waypoint_timeout_s)
        self.odom_hold_s = float(odom_hold_s)
        self.ack_hold_s = float(ack_hold_s)
        self.link_lost_s = float(link_lost_s)
        self.terrain_exit_timeout_s = float(terrain_exit_timeout_s)
        self.terrain_exit_max_retries = max(0, int(terrain_exit_max_retries))
        self.motion_stall_window_s = float(motion_stall_window_s)

        self.ready = False
        self.hub_build: str | None = None
        self.sent = 0
        self.ack = 0
        self.pending: deque[tuple[int, float]] = deque()
        self.last_ack_at: float | None = None
        self.link_zero_seq: int | None = None
        self.terrain_zero_seq: int | None = None
        self.terrain_exit_active: bool = False
        self.terrain_exit_since: float = 0.0
        self.terrain_exit_sign: int = 0
        self.terrain_exit_retries: int = 0
        self.terrain_exit_paused_at: float | None = None
        self.terrain_axis_locked: bool = False
        self.terrain_hold_since: float | None = None
        self.view_after: float | None = None

        self.last_target_yaw_odom: float | None = None
        self.last_avoid_side: int = 0
        self._diag_hold_yaw: float | None = None
        self.explore_heading_yaw: float | None = None
        self.stall_watch_since: float | None = None
        self.stall_watch_pose: tuple[float, float, float] | None = None

        self.plan: LightNavPrediction | None = None
        self.trajectory_odom: tuple[tuple[float, float, float], ...] | None = None
        self.latest_observation_at: float | None = None
        self.logged_pred_job_id: str | None = None
        self.accepted_job_id: str | None = None
        self.reported_mode: str | None = None

        self.tick_count = 0
        self.rollout_ticks = 0
        self.total_motion_ticks = 0

    def _apply_diag_yaw_hold(
        self,
        safety: SafetyDecision,
        cmd: tuple[int, int, int],
        pose: tuple[float, float, float],
    ) -> tuple[int, int, int]:
        if (safety.chosen_primitive or "").startswith("diag_"):
            if self._diag_hold_yaw is None:
                self._diag_hold_yaw = float(pose[2])
            yaw_err = wrap(self._diag_hold_yaw - float(pose[2]))
            if abs(yaw_err) >= 0.28:
                wz_hold = max(-45, min(45, round(1000.0 * 0.5 * yaw_err)))
                return (cmd[0], cmd[1], wz_hold)
            return cmd
        self._diag_hold_yaw = None
        return cmd

    @property
    def nonzero_cmds_after_stop(self) -> int:
        return self.stop_sup.nonzero_cmds_after_stop

    @property
    def rollout_ratio(self) -> float:
        if self.total_motion_ticks <= 0:
            return 0.0
        return round(self.rollout_ticks / self.total_motion_ticks, 4)

    def event(self, event_name: str, *, at: float | None = None, **fields) -> None:
        payload = {
            "at": time.monotonic() if at is None else at,
            "tick": self.tick_count,
            "event": event_name,
            **fields,
        }
        self.log.write(json.dumps(payload) + "\n")

    def _geometry_dict(self) -> dict:
        return {
            "circumference_mm": getattr(self.geometry, "circumference_mm", None),
            "arm_mm": getattr(self.geometry, "arm_mm", None),
            "body_width_mm": getattr(self.geometry, "body_width_mm", None),
            "body_length_mm": getattr(self.geometry, "body_length_mm", None),
            "safety_margin_mm": getattr(self.geometry, "safety_margin_mm", None),
            "geometry_estimated": getattr(self.geometry, "geometry_estimated", True),
        }

    def reset(self) -> None:
        """Reset transient session state (planner, search/explore heading, terrain unlock, watchdogs)."""
        self.explore_heading_yaw = None
        self.planner.reset()
        self.search_ctrl.reset()
        self._reset_terrain_exit()
        self.last_target_yaw_odom = None
        self.last_avoid_side = 0
        self.stall_watch_since = None
        self.stall_watch_pose = None

    def _reset_terrain_exit(self) -> None:
        self.terrain_zero_seq = None
        self.terrain_exit_active = False
        self.terrain_exit_since = 0.0
        self.terrain_exit_sign = 0
        self.terrain_exit_retries = 0
        self.terrain_exit_paused_at = None
        self.terrain_axis_locked = False
        self.terrain_hold_since = None

    def _pause_terrain_exit(self, now: float) -> None:
        if self.terrain_exit_active and self.terrain_exit_paused_at is None:
            self.terrain_exit_paused_at = now

    def _resume_terrain_exit(self, now: float) -> None:
        if self.terrain_exit_paused_at is not None:
            delta = max(0.0, now - self.terrain_exit_paused_at)
            self.terrain_exit_paused_at = None
            if self.terrain_exit_active:
                self.terrain_exit_since += delta
                if self.terrain_hold_since is not None:
                    self.terrain_hold_since += delta

    def _emit_mode_change(self, mode: str) -> None:
        if mode == self.reported_mode:
            return
        self.reported_mode = mode
        frame = self.plan.frame_seq if self.plan is not None else None
        print("PHASE," + STATUS.get(mode, mode), flush=True)
        print(f"MOTION_MODE,{mode},frame={frame}", flush=True)

    def receive(self) -> None:
        while True:
            try:
                at, line = self.inbox.get_nowait()
            except Empty:
                break
            if line == "BRIDGE_READY," + PROTOCOL:
                self.ready = True
            elif line.startswith("HUB_BUILD,"):
                self.hub_build = line.split(",", 1)[1]
                self.event("relay", at=at, line=line)
                print("PI:", line, flush=True)
            elif line.startswith("ODOM,"):
                seq, fl, fr, rl, rr = (int(v) for v in line.split(",")[1:])
                if not self.ack <= seq <= self.sent:
                    raise RuntimeError("USB_ACK_OUT_OF_RANGE")
                if seq > self.ack:
                    skipped = seq - self.ack - 1
                    while self.pending and self.pending[0][0] < seq:
                        self.pending.popleft()
                    if not self.pending or self.pending[0][0] != seq:
                        raise RuntimeError("USB_ACK_UNEXPECTED")
                    sent_at = self.pending.popleft()[1]
                    self.last_ack_at = at
                    self.event(
                        "ack",
                        at=at,
                        seq=seq,
                        round_trip_ms=round(1000.0 * (at - sent_at), 2),
                        superseded=skipped,
                    )
                self.ack = seq
                self.odom.add(at, (fl, fr, rl, rr))
                pose = self.odom.history[-1][1]
                self.search_ctrl.update_odometry(
                    pose[2],
                    now=at,
                    pose_xy=(pose[0], pose[1]),
                )
                self._flush_explore_transitions(at, pose)
                self.event(
                    "odometry",
                    at=at,
                    seq=seq,
                    ticks=[fl, fr, rl, rr],
                    pose=list(pose),
                )
            else:
                self.event("relay", at=at, line=line)
                print("PI:", line, flush=True)
                if line.startswith(STOPPED):
                    raise RuntimeError(line)
                if line.startswith("TURN_BIND,"):
                    if not self.terrain_exit_active:
                        self.terrain_exit_retries = 0
                    self.terrain_zero_seq = self.sent + 1
                    self.terrain_exit_active = True
                    self.terrain_exit_since = at
                    self.terrain_exit_sign = 0
                    self.terrain_axis_locked = False
                    self.terrain_hold_since = None
                    self.terrain_exit_paused_at = at if self.stop_sup.is_blocking_motion else None
                elif line.startswith("TERRAIN_AXIS,"):
                    parts = line.split(",")
                    if len(parts) >= 3:
                        try:
                            axis_vx = int(parts[2])
                        except ValueError:
                            axis_vx = 0
                        if axis_vx != 0:
                            self.terrain_exit_sign = 1 if axis_vx > 0 else -1
                            self.terrain_axis_locked = True
                elif line.startswith("TERRAIN_CLEAR,"):
                    self._reset_terrain_exit()
                    self.view_after = at

    def hold_for_feedback(self, now: float) -> bool:
        odom_gap = now - self.odom.history[-1][0]
        ack_gap = 0.0
        if self.pending:
            oldest = self.pending[0][1]
            ack_gap = now - max(oldest, self.last_ack_at if self.last_ack_at is not None else oldest)
        if max(odom_gap, ack_gap) >= self.link_lost_s:
            self.event(
                "relay",
                at=now,
                line=f"HUB_FEEDBACK_LOST,odom_gap_ms={round(1000 * odom_gap)},ack_gap_ms={round(1000 * ack_gap)}",
            )
            self._emergency_zero(now, mode="P0_FAULT")
            raise RuntimeError("HUB_FEEDBACK_LOST")
        if self.link_zero_seq is not None:
            if self.ack < self.link_zero_seq or odom_gap > 0.18 or ack_gap > 0.22:
                return True
            self.event("relay", at=now, line=f"HUB_FEEDBACK_RESUMED,seq={self.ack}")
            print(f"HUB_FEEDBACK_RESUMED,seq={self.ack}", flush=True)
            self.link_zero_seq = None
            self.view_after = now
        if odom_gap >= self.odom_hold_s or ack_gap >= self.ack_hold_s:
            self.link_zero_seq = self.sent + 1
            self.event(
                "relay",
                at=now,
                line=f"HUB_FEEDBACK_HOLD,seq={self.ack},neutral_seq={self.link_zero_seq}",
            )
            print(f"HUB_FEEDBACK_HOLD,seq={self.ack}", flush=True)
            return True
        return False

    def send_velocity(
        self,
        axes: tuple[int, int, int],
        now: float,
        *,
        target_axes: tuple[int, int, int],
        active_layer: str,
        mode: str,
    ) -> None:
        """Send one velocity frame to the Pi relay and emit a control_tick JSONL record."""
        # Hard P1 invariant at the final velocity gate.
        gated = self.stop_sup.gate_command(axes)
        self.sent += 1
        request = f"V,{self.sent},{gated[0]},{gated[1]},{gated[2]}\n"
        self.process.stdin.write(request.encode("ascii"))
        self.process.stdin.flush()
        self.pending.append((self.sent, now))
        self.stop_sup.audit_sent_command(gated)

        pose = list(self.odom.history[-1][1]) if self.odom.history else [0.0, 0.0, 0.0]
        odom_gap_ms = (
            round(1000.0 * (now - self.odom.history[-1][0])) if self.odom.history else None
        )
        self.event(
            "control_tick",
            at=now,
            active_layer=active_layer,
            mode=mode,
            pose_odom=[round(v, 4) for v in pose],
            cmd_target=list(target_axes),
            cmd_sent=list(gated),
            seq=self.sent,
            ack_seq=self.ack,
            odom_gap_ms=odom_gap_ms,
        )

    def _emergency_zero(self, now: float, *, active_layer: str = "P0_FAULT", mode: str = "P0_FAULT") -> None:
        """Bypass CommandRamp and immediately issue ZERO on P0/P1 triggers."""
        self.ramp.update(ZERO, now, False)
        self._emit_mode_change(mode)
        self.tick_count += 1
        try:
            self.send_velocity(
                ZERO,
                now,
                target_axes=ZERO,
                active_layer=active_layer,
                mode=mode,
            )
        except OSError:
            pass

    def wait_ready(self) -> None:
        allow_override = os.environ.get("VLA_ALLOW_HUB_BUILD_OVERRIDE") == "1"
        until = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < until:
            self.halt()
            self.receive()
            if self.ready and self.odom.history:
                if not allow_override and self.hub_build != HUB_BUILD:
                    raise RuntimeError("HUB_BUILD_MISMATCH," + str(self.hub_build))
                return
            time.sleep(0.025)
        raise RuntimeError("VELOCITY_PI_OR_HUB_NOT_READY")

    def _log_prediction(self, pred: LightNavPrediction, now: float) -> None:
        self.event(
            "lightnav_pred",
            at=now,
            source=pred.source,
            job_id=pred.job_id,
            frame_seq=pred.frame_seq,
            capture_mono=pred.capture_mono,
            predict_ms=pred.predict_ms,
            stop=pred.stop,
            visible=pred.visible,
            apos_id=pred.apos_id,
            opos_id=pred.opos_id,
            num_waypoints=len(pred.waypoints),
            waypoints_body=[[round(v, 4) for v in pt] for pt in pred.waypoints],
        )

    def _log_stop_decision(self, decision, now: float) -> None:
        self.event(
            "stop_decision",
            at=now,
            state=decision.state,
            reason=decision.reason,
            job_id=decision.job_id,
            visible=decision.visible,
            opos_id=decision.opos_id,
        )

    def _log_safety_eval(self, safety: SafetyDecision, now: float) -> None:
        self.event("safety_eval", at=now, **safety.safety_eval_fields())

    def _flush_explore_transitions(
        self,
        now: float,
        pose: tuple[float, float, float] | None = None,
    ) -> None:
        transitions = self.search_ctrl.pop_transitions()
        if not transitions:
            return
        cur_pose = (
            list(pose)
            if pose is not None
            else (list(self.odom.history[-1][1]) if self.odom.history else [0.0, 0.0, 0.0])
        )
        rounded_pose = [round(float(v), 4) for v in cur_pose]
        for tr in transitions:
            if tr.get("from") == "EXPLORE_MOVE":
                self.explore_heading_yaw = None
            if tr.get("to") == "EXPLORE_MOVE" and self.search_ctrl.explore_active:
                self.explore_heading_yaw = (
                    float(self.search_ctrl.best_corridor_yaw_rad)
                    if self.search_ctrl.best_corridor_yaw_rad is not None
                    else float(cur_pose[2])
                )
            self.event("explore_phase_change", at=now, pose_odom=rounded_pose, **tr)
        if not self.search_ctrl.explore_active:
            self.explore_heading_yaw = None

    def _build_explore_trajectory(
        self,
        pose: tuple[float, float, float],
    ) -> tuple[tuple[float, float, float], ...]:
        """Build a straight forward trajectory locked to the chosen open-corridor heading during EXPLORE_MOVE."""
        if self.explore_heading_yaw is None:
            self.explore_heading_yaw = (
                float(self.search_ctrl.best_corridor_yaw_rad)
                if self.search_ctrl.best_corridor_yaw_rad is not None
                else float(pose[2])
            )
        anchor_pose = (float(pose[0]), float(pose[1]), float(self.explore_heading_yaw))
        return world_trajectory(anchor_pose, EXPLORE_FALLBACK_WAYPOINTS_BODY)

    def _check_motion_stall_watchdog(
        self,
        command: tuple[int, int, int],
        pose: tuple[float, float, float],
        mode: str,
        now: float,
    ) -> None:
        """Log `motion_stall_watchdog` if non-zero motion is commanded > 3.5 s without odom progress."""
        moving_cmd = mode not in MOTION_STALL_EXCLUDED_MODES and (
            abs(int(command[0])) >= MOTION_STALL_MIN_VX_MM_S
            or abs(int(command[2])) >= MOTION_STALL_MIN_WZ_MRAD_S
        )
        if not moving_cmd:
            self.stall_watch_since = None
            self.stall_watch_pose = None
            return

        cur_pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        if self.stall_watch_since is None or self.stall_watch_pose is None:
            self.stall_watch_since = now
            self.stall_watch_pose = cur_pose
            return

        delta_pos = math.hypot(
            cur_pose[0] - self.stall_watch_pose[0],
            cur_pose[1] - self.stall_watch_pose[1],
        )
        delta_yaw = abs(wrap(cur_pose[2] - self.stall_watch_pose[2]))
        if delta_pos >= MOTION_STALL_MAX_POS_M or delta_yaw >= MOTION_STALL_MAX_YAW_RAD:
            self.stall_watch_since = now
            self.stall_watch_pose = cur_pose
            return

        if (now - self.stall_watch_since) > self.motion_stall_window_s:
            self.event(
                "motion_stall_watchdog",
                at=now,
                mode=mode,
                cmd_sent=list(command),
                terrain_exit_active=self.terrain_exit_active,
                elapsed_s=round(now - self.stall_watch_since, 3),
                delta_pos_m=round(delta_pos, 5),
                delta_yaw_rad=round(delta_yaw, 5),
                pose_odom=[round(v, 4) for v in cur_pose],
            )
            self.stall_watch_since = now
            self.stall_watch_pose = cur_pose

    def run(self) -> str:
        self.wait_ready()
        self.reset()
        started = time.monotonic()
        next_tick = started
        started_plan = False
        waiting_for_plan = False

        self.event(
            "session_start",
            at=started,
            pc_build=PC_BUILD,
            hub_build=self.hub_build,
            identity=list(self.identity),
            backend=self.client.source,
            geometry=self._geometry_dict(),
            calibration=self.projection.calibration_info(),
        )
        print("PHASE,VELOCITY_STREAM", flush=True)
        print(
            f"{PC_BUILD},chunk=1..10,cal={self.projection.mode}",
            flush=True,
        )

        try:
            while True:
                # --- P0: User E-STOP / halt ---
                self.halt()
                self.receive()
                now = time.monotonic()

                # --- P0: Hub ODOM / ACK watchdog & terrain ---
                was_link_held = self.link_zero_seq is not None
                link_held = self.hold_for_feedback(now)
                if (link_held and not was_link_held) or self.terrain_zero_seq == self.sent + 1:
                    next_tick = now

                # --- P0: AI / Camera / Clock / Task health ---
                health = self.client.poll_health(
                    now,
                    self.identity,
                    started_at=started,
                    started_plan=started_plan,
                )
                if not health.ok and not health.waiting:
                    self._emergency_zero(now, active_layer="P0_FAULT", mode="P0_FAULT")
                    if health.fatal:
                        raise RuntimeError(health.reason or "AI_HEALTH_FAULT")
                    return health.reason or "AI_PAUSED"

                # --- Prediction ingestion & P1 STOP Supervisor ---
                if health.ok:
                    pred = self.client.latest_prediction()
                    if pred is not None:
                        is_new_job = pred.job_id != self.logged_pred_job_id
                        if is_new_job:
                            self.logged_pred_job_id = pred.job_id
                            self._log_prediction(pred, now)

                        # Always run P1 on new jobs (and while holding, on any new non-STOP).
                        if is_new_job or (pred.job_id != self.accepted_job_id):
                            stop_dec = self.stop_sup.on_prediction(pred, now)
                            if stop_dec.changed:
                                self._log_stop_decision(stop_dec, now)
                            if stop_dec.clear_plan or stop_dec.hold_zero:
                                self.plan = None
                                self.trajectory_odom = None
                                self.explore_heading_yaw = None
                                self.search_ctrl.on_stop()
                                self._flush_explore_transitions(now)
                                if stop_dec.terminal:
                                    self.planner.reset()
                                    self._reset_terrain_exit()
                                    self.last_avoid_side = 0
                                else:
                                    self._pause_terrain_exit(now)
                                self.stall_watch_since = None
                                self.stall_watch_pose = None
                                waiting_for_plan = False
                                if stop_dec.changed or stop_dec.terminal:
                                    self.latest_observation_at = now
                                    self._emergency_zero(
                                        now,
                                        active_layer="P1_STOP",
                                        mode=stop_dec.mode or "STOP_UNVERIFIED",
                                    )
                                    next_tick = now + self.period_s
                                if stop_dec.terminal:
                                    return stop_dec.finish_reason or "AI_STOP"
                            elif not pred.stop and pred.job_id != self.accepted_job_id:
                                if stop_dec.state == "CLEARED":
                                    self._resume_terrain_exit(now)
                                if (
                                    self.latest_observation_at is None
                                    or pred.capture_mono > self.latest_observation_at
                                ):
                                    capture_pose = self.odom.at(pred.capture_mono)
                                    if capture_pose is not None:
                                        self.latest_observation_at = pred.capture_mono
                                        self.accepted_job_id = pred.job_id
                                        self.plan = pred
                                        self.trajectory_odom = world_trajectory(
                                            capture_pose, pred.waypoints
                                        )
                                        cur_pose = self.odom.history[-1][1]
                                        cur_yaw = cur_pose[2]
                                        self.search_ctrl.on_prediction(
                                            pred,
                                            current_yaw=cur_yaw,
                                            now=now,
                                            capture_yaw=capture_pose[2],
                                            avoid_side=self.last_avoid_side,
                                            clear_avoid_on_visible=(not self.planner.rollout_active),
                                        )
                                        self._flush_explore_transitions(now, cur_pose)
                                        self.last_target_yaw_odom = self.search_ctrl.last_target_yaw_odom
                                        self.last_avoid_side = self.search_ctrl.last_avoid_side
                                        started_plan = True
                                        print(
                                            "STREAM_PLAN,frame={},yaw_deg={:.1f},predict_ms={}".format(
                                                pred.frame_seq,
                                                math.degrees(pred.waypoints[0][2]),
                                                pred.predict_ms,
                                            ),
                                            flush=True,
                                        )
                                        if waiting_for_plan:
                                            waiting_for_plan = False
                                            print(f"PLAN_RESUMED,frame={pred.frame_seq}", flush=True)

                # --- Plan freshness checks ---
                age = (now - self.plan.capture_mono) if self.plan is not None else 0.0
                if self.plan is not None:
                    if age >= MAX_PLAN_AGE + PLAN_REFRESH_GRACE:
                        self._emergency_zero(now, active_layer="P0_FAULT", mode="WAIT")
                        return "PLAN_EXPIRED"
                    if age > MOTION_PLAN_MAX_AGE and not waiting_for_plan:
                        waiting_for_plan = True
                        next_tick = now
                        print(f"PLAN_WAIT,frame={self.plan.frame_seq}", flush=True)

                if (
                    self.plan is None
                    and not self.stop_sup.is_blocking_motion
                    and (now - started) > self.no_waypoint_timeout_s
                ):
                    self._emergency_zero(now, active_layer="P0_FAULT", mode="WAIT")
                    return "NO_FRESH_WAYPOINT"

                # --- 12.5 Hz Control Tick: Strict P0 > P1 > P2 > P3 Arbitration ---
                if now >= next_tick:
                    next_tick = now + self.period_s
                    self.tick_count += 1
                    pose = self.odom.history[-1][1]
                    self.search_ctrl.update_odometry(
                        pose[2],
                        now=now,
                        pose_xy=(pose[0], pose[1]),
                    )
                    self._flush_explore_transitions(now, pose)

                    active_layer = "P3_TRACKER"
                    mode = "WAIT"
                    target: tuple[int, int, int] = ZERO
                    allow_ramp = False
                    bypass_ramp_terrain = False

                    # P0: Link hold
                    if link_held:
                        active_layer = "P0_FAULT"
                        mode = "HUB_FEEDBACK_WAIT"
                        target = ZERO
                        allow_ramp = False
                    else:
                        # P1: Independent STOP Supervisor (strict P0 > P1 > P2 > P3)
                        stop_tick = self.stop_sup.tick(now)
                        if not stop_tick.hold_zero:
                            self._resume_terrain_exit(now)
                        if stop_tick.hold_zero:
                            if stop_tick.changed:
                                self._log_stop_decision(stop_tick, now)
                            self.explore_heading_yaw = None
                            self.search_ctrl.on_stop()
                            self._flush_explore_transitions(now, pose)
                            if stop_tick.terminal:
                                self.planner.reset()
                                self._reset_terrain_exit()
                                self.last_avoid_side = 0
                            else:
                                self._pause_terrain_exit(now)
                            self.stall_watch_since = None
                            self.stall_watch_pose = None
                            active_layer = "P1_STOP"
                            mode = stop_tick.mode or "STOP_UNVERIFIED"
                            target = ZERO
                            allow_ramp = False
                            if stop_tick.terminal:
                                self.ramp.update(ZERO, now, False)
                                self._emit_mode_change(mode)
                                self.send_velocity(
                                    ZERO,
                                    now,
                                    target_axes=ZERO,
                                    active_layer=active_layer,
                                    mode=mode,
                                )
                                return stop_tick.finish_reason or "TARGET_STOP_NOT_VERIFIED"
                        elif self.terrain_zero_seq is not None and self.ack < self.terrain_zero_seq:
                            self.search_ctrl.hold_stall_window(
                                pose[2],
                                now=now,
                                pose_xy=(pose[0], pose[1]),
                            )
                            if self.terrain_exit_active:
                                self.terrain_exit_since = now
                            active_layer = "P0_FAULT"
                            mode = "TERRAIN_ARM"
                            target = ZERO
                            allow_ramp = False
                        elif self.terrain_exit_active:
                            # Hub R17_DIRECTIONAL_EXIT unlock: forward straight creep (vy=0, wz=0) until TERRAIN_CLEAR
                            self.search_ctrl.hold_stall_window(
                                pose[2],
                                now=now,
                                pose_xy=(pose[0], pose[1]),
                            )
                            elapsed_terrain = now - self.terrain_exit_since
                            hold_elapsed = (
                                (now - self.terrain_hold_since)
                                if self.terrain_hold_since is not None
                                else 0.0
                            )
                            hold_stalled = (
                                self.terrain_hold_since is not None
                                and hold_elapsed >= TERRAIN_EXIT_HOLD_RETRY_S
                            )
                            if elapsed_terrain >= self.terrain_exit_timeout_s or (
                                hold_stalled and self.terrain_exit_retries < self.terrain_exit_max_retries
                            ):
                                if self.terrain_exit_retries < self.terrain_exit_max_retries:
                                    prev_sign = self.terrain_exit_sign
                                    next_sign = ((-prev_sign) if prev_sign != 0 else -1) if hold_stalled else 0
                                    self.terrain_exit_retries += 1
                                    self.terrain_zero_seq = self.sent + 1
                                    self.terrain_exit_active = True
                                    self.terrain_exit_since = now
                                    self.terrain_exit_sign = next_sign
                                    self.terrain_axis_locked = False
                                    self.terrain_hold_since = None
                                    self.event(
                                        "terrain_exit_retry",
                                        at=now,
                                        retry=self.terrain_exit_retries,
                                        reason="hold_blocked" if hold_stalled else "timeout",
                                        prev_sign=prev_sign,
                                        next_sign=next_sign,
                                        elapsed_s=round(elapsed_terrain, 3),
                                        hold_elapsed_s=round(hold_elapsed, 3),
                                        neutral_seq=self.terrain_zero_seq,
                                        pose_odom=[round(v, 4) for v in pose],
                                    )
                                    active_layer = "P2_TERRAIN"
                                    mode = "TERRAIN_ARM"
                                    target = ZERO
                                    allow_ramp = False
                                else:
                                    self.event(
                                        "terrain_exit_timeout",
                                        at=now,
                                        elapsed_s=round(elapsed_terrain, 3),
                                        retries=self.terrain_exit_retries,
                                        pose_odom=[round(v, 4) for v in pose],
                                    )
                                    self._reset_terrain_exit()
                                    self.ramp.update(ZERO, now, False)
                                    self._emit_mode_change("TERRAIN_LOCK_TIMEOUT")
                                    self.send_velocity(
                                        ZERO,
                                        now,
                                        target_axes=ZERO,
                                        active_layer="P2_TERRAIN",
                                        mode="TERRAIN_EXIT",
                                    )
                                    return "TERRAIN_LOCK_TIMEOUT"
                            else:
                                grid = (
                                    self.freespace.latest_grid(now)
                                    if self.freespace is not None
                                    else None
                                )
                                grid_capture_pose = (
                                    (self.odom.at(grid.timestamp_mono) or pose)
                                    if grid is not None
                                    else None
                                )
                                terrain_safety = self.planner.evaluate_terrain_exit(
                                    grid,
                                    now,
                                    robot_pose=pose,
                                    capture_pose=grid_capture_pose,
                                    vx_mm_s=TERRAIN_EXIT_VX_MM_S,
                                    check_dist_m=TERRAIN_EXIT_GUARD_DIST_M,
                                    locked_sign=self.terrain_exit_sign,
                                    hard_stop_clearance_m=TERRAIN_EXIT_HARD_STOP_CLEARANCE_M,
                                )
                                exit_vx = (
                                    terrain_safety.cmd[0]
                                    if terrain_safety.cmd is not None
                                    else ((self.terrain_exit_sign or 1) * TERRAIN_EXIT_VX_MM_S)
                                )
                                if exit_vx != 0:
                                    if self.terrain_exit_sign == 0:
                                        self.terrain_exit_sign = 1 if exit_vx > 0 else -1
                                    self.terrain_hold_since = None
                                else:
                                    if self.terrain_hold_since is None:
                                        self.terrain_hold_since = now
                                self._log_safety_eval(terrain_safety, now)
                                target = (int(exit_vx), 0, 0)
                                active_layer = "P2_TERRAIN"
                                mode = "TERRAIN_EXIT"
                                allow_ramp = True
                                bypass_ramp_terrain = True
                        elif self.search_ctrl.timed_out:
                            self.search_ctrl.resume_clock(now=now)
                            self.ramp.update(ZERO, now, False)
                            self._emit_mode_change("SEARCH_TIMEOUT")
                            self.send_velocity(
                                ZERO,
                                now,
                                target_axes=ZERO,
                                active_layer="P3_TRACKER",
                                mode="SEARCH_TIMEOUT",
                            )
                            return "SEARCH_TIMEOUT"
                        elif self.view_after is not None and not (
                            self.plan is not None and self.plan.capture_mono >= self.view_after
                        ):
                            self.search_ctrl.hold_stall_window(
                                pose[2],
                                now=now,
                                pose_xy=(pose[0], pose[1]),
                            )
                            active_layer = "P3_TRACKER"
                            mode = "WAIT_NEW_VIEW"
                            target = ZERO
                            allow_ramp = False
                        elif self.plan is not None and self.trajectory_odom is not None and not waiting_for_plan:
                            self.view_after = None
                            self.search_ctrl.resume_clock(now=now)
                            grid = self.freespace.latest_grid(now) if self.freespace is not None else None
                            grid_capture_pose = (
                                (self.odom.at(grid.timestamp_mono) or pose)
                                if grid is not None
                                else None
                            )
                            if self.search_ctrl.active and grid is not None and not grid.stale:
                                score, clear_d = score_forward_corridor(grid)
                                self.search_ctrl.record_heading_openness(pose[2], score, clear_d)
                            self.search_ctrl.update_odometry(
                                pose[2],
                                now=now,
                                pose_xy=(pose[0], pose[1]),
                            )
                            self._flush_explore_transitions(now, pose)
                            if self.search_ctrl.timed_out:
                                self.ramp.update(ZERO, now, False)
                                self._emit_mode_change("SEARCH_TIMEOUT")
                                self.send_velocity(
                                    ZERO,
                                    now,
                                    target_axes=ZERO,
                                    active_layer="P3_TRACKER",
                                    mode="SEARCH_TIMEOUT",
                                )
                                return "SEARCH_TIMEOUT"

                            remaining = min(1.0, max(0.0, (MOTION_PLAN_MAX_AGE - age) / PLAN_SLOWDOWN_S))

                            if not self.search_ctrl.explore_active:
                                self.explore_heading_yaw = None

                            if self.search_ctrl.active or self.search_ctrl.align_active:
                                spin_mode = (
                                    "EXPLORE_ALIGN"
                                    if self.search_ctrl.align_active
                                    else "SEARCH_SPIN"
                                )
                                if self.search_ctrl.rolling_turn_active:
                                    rolling_cmd = self.search_ctrl.spin_command(front_clear=True)
                                    assert rolling_cmd is not None
                                    rolling_safety = self.planner.evaluate_rolling_turn(
                                        rolling_cmd[0],
                                        rolling_cmd[2],
                                        grid,
                                        now,
                                        robot_pose=pose,
                                        capture_pose=grid_capture_pose,
                                    )
                                    if rolling_safety.action == "PASS_THROUGH":
                                        spin_cmd = rolling_cmd
                                        safety = rolling_safety
                                    else:
                                        spin_cmd = self.search_ctrl.spin_command(front_clear=False)
                                        assert spin_cmd is not None
                                        safety = self.planner.evaluate_in_place_spin(
                                            spin_cmd[2],
                                            grid,
                                            now,
                                            robot_pose=pose,
                                            capture_pose=grid_capture_pose,
                                        )
                                else:
                                    spin_cmd = self.search_ctrl.spin_command(front_clear=False)
                                    assert spin_cmd is not None
                                    safety = self.planner.evaluate_in_place_spin(
                                        spin_cmd[2],
                                        grid,
                                        now,
                                        robot_pose=pose,
                                        capture_pose=grid_capture_pose,
                                    )

                                self._log_safety_eval(safety, now)
                                if safety.action == "BLOCKED":
                                    active_layer = "P2_BLOCKED"
                                    mode = "LOCAL_BLOCKED"
                                    target = ZERO
                                    allow_ramp = False
                                    if safety.timed_out:
                                        self.ramp.update(ZERO, now, False)
                                        self._emit_mode_change(mode)
                                        self.send_velocity(
                                            ZERO,
                                            now,
                                            target_axes=ZERO,
                                            active_layer=active_layer,
                                            mode=mode,
                                        )
                                        return safety.finish_reason or "LOCAL_PATH_BLOCKED"
                                else:
                                    self.total_motion_ticks += 1
                                    target = (
                                        tuple(round(v * remaining) for v in spin_cmd)  # type: ignore[assignment]
                                        if remaining < 1.0
                                        else spin_cmd
                                    )
                                    active_layer = "P3_TRACKER"
                                    mode = spin_mode
                                    allow_ramp = True
                            elif self.search_ctrl.explore_active:
                                explore_traj = self._build_explore_trajectory(pose)
                                safety = self.planner.evaluate(
                                    explore_traj,
                                    pose,
                                    grid,
                                    now,
                                    capture_pose=grid_capture_pose,
                                )
                                self._log_safety_eval(safety, now)

                                if safety.action == "BLOCKED":
                                    transitioned = self.search_ctrl.report_explore_blocked(
                                        True, now=now
                                    )
                                    self._flush_explore_transitions(now, pose)
                                    if self.search_ctrl.timed_out:
                                        self.ramp.update(ZERO, now, False)
                                        self._emit_mode_change("SEARCH_TIMEOUT")
                                        self.send_velocity(
                                            ZERO,
                                            now,
                                            target_axes=ZERO,
                                            active_layer="P3_TRACKER",
                                            mode="SEARCH_TIMEOUT",
                                        )
                                        return "SEARCH_TIMEOUT"
                                    active_layer = "P2_BLOCKED"
                                    mode = "LOCAL_BLOCKED"
                                    target = ZERO
                                    allow_ramp = False
                                    if not transitioned and safety.timed_out:
                                        self.ramp.update(ZERO, now, False)
                                        self._emit_mode_change(mode)
                                        self.send_velocity(
                                            ZERO,
                                            now,
                                            target_axes=ZERO,
                                            active_layer=active_layer,
                                            mode=mode,
                                        )
                                        return safety.finish_reason or "LOCAL_PATH_BLOCKED"
                                elif safety.action == "ROLLOUT" and safety.cmd is not None:
                                    self.search_ctrl.report_explore_blocked(False, now=now)
                                    self.total_motion_ticks += 1
                                    self.rollout_ticks += 1
                                    if safety.avoid_side != 0:
                                        self.last_avoid_side = safety.avoid_side
                                        self.search_ctrl.record_avoid_side(safety.avoid_side)
                                    rollout_cmd = self._apply_diag_yaw_hold(safety, safety.cmd, pose)
                                    target = (
                                        tuple(round(v * remaining) for v in rollout_cmd)  # type: ignore[assignment]
                                        if remaining < 1.0
                                        else rollout_cmd
                                    )
                                    active_layer = "P2_ROLLOUT"
                                    mode = "EXPLORE_MOVE"
                                    allow_ramp = True
                                else:
                                    self.search_ctrl.report_explore_blocked(False, now=now)
                                    self.total_motion_ticks += 1
                                    target = self.tracker.compute(
                                        explore_traj,
                                        pose,
                                        apos_id=None,
                                    )
                                    factor = remaining * safety.speed_scale
                                    if factor < 1.0:
                                        target = tuple(round(v * factor) for v in target)  # type: ignore[assignment]
                                    active_layer = "P3_TRACKER"
                                    mode = "EXPLORE_MOVE"
                                    allow_ramp = True
                            else:
                                # P2: Single-Margin Swept-Footprint + Obstacle Memory + Rollout
                                safety = self.planner.evaluate(
                                    self.trajectory_odom,
                                    pose,
                                    grid,
                                    now,
                                    capture_pose=grid_capture_pose,
                                )
                                self._log_safety_eval(safety, now)

                                if safety.action == "BLOCKED":
                                    active_layer = "P2_BLOCKED"
                                    mode = "LOCAL_BLOCKED"
                                    target = ZERO
                                    allow_ramp = False
                                    if safety.timed_out:
                                        self.ramp.update(ZERO, now, False)
                                        self._emit_mode_change(mode)
                                        self.send_velocity(
                                            ZERO,
                                            now,
                                            target_axes=ZERO,
                                            active_layer=active_layer,
                                            mode=mode,
                                        )
                                        return safety.finish_reason or "LOCAL_PATH_BLOCKED"
                                elif safety.action == "ROLLOUT" and safety.cmd is not None:
                                    self.total_motion_ticks += 1
                                    self.rollout_ticks += 1
                                    if safety.avoid_side != 0:
                                        self.last_avoid_side = safety.avoid_side
                                        self.search_ctrl.record_avoid_side(safety.avoid_side)
                                    rollout_cmd = self._apply_diag_yaw_hold(safety, safety.cmd, pose)
                                    target = (
                                        tuple(round(v * remaining) for v in rollout_cmd)  # type: ignore[assignment]
                                        if remaining < 1.0
                                        else rollout_cmd
                                    )
                                    active_layer = "P2_ROLLOUT"
                                    mode = "LOCAL_AVOID"
                                    allow_ramp = True
                                else:
                                    # P3: Holonomic Mecanum Trajectory Tracker
                                    self.total_motion_ticks += 1
                                    target = self.tracker.compute(
                                        self.trajectory_odom,
                                        pose,
                                        apos_id=self.plan.apos_id,
                                    )
                                    factor = remaining * safety.speed_scale
                                    if factor < 1.0:
                                        target = tuple(round(v * factor) for v in target)  # type: ignore[assignment]
                                    mode = "FOLLOW_SLOWDOWN" if remaining < 1.0 else "FOLLOW"
                                    active_layer = "P3_TRACKER"
                                    allow_ramp = True

                    if active_layer != "P2_ROLLOUT":
                        self._diag_hold_yaw = None
                    if mode not in SEARCH_CLOCK_PAUSE_MODES:
                        self.search_ctrl.resume_clock(now=now)

                    # Final P1 hard gate + CommandRamp
                    target = self.stop_sup.gate_command(target)
                    if self.stop_sup.is_blocking_motion:
                        allow_ramp = False
                        bypass_ramp_terrain = False
                    if bypass_ramp_terrain and allow_ramp:
                        self.ramp.axes = (float(target[0]), 0.0, 0.0)
                        self.ramp.at = now
                        command: tuple[int, int, int] = (int(target[0]), 0, 0)
                    else:
                        command = self.ramp.update(target, now, allow_ramp)
                    command = self.stop_sup.gate_command(command)

                    self._emit_mode_change(mode)
                    self.send_velocity(
                        command,
                        now,
                        target_axes=target,
                        active_layer=active_layer,
                        mode=mode,
                    )
                    self._check_motion_stall_watchdog(command, pose, mode, now)

                time.sleep(0.012)
        except KeyboardInterrupt:
            self.planner.reset()
            self._emergency_zero(time.monotonic(), active_layer="P0_FAULT", mode="USER_STOP")
            raise


def _run_stream(
    ssh,
    geometry,
    identity,
    halt,
    *,
    client: LightNavClient | None = None,
    freespace: LocalFreeSpaceEstimator | None = None,
    projection: FloorProjection | None = None,
    enable_camera: bool | None = None,
    log_dir: Path | None = None,
    ready_timeout_s: float = 12.0,
    shutdown_timeout_s: float = 3.0,
    process_factory=None,
    loop_kwargs: dict | None = None,
) -> Path:
    if sys.platform == "win32" and not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = (
        "/home/admin123/mecanum_robot/.venv/bin/python -u "
        "/home/admin123/mecanum_robot/tests/motion_pi_velocity_v1.py "
        f"--circ-mm {geometry.circumference_mm} --arm-mm {geometry.arm_mm}"
    )
    folder = Path(log_dir) if log_dir is not None else (Path(__file__).resolve().parent / "logs")
    folder.mkdir(parents=True, exist_ok=True)
    logpath = folder / datetime.now(timezone.utc).strftime("velocity_%Y%m%d_%H%M%S_%f.jsonl")

    web_root = Path(__file__).resolve().parents[1]
    active_projection = projection or (
        freespace.projection
        if freespace is not None
        else load_floor_projection(
            web_root,
            half_length_m=getattr(geometry, "body_length_mm", 204) / 2000.0,
        )
    )
    should_start_camera = (
        enable_camera if enable_camera is not None else (process_factory is None)
    )

    session_started = time.monotonic()
    with logpath.open("w", encoding="utf-8", buffering=1) as log:
        inbox: SimpleQueue = SimpleQueue()
        if process_factory is not None:
            process = process_factory(ssh(args))
        else:
            process = subprocess.Popen(
                ssh(args),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
        thread = Thread(target=read_relay, args=(process.stdout, inbox), daemon=True)
        thread.start()

        owns_client = client is None
        active_client = client
        owns_freespace = freespace is None and should_start_camera
        active_freespace = freespace
        control: ControlLoop | None = None
        reason = "UNKNOWN"
        confirmed = False
        try:
            if active_client is None:
                active_client = create_lightnav_client(instruction=str(identity[2]))
                active_client.start()
            if owns_freespace:
                active_freespace = LocalFreeSpaceEstimator(active_projection)
                active_freespace.start()
            control = ControlLoop(
                process,
                inbox,
                active_client,
                geometry,
                identity,
                log,
                halt,
                freespace=active_freespace,
                projection=active_projection,
                ready_timeout_s=ready_timeout_s,
                **(loop_kwargs or {}),
            )
            print("VELOCITY_LOG," + str(logpath), flush=True)
            reason = control.run()
        except KeyboardInterrupt:
            reason = "USER_STOP"
        except Exception as exc:
            reason = str(exc)
            raise
        finally:
            if process.poll() is None:
                try:
                    process.stdin.write(b"STOP\n")
                    process.stdin.flush()
                except OSError:
                    pass
            try:
                process.stdin.close()
            except OSError:
                pass
            try:
                code = process.wait(timeout=shutdown_timeout_s)
                if code:
                    print("VELOCITY_PI_EXIT," + str(code), flush=True)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
                print("VELOCITY_STOP_UNCONFIRMED", flush=True)
            finally:
                if owns_freespace and active_freespace is not None:
                    active_freespace.close()
                if owns_client and active_client is not None:
                    active_client.close()
                thread.join(timeout=0.5)
                try:
                    process.stdout.close()
                except OSError:
                    pass
                tick = control.tick_count if control is not None else 0
                while not inbox.empty():
                    at, line = inbox.get_nowait()
                    log.write(
                        json.dumps({"at": at, "tick": tick, "event": "relay", "line": line}) + "\n"
                    )
                    if line == "STOPPED,QUIT":
                        confirmed = True
                if not confirmed:
                    print("VELOCITY_STOP_UNCONFIRMED", flush=True)
                log.write(
                    json.dumps(
                        {
                            "at": time.monotonic(),
                            "tick": tick,
                            "event": "session_end",
                            "reason": reason,
                            "stop_confirmed": confirmed,
                            "duration_s": round(time.monotonic() - session_started, 3),
                            "nonzero_cmds_after_stop": (
                                control.nonzero_cmds_after_stop if control is not None else 0
                            ),
                            "rollout_ratio": control.rollout_ratio if control is not None else 0.0,
                        }
                    )
                    + "\n"
                )

        if not confirmed:
            raise RuntimeError("VELOCITY_STOP_UNCONFIRMED")
        if reason in BLOCKED_TEXT:
            raise RuntimeError(reason + " · " + BLOCKED_TEXT[reason])
        if reason in ("PLAN_EXPIRED", "NO_FRESH_WAYPOINT"):
            raise RuntimeError(reason)
        print("FINISHED," + reason, flush=True)
    return logpath


def start_stream(ssh, geometry, identity, halt):
    """Start one bounded LightNav velocity session (Web UI / start.py entry point)."""
    _run_stream(ssh, geometry, identity, halt)
