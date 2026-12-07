"""Phase 2 automated unit & Group A (A1..A5) mock integration tests.

Note: These offline/mock tests verify PC core modules and protocol handling.
Real-robot acceptance (Group A on physical Pi/Hub) is executed separately on hardware.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import inspect
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from threading import Event, Lock, Thread
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "vla_web_oneclick"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pc.lightnav_client import (  # noqa: E402
    CONVENTION,
    HttpLegacyAdapter,
    LightNavPrediction,
    WebSocketLightNavAdapter,
    parse_http_state,
    parse_ws_response,
)
from pc.mecanum_tracker import (  # noqa: E402
    APOS_ROT_LEFT_ID,
    APOS_ROT_RIGHT_ID,
    CommandRamp,
    MecanumTracker,
    ZERO,
)
from pc.stop_supervisor import StopSupervisor, is_valid_opos_id  # noqa: E402
from pc.velocity_geometry import (  # noqa: E402
    DEFAULT_BODY_LENGTH_MM,
    DEFAULT_BODY_WIDTH_MM,
    DEFAULT_SAFETY_MARGIN_MM,
    Geometry,
    load_geometry,
    world_trajectory,
    world_waypoint,
)
from pc import velocity_stream  # noqa: E402


IDENTITY = ("sess_phase2", 1, "Go to the chair and stop.")


def make_http_state(
    now: float,
    *,
    job_id: str = "job_1",
    frame_seq: int = 10,
    capture_mono: float | None = None,
    stop: bool = False,
    visible: bool | None = True,
    opos_id: int | None = 648,
    apos_id: int | None = None,
    waypoints: list[list[float]] | None = None,
    identity: tuple[str, int, str] = IDENTITY,
    running: bool = True,
    predict_ms: float = 85.0,
) -> dict:
    """Build a valid 127.0.0.1:8785 /api/state JSON snapshot."""
    cap = now - 0.05 if capture_mono is None else capture_mono
    pts = [[0.25, 0.0, 0.0]] if waypoints is None else waypoints
    return {
        "session": identity[0],
        "generation": identity[1],
        "instruction": identity[2],
        "running": running,
        "state_mono": now,
        "camera_age_s": 0.04,
        "camera_error": None,
        "record_error": None,
        "last_result_error": None,
        "worker": {"state": "READY", "age_s": 0.1},
        "result": {
            "status": "ok",
            "stale": False,
            "discarded_from_live": False,
            "session": identity[0],
            "generation": identity[1],
            "instruction": identity[2],
            "job_id": job_id,
            "frame_seq": frame_seq,
            "observed_frame_seqs": [max(1, frame_seq - 1), frame_seq],
            "frame_received_mono": cap,
            "decoder_stop": bool(stop),
            "signals": {
                "stop": bool(stop),
                "visible": visible,
                "opos_id": opos_id,
                "apos_id": apos_id,
            },
            "convention": dict(CONVENTION),
            "waypoints": [] if stop else pts,
            "predict_ms": predict_ms,
        },
    }


class MockPiProcess:
    """In-process mock of Pi motion_pi_velocity_v1.py over real OS pipes."""

    def __init__(
        self,
        *,
        hub_build: str = velocity_stream.HUB_BUILD,
        odom_period_s: float = 0.02,
        confirm_stop: bool = True,
    ) -> None:
        self.hub_build = hub_build
        self.odom_period_s = odom_period_s
        self.confirm_stop = confirm_stop

        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        self.stdin = os.fdopen(in_w, "wb", buffering=0)
        self.stdout = os.fdopen(out_r, "rb", buffering=0)
        self._in_reader = os.fdopen(in_r, "rb", buffering=0)
        self._out_writer = os.fdopen(out_w, "wb", buffering=0)

        self._lock = Lock()
        self._done = Event()
        self._killed = False
        self.returncode: int | None = None
        self.pause_odom = False

        self.last_seq = 0
        self.ticks = [0, 0, 0, 0]
        self.raw_commands: list[tuple[float, str]] = []
        self.velocity_cmds: list[tuple[float, int, int, int, int]] = []
        self.saw_stop = False

        self._rx_thread = Thread(target=self._read_commands, daemon=True)
        self._tx_thread = Thread(target=self._emit_odom, daemon=True)
        self._emit_line(f"BRIDGE_READY,{velocity_stream.PROTOCOL}")
        self._emit_line(f"HUB_BUILD,{self.hub_build}")
        self._emit_line("ODOM,0,0,0,0,0")
        self._rx_thread.start()
        self._tx_thread.start()

    def _emit_line(self, line: str) -> None:
        with self._lock:
            if self._out_writer.closed:
                return
            try:
                self._out_writer.write((line + "\n").encode("ascii"))
                self._out_writer.flush()
            except OSError:
                pass

    def _emit_odom(self) -> None:
        while not self._done.is_set():
            if not self.pause_odom:
                with self._lock:
                    seq = self.last_seq
                    t = tuple(self.ticks)
                self._emit_line(f"ODOM,{seq},{t[0]},{t[1]},{t[2]},{t[3]}")
            self._done.wait(self.odom_period_s)

    def _read_commands(self) -> None:
        try:
            for raw in self._in_reader:
                now = time.monotonic()
                line = raw.decode("ascii", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self.raw_commands.append((now, line))
                if line.startswith("V,"):
                    parts = line.split(",")
                    seq, vx, vy, wz = (int(v) for v in parts[1:5])
                    with self._lock:
                        self.last_seq = seq
                        self.velocity_cmds.append((now, seq, vx, vy, wz))
                        # Simulate slight forward encoder motion when moving
                        delta = round(vx * 0.05)
                        self.ticks = [t + delta for t in self.ticks]
                    if not self.pause_odom:
                        with self._lock:
                            t = tuple(self.ticks)
                        self._emit_line(f"ODOM,{seq},{t[0]},{t[1]},{t[2]},{t[3]}")
                elif line == "STOP":
                    self.saw_stop = True
                    if self.confirm_stop:
                        self._emit_line("STOPPED,QUIT")
                    break
        finally:
            self._done.set()
            with self._lock:
                if not self._out_writer.closed:
                    try:
                        self._out_writer.close()
                    except OSError:
                        pass
            try:
                self._in_reader.close()
            except OSError:
                pass
            self.returncode = -9 if self._killed else 0

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout=timeout):
            raise velocity_stream.subprocess.TimeoutExpired(cmd="mock_pi", timeout=timeout or 0)
        self._rx_thread.join(timeout=0.5)
        self._tx_thread.join(timeout=0.5)
        return 0 if self.returncode is None else self.returncode

    def kill(self) -> None:
        self._killed = True
        self._done.set()
        with self._lock:
            if not self._out_writer.closed:
                try:
                    self._out_writer.close()
                except OSError:
                    pass
        self.returncode = -9


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestGeometryAndClients(unittest.TestCase):
    def test_load_geometry_backward_compat_3_keys(self) -> None:
        # Real robot_geometry.json now contains measured 6-key dimensions
        real_geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        self.assertEqual(real_geo.circumference_mm, 188)
        self.assertEqual(real_geo.arm_mm, 185)
        self.assertEqual(real_geo.body_width_mm, 233)
        self.assertEqual(real_geo.body_length_mm, 230)
        self.assertEqual(real_geo.safety_margin_mm, 35)
        self.assertFalse(real_geo.geometry_estimated)

        # Legacy 3-key file still falls back to conservative defaults with geometry_estimated=True
        with tempfile.TemporaryDirectory() as td:
            legacy_cfg = Path(td) / "robot_geometry_3key.json"
            legacy_cfg.write_text(
                json.dumps(
                    {
                        "wheel_circumference_mm": 188.496,
                        "wheelbase_mm": 155,
                        "track_width_mm": 215,
                    }
                ),
                encoding="utf-8",
            )
            geo = load_geometry(legacy_cfg)
            self.assertEqual(geo.circumference_mm, 188)
            self.assertEqual(geo.arm_mm, 185)
            self.assertEqual(geo.body_width_mm, DEFAULT_BODY_WIDTH_MM)
            self.assertEqual(geo.body_length_mm, DEFAULT_BODY_LENGTH_MM)
            self.assertEqual(geo.safety_margin_mm, DEFAULT_SAFETY_MARGIN_MM)
            self.assertTrue(geo.geometry_estimated)

    def test_load_geometry_full_6_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "robot_geometry.json"
            cfg.write_text(
                json.dumps(
                    {
                        "wheel_circumference_mm": 188.496,
                        "wheelbase_mm": 155,
                        "track_width_mm": 215,
                        "body_width_mm": 240,
                        "body_length_mm": 225,
                        "safety_margin_mm": 35,
                    }
                ),
                encoding="utf-8",
            )
            geo = load_geometry(cfg)
            self.assertFalse(geo.geometry_estimated)
            self.assertEqual(geo.body_width_mm, 240)
            self.assertEqual(geo.body_length_mm, 225)
            self.assertEqual(geo.safety_margin_mm, 35)

    def test_world_trajectory_chunk_projection(self) -> None:
        origin = (1.0, 2.0, math.pi / 2.0)
        chunk = [(0.1 * i, 0.02 * i, 0.05 * i) for i in range(1, 11)]
        projected = world_trajectory(origin, chunk)
        self.assertEqual(len(projected), 10)
        for wp, got in zip(chunk, projected):
            exp = world_waypoint(origin, wp)
            for a, b in zip(got, exp):
                self.assertAlmostEqual(a, b, places=9)
        # Forward +0.1 at yaw=pi/2 maps to +y in odom; left +0.02 maps to -x in odom.
        self.assertAlmostEqual(projected[0][0], 1.0 - 0.02, places=6)
        self.assertAlmostEqual(projected[0][1], 2.0 + 0.10, places=6)

    def test_http_parser_full_chunk_and_fallback(self) -> None:
        now = 100.0
        chunk_10 = [[0.08 * i, 0.01 * i, 0.02 * i] for i in range(1, 11)]
        pred_10 = parse_http_state(make_http_state(now, waypoints=chunk_10), now)
        self.assertIsNotNone(pred_10)
        assert pred_10 is not None
        self.assertEqual(len(pred_10.waypoints), 10)
        self.assertEqual(pred_10.source, "http_legacy")

        # Legacy 1-point server
        pred_1 = parse_http_state(make_http_state(now, waypoints=[[0.20, 0.0, 0.05]]), now)
        self.assertIsNotNone(pred_1)
        assert pred_1 is not None
        self.assertEqual(len(pred_1.waypoints), 1)

        # Corrupted tail falls back cleanly to waypoint[0]
        bad_tail = [[0.20, 0.0, 0.05], [5.0, 0.0, 0.0]]
        pred_fb = parse_http_state(make_http_state(now, waypoints=bad_tail), now)
        self.assertIsNotNone(pred_fb)
        assert pred_fb is not None
        self.assertEqual(len(pred_fb.waypoints), 1)
        self.assertEqual(pred_fb.waypoints[0], (0.20, 0.0, 0.05))

    def test_ws_adapter_protocol_and_parser(self) -> None:
        login = json.loads(WebSocketLightNavAdapter.build_login_message("pc_test"))
        self.assertEqual(login["action"], "login")
        self.assertEqual(login["data"]["clientId"], "pc_test")
        nxt = json.loads(WebSocketLightNavAdapter.build_next_message(7, b"\xff\xd8\xff", "go"))
        self.assertEqual(nxt["action"], "next")
        self.assertEqual(nxt["data"]["seq"], 7)

        ws_reply = {
            "action": "next",
            "data": {
                "rc": 0,
                "seq": 17,
                "actions": {"step": 5, "actions": [[0.1 * i, 0.0, 0.0] for i in range(1, 11)]},
                "latency_ms": 92.5,
                "stop": False,
                "visible": True,
                "pointing": {
                    "mode": "grid",
                    "frame_size": [640, 480],
                    "opos_px": [320.0, 240.0],
                    "opos_state": "point",
                    "apos_state": "rot_left",
                },
            },
        }
        pred = parse_ws_response(ws_reply, capture_mono=50.0, received_mono=50.1)
        self.assertIsNotNone(pred)
        assert pred is not None
        self.assertEqual(pred.source, "ws_lightnav")
        self.assertEqual(len(pred.waypoints), 10)
        self.assertEqual(pred.apos_id, APOS_ROT_LEFT_ID)
        self.assertTrue(is_valid_opos_id(pred.opos_id))


class TestGroupA1HandshakeAndShutdown(unittest.TestCase):
    def test_a1_start_stream_signature_and_no_legacy_imports(self) -> None:
        sig = inspect.signature(velocity_stream.start_stream)
        self.assertEqual(list(sig.parameters.keys()), ["ssh", "geometry", "identity", "halt"])
        self.assertTrue(velocity_stream.PC_BUILD.startswith("VLA_DEV_PHASE"))
        self.assertEqual(velocity_stream.PROTOCOL, "VLA_VELOCITY_V1")
        self.assertEqual(velocity_stream.HUB_BUILD, "R17_DIRECTIONAL_EXIT")
        src_text = (SRC_ROOT / "pc" / "velocity_stream.py").read_text(encoding="utf-8")
        for legacy in (
            "chair_vision",
            "jug_vision",
            "floor_objects",
            "obstacle_pass",
            "motion_policy",
            "goal_memory",
            "target_history",
        ):
            self.assertNotIn(legacy, src_text)

    def test_a1_handshake_20_cmds_shutdown_and_jsonl_schema(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        stop_flag = Event()

        def feeder() -> None:
            frame = 1
            while not stop_flag.is_set():
                now = time.monotonic()
                chunk = [[0.08 * i, 0.0, 0.0] for i in range(1, 11)]
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"job_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.03,
                        waypoints=chunk,
                    ),
                )
                frame += 1
                if len(mock_pi.velocity_cmds) >= 22:
                    # Trigger clean AI_STOP after >= 20 V commands
                    t_stop = time.monotonic()
                    client.set_snapshot_for_test(
                        t_stop,
                        make_http_state(
                            t_stop,
                            job_id="job_stop_final",
                            frame_seq=frame,
                            capture_mono=t_stop - 0.02,
                            stop=True,
                            visible=True,
                            opos_id=648,
                        ),
                    )
                    break
                time.sleep(0.03)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        buf = io.StringIO()
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(buf):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
                records = read_jsonl(logpath)
        finally:
            stop_flag.set()
            t_feed.join(timeout=1.0)

        out = buf.getvalue()
        self.assertIn("VELOCITY_LOG,", out)
        self.assertIn("PHASE,VELOCITY_STREAM", out)
        self.assertIn("STREAM_PLAN,", out)
        self.assertIn("MOTION_MODE,FOLLOW", out)
        self.assertIn("FINISHED,AI_STOP", out)

        # >= 20 V commands sent with monotonic seq, followed by STOP -> STOPPED,QUIT
        self.assertGreaterEqual(len(mock_pi.velocity_cmds), 20)
        seqs = [cmd[1] for cmd in mock_pi.velocity_cmds]
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
        self.assertTrue(mock_pi.saw_stop)

        # JSONL schema verification (Section 4.3)
        for rec in records:
            self.assertIn("at", rec)
            self.assertIn("tick", rec)
            self.assertIn("event", rec)
        by_event = {e: [r for r in records if r["event"] == e] for e in {r["event"] for r in records}}
        self.assertIn("session_start", by_event)
        self.assertIn("lightnav_pred", by_event)
        self.assertIn("safety_eval", by_event)
        self.assertIn("control_tick", by_event)
        self.assertIn("stop_decision", by_event)
        self.assertIn("session_end", by_event)

        start_rec = by_event["session_start"][0]
        self.assertEqual(start_rec["pc_build"], velocity_stream.PC_BUILD)
        self.assertEqual(start_rec["hub_build"], "R17_DIRECTIONAL_EXIT")
        self.assertEqual(start_rec["backend"], "http_legacy")
        self.assertFalse(start_rec["geometry"]["geometry_estimated"])

        end_rec = by_event["session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)


class TestGroupA2MecanumTracker(unittest.TestCase):
    def test_a2_k1_forward_strafe_and_ratio_saturation(self) -> None:
        tracker = MecanumTracker(horizon=5, dt_s=0.10)

        # Pure forward K=1
        vx, vy, wz = tracker.compute([(0.30, 0.0, 0.0)], (0.0, 0.0, 0.0))
        self.assertGreater(vx, 80)
        self.assertLessEqual(vx, 120)
        self.assertEqual(vy, 0)
        self.assertEqual(wz, 0)

        # Pure left strafe K=1: Phase 3.2 suppresses vy to 0 when |vx| < 0.04 m/s (anti-drag)
        vx, vy, wz = tracker.compute([(0.0, 0.20, 0.0)], (0.0, 0.0, 0.0))
        self.assertEqual(vx, 0)
        self.assertEqual(vy, 0)
        self.assertEqual(wz, 0)

        # Gentle diagonal K=1 (|vx| >= 0.04, |wz| <= 0.15) allows light vy <= 40 mm/s
        vx, vy, wz = tracker.compute([(0.20, 0.10, 0.0)], (0.0, 0.0, 0.0))
        self.assertGreaterEqual(vx, 40)
        self.assertGreater(vy, 0)
        self.assertLessEqual(vy, 40)
        self.assertEqual(wz, 0)

        # Diagonal saturation preserves vx:vy ratio and respects vy_max=0.04 & norm <= 0.12 m/s
        svx, svy, swz = tracker.saturate(0.30, 0.15, 0.25)
        self.assertLessEqual(math.hypot(svx, svy), 0.12 + 1e-9)
        self.assertAlmostEqual(svx / svy, 2.0, places=6)
        self.assertAlmostEqual(abs(svy), 0.04, places=6)
        self.assertLessEqual(abs(swz), 0.35 + 1e-9)

    def test_a2_k10_curved_trajectory_fast_and_smooth(self) -> None:
        tracker = MecanumTracker(horizon=5, dt_s=0.10)
        ramp = CommandRamp()

        # Curved 10-point chunk turning gently left
        chunk_body = [
            (0.06 * i, 0.012 * i * i / 10.0, 0.06 * i) for i in range(1, 11)
        ]
        traj_odom = world_trajectory((0.0, 0.0, 0.0), chunk_body)

        pose = [0.0, 0.0, 0.0]
        now = 1.0
        dt = 0.08
        prev_cmd = ZERO
        max_solve_ms = 0.0
        for _ in range(15):
            t0 = time.perf_counter()
            target = tracker.compute(traj_odom, tuple(pose))
            max_solve_ms = max(max_solve_ms, (time.perf_counter() - t0) * 1000.0)

            cmd = ramp.update(target, now, True)
            now += dt

            # Hardware bounds check
            self.assertGreaterEqual(cmd[0], -60)
            self.assertLessEqual(cmd[0], 120)
            self.assertLessEqual(abs(cmd[1]), 80)
            self.assertLessEqual(math.hypot(cmd[0], cmd[1]), 121.5)
            self.assertLessEqual(abs(cmd[2]), 500)

            # Smoothness check (CommandRamp accel limit)
            dv = math.hypot(cmd[0] - prev_cmd[0], cmd[1] - prev_cmd[1])
            dw = abs(cmd[2] - prev_cmd[2])
            self.assertLessEqual(dv, CommandRamp.DRIVE_ACCEL * dt + 2.0)
            self.assertLessEqual(dw, CommandRamp.YAW_ACCEL * dt + 2.0)
            prev_cmd = cmd

            # Advance kinematic pose
            vx, vy, wz = cmd[0] / 1000.0, cmd[1] / 1000.0, cmd[2] / 1000.0
            c, s = math.cos(pose[2]), math.sin(pose[2])
            pose[0] += dt * (vx * c - vy * s)
            pose[1] += dt * (vx * s + vy * c)
            pose[2] += dt * wz

        # Made clear forward & CCW progress tracking the curve heading (~1 rad/m) under 5 ms/solve
        self.assertGreater(pose[0], 0.08)
        self.assertGreater(pose[2], 0.10)
        self.assertLess(abs(pose[2] - pose[0]), 0.03)
        self.assertLess(max_solve_ms, 5.0)

    def test_a2_apos_1297_1298_gentle_turn_when_waypoint_near_zero(self) -> None:
        tracker = MecanumTracker(horizon=5, dt_s=0.10)
        pose = (0.0, 0.0, 0.0)
        near_zero_traj = [(0.005, 0.0, 0.01)]

        # Target behind -> rotate left (1297) or right (1298)
        left_cmd = tracker.compute(near_zero_traj, pose, apos_id=APOS_ROT_LEFT_ID)
        self.assertEqual(left_cmd[:2], (0, 0))
        self.assertGreater(left_cmd[2], 0)
        self.assertLessEqual(left_cmd[2], 500)

        right_cmd = tracker.compute(near_zero_traj, pose, apos_id=APOS_ROT_RIGHT_ID)
        self.assertEqual(right_cmd[:2], (0, 0))
        self.assertLess(right_cmd[2], 0)
        self.assertGreaterEqual(right_cmd[2], -500)

        # When waypoint is non-trivial forward, apos_id does not override forward motion
        fwd_cmd = tracker.compute([(0.25, 0.0, 0.0)], pose, apos_id=APOS_ROT_LEFT_ID)
        self.assertGreater(fwd_cmd[0], 80)


class TestGroupA3StopTerminalLatch(unittest.TestCase):
    def test_a3_supervisor_terminal_latch_never_releases(self) -> None:
        sup = StopSupervisor()
        valid_stop = LightNavPrediction(
            source="http_legacy",
            job_id="j_stop",
            frame_seq=20,
            capture_mono=10.0,
            received_mono=10.05,
            stop=True,
            visible=True,
            opos_id=648,
            apos_id=1299,
            waypoints=(),
        )
        d1 = sup.on_prediction(valid_stop, now=10.05)
        self.assertEqual(d1.state, "LATCHED_AI_STOP")
        self.assertTrue(d1.terminal)
        self.assertTrue(d1.hold_zero)
        self.assertEqual(d1.finish_reason, "AI_STOP")

        # Even if a fresh non-STOP arrives later, terminal latch MUST hold forever
        later_move = LightNavPrediction(
            source="http_legacy",
            job_id="j_after",
            frame_seq=21,
            capture_mono=12.0,
            received_mono=12.05,
            stop=False,
            visible=True,
            opos_id=648,
            apos_id=None,
            waypoints=((0.25, 0.0, 0.0),),
        )
        d2 = sup.on_prediction(later_move, now=12.05)
        self.assertEqual(d2.state, "LATCHED_AI_STOP")
        self.assertTrue(d2.terminal)
        self.assertTrue(d2.hold_zero)
        self.assertEqual(sup.gate_command((120, 40, 200)), ZERO)

    def test_a3_end_to_end_immediate_zero_and_zero_nonzero_after_stop(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        stop_injected_at: list[float] = []
        done_flag = Event()

        def feeder() -> None:
            frame = 1
            while not done_flag.is_set():
                now = time.monotonic()
                # Drive non-zero for a few commands first
                nonzero_seen = any(
                    (vx, vy, wz) != ZERO for _, _, vx, vy, wz in mock_pi.velocity_cmds
                )
                if not nonzero_seen or len(mock_pi.velocity_cmds) < 6:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"move_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.03,
                            waypoints=[[0.30, 0.0, 0.0]],
                        ),
                    )
                else:
                    stop_injected_at.append(now)
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="valid_stop_1",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=True,
                            visible=True,
                            opos_id=500,
                            apos_id=1299,
                        ),
                    )
                    break
                frame += 1
                time.sleep(0.025)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.03},
                )
                records = read_jsonl(logpath)
        finally:
            done_flag.set()
            t_feed.join(timeout=1.0)

        self.assertTrue(stop_injected_at)
        t_stop = stop_injected_at[0]

        # Confirm robot moved before STOP, then cut to ZERO immediately within 80 ms
        self.assertTrue(any((vx, vy, wz) != ZERO for _, _, vx, vy, wz in mock_pi.velocity_cmds))
        last_cmd = mock_pi.velocity_cmds[-1]
        self.assertEqual(last_cmd[2:5], ZERO)
        self.assertLessEqual(last_cmd[0] - t_stop, 0.08)

        # Verify zero non-zero commands after stop_decision in log
        stop_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "LATCHED_AI_STOP"
        )
        post_stop_ticks = [
            r for r in records[stop_idx:] if r["event"] == "control_tick"
        ]
        self.assertTrue(post_stop_ticks)
        for tick in post_stop_ticks:
            self.assertEqual(tick["cmd_sent"], [0, 0, 0])
            self.assertEqual(tick["active_layer"], "P1_STOP")

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)


class TestGroupA4AmbiguousStopHoldAndResume(unittest.TestCase):
    def test_a4_supervisor_hold_rejects_stale_and_resumes_fresh_and_timeout(self) -> None:
        sup = StopSupervisor(unverified_timeout_s=8.0)

        # Ambiguous STOP: visible=False
        ambig = LightNavPrediction(
            source="http_legacy",
            job_id="j_ambig",
            frame_seq=10,
            capture_mono=10.0,
            received_mono=10.05,
            stop=True,
            visible=False,
            opos_id=None,
            apos_id=1299,
            waypoints=(),
        )
        d1 = sup.on_prediction(ambig, now=10.10)
        self.assertEqual(d1.state, "HOLD_UNVERIFIED")
        self.assertTrue(d1.hold_zero)
        self.assertFalse(d1.terminal)
        self.assertEqual(d1.mode, "STOP_UNVERIFIED")

        # Stale non-STOP (capture_mono <= held_stop_at=10.10) MUST NOT resume
        stale_move = LightNavPrediction(
            source="http_legacy",
            job_id="j_stale",
            frame_seq=11,
            capture_mono=10.08,
            received_mono=10.15,
            stop=False,
            visible=True,
            opos_id=600,
            apos_id=None,
            waypoints=((0.20, 0.0, 0.0),),
        )
        d2 = sup.on_prediction(stale_move, now=10.15)
        self.assertEqual(d2.state, "HOLD_UNVERIFIED")
        self.assertTrue(d2.hold_zero)

        # Fresh non-STOP (capture_mono > held_stop_at=10.10) DOES clear hold
        fresh_move = LightNavPrediction(
            source="http_legacy",
            job_id="j_fresh",
            frame_seq=12,
            capture_mono=10.25,
            received_mono=10.30,
            stop=False,
            visible=True,
            opos_id=600,
            apos_id=None,
            waypoints=((0.20, 0.0, 0.0),),
        )
        d3 = sup.on_prediction(fresh_move, now=10.30)
        self.assertEqual(d3.state, "CLEARED")
        self.assertFalse(d3.hold_zero)
        self.assertTrue(d3.changed)

        # Timeout test: ambiguous STOP (opos_id=0) held for >= 8.0s -> TARGET_STOP_NOT_VERIFIED
        ambig2 = LightNavPrediction(
            source="http_legacy",
            job_id="j_ambig2",
            frame_seq=13,
            capture_mono=20.0,
            received_mono=20.05,
            stop=True,
            visible=True,
            opos_id=0,
            apos_id=1299,
            waypoints=(),
        )
        sup.on_prediction(ambig2, now=20.10)
        t_mid = sup.tick(now=25.0)
        self.assertFalse(t_mid.terminal)
        self.assertTrue(t_mid.hold_zero)
        t_end = sup.tick(now=28.15)
        self.assertTrue(t_end.terminal)
        self.assertEqual(t_end.finish_reason, "TARGET_STOP_NOT_VERIFIED")

    def test_a4_end_to_end_hold_zero_no_bypass_and_resume(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        done_flag = Event()

        def feeder() -> None:
            # Stage 1: Move forward
            frame = 1
            for _ in range(8):
                now = time.monotonic()
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"m1_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                frame += 1
                time.sleep(0.025)

            # Stage 2: Ambiguous STOP (visible=False)
            t_hold = time.monotonic()
            client.set_snapshot_for_test(
                t_hold,
                make_http_state(
                    t_hold,
                    job_id="ambig_stop",
                    frame_seq=frame,
                    capture_mono=t_hold - 0.02,
                    stop=True,
                    visible=False,
                    opos_id=None,
                    apos_id=1299,
                ),
            )
            frame += 1
            time.sleep(0.10)

            # Stage 3: Stale non-STOP captured BEFORE t_hold -> must remain held at ZERO
            now = time.monotonic()
            client.set_snapshot_for_test(
                now,
                make_http_state(
                    now,
                    job_id="stale_nonstop",
                    frame_seq=frame,
                    capture_mono=t_hold - 0.01,
                    waypoints=[[0.25, 0.0, 0.0]],
                ),
            )
            frame += 1
            time.sleep(0.12)

            # Stage 4: Fresh non-STOP captured strictly AFTER hold -> resumes FOLLOW
            for _ in range(8):
                now = time.monotonic()
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"resume_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                frame += 1
                time.sleep(0.025)

            # Stage 5: Valid STOP to finish cleanly
            now = time.monotonic()
            client.set_snapshot_for_test(
                now,
                make_http_state(
                    now,
                    job_id="final_valid_stop",
                    frame_seq=frame,
                    capture_mono=now - 0.02,
                    stop=True,
                    visible=True,
                    opos_id=648,
                    apos_id=1299,
                ),
            )

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
                records = read_jsonl(logpath)
        finally:
            done_flag.set()
            t_feed.join(timeout=1.0)

        stop_states = [r["state"] for r in records if r["event"] == "stop_decision"]
        self.assertEqual(stop_states, ["HOLD_UNVERIFIED", "CLEARED", "LATCHED_AI_STOP"])

        # During HOLD_UNVERIFIED..CLEARED, every control_tick MUST be ZERO with no bypass/look/search
        hold_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "HOLD_UNVERIFIED"
        )
        clear_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "CLEARED"
        )
        held_ticks = [r for r in records[hold_idx:clear_idx] if r["event"] == "control_tick"]
        self.assertGreaterEqual(len(held_ticks), 2)
        for tick in held_ticks:
            self.assertEqual(tick["cmd_sent"], [0, 0, 0])
            self.assertEqual(tick["mode"], "STOP_UNVERIFIED")
            self.assertEqual(tick["active_layer"], "P1_STOP")

        # After CLEARED and before LATCHED_AI_STOP, robot resumed FOLLOW with non-zero velocity
        latch_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "LATCHED_AI_STOP"
        )
        resumed_ticks = [r for r in records[clear_idx:latch_idx] if r["event"] == "control_tick"]
        self.assertTrue(any(t["mode"] == "FOLLOW" and t["cmd_sent"] != [0, 0, 0] for t in resumed_ticks))

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)


class TestGroupA5P0SafetyAndFaults(unittest.TestCase):
    def test_a5_user_estop_halt_cuts_zero_immediately(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        trigger_halt = Event()
        done_flag = Event()

        def halt() -> None:
            if trigger_halt.is_set():
                raise KeyboardInterrupt("WEB_STOP")

        def feeder() -> None:
            frame = 1
            while not done_flag.is_set():
                now = time.monotonic()
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"e_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        waypoints=[[0.30, 0.0, 0.0]],
                    ),
                )
                if any((vx, vy, wz) != ZERO for _, _, vx, vy, wz in mock_pi.velocity_cmds):
                    trigger_halt.set()
                    break
                frame += 1
                time.sleep(0.02)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    halt,
                    client=client,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
                records = read_jsonl(logpath)
        finally:
            done_flag.set()
            t_feed.join(timeout=1.0)

        # Last velocity command before STOP is immediate ZERO (bypass ramp)
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)
        self.assertTrue(mock_pi.saw_stop)
        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "USER_STOP")
        self.assertTrue(end_rec["stop_confirmed"])
        ticks = [r for r in records if r["event"] == "control_tick"]
        self.assertEqual(ticks[-1]["active_layer"], "P0_FAULT")
        self.assertEqual(ticks[-1]["cmd_sent"], [0, 0, 0])

    def test_a5_ai_state_timeout_and_clean_shutdown(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        def feeder() -> None:
            frame = 1
            for _ in range(5):
                now = time.monotonic()
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"t_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                frame += 1
                time.sleep(0.025)
            # Simulate 8785 server crash / disconnect
            client.set_snapshot_for_test(time.monotonic(), None)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError) as ctx:
                velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
            logfiles = list(Path(td).glob("velocity_*.jsonl"))
            self.assertEqual(len(logfiles), 1)
            records = read_jsonl(logfiles[0])

        t_feed.join(timeout=1.0)
        self.assertEqual(str(ctx.exception), "AI_STATE_TIMEOUT")
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)
        self.assertTrue(mock_pi.saw_stop)
        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STATE_TIMEOUT")
        self.assertTrue(end_rec["stop_confirmed"])

    def test_a5_odom_link_lost_cuts_zero_and_exits(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_pi = MockPiProcess(odom_period_s=0.015)

        done_flag = Event()

        def feeder() -> None:
            frame = 1
            paused = False
            while not done_flag.is_set():
                now = time.monotonic()
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"l_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                if not paused and len(mock_pi.velocity_cmds) >= 4:
                    mock_pi.pause_odom = True
                    paused = True
                frame += 1
                time.sleep(0.025)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()

        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as ctx:
                    velocity_stream._run_stream(
                        lambda cmd: ["mock", cmd],
                        geo,
                        IDENTITY,
                        lambda: None,
                        client=client,
                        log_dir=Path(td),
                        ready_timeout_s=3.0,
                        shutdown_timeout_s=2.0,
                        process_factory=lambda _cmd: mock_pi,
                        loop_kwargs={
                            "period_s": 0.025,
                            "odom_hold_s": 0.12,
                            "ack_hold_s": 0.14,
                            "link_lost_s": 0.30,
                        },
                    )
                logfiles = list(Path(td).glob("velocity_*.jsonl"))
                records = read_jsonl(logfiles[0])
        finally:
            done_flag.set()
            t_feed.join(timeout=1.0)

        self.assertEqual(str(ctx.exception), "HUB_FEEDBACK_LOST")
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)
        self.assertTrue(mock_pi.saw_stop)
        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "HUB_FEEDBACK_LOST")
        self.assertTrue(end_rec["stop_confirmed"])

    def test_a5_task_changed_and_ai_paused(self) -> None:
        for expected_reason, mutator in (
            (
                "TASK_CHANGED",
                lambda now: make_http_state(
                    now,
                    job_id="changed",
                    frame_seq=99,
                    identity=("sess_other", 2, "Go to the table."),
                ),
            ),
            (
                "AI_PAUSED",
                lambda now: make_http_state(
                    now,
                    job_id="paused",
                    frame_seq=99,
                    running=False,
                ),
            ),
        ):
            with self.subTest(reason=expected_reason):
                geo = load_geometry(SRC_ROOT / "robot_geometry.json")
                client = HttpLegacyAdapter(auto_start=False)
                mock_pi = MockPiProcess(odom_period_s=0.015)

                def feeder(fn=mutator) -> None:
                    for i in range(1, 5):
                        now = time.monotonic()
                        client.set_snapshot_for_test(
                            now,
                            make_http_state(
                                now,
                                job_id=f"ok_{i}",
                                frame_seq=i,
                                capture_mono=now - 0.02,
                                waypoints=[[0.25, 0.0, 0.0]],
                            ),
                        )
                        time.sleep(0.025)
                    now = time.monotonic()
                    client.set_snapshot_for_test(now, fn(now))

                t_feed = Thread(target=feeder, daemon=True)
                t_feed.start()

                buf = io.StringIO()
                with tempfile.TemporaryDirectory() as td, redirect_stdout(buf):
                    logpath = velocity_stream._run_stream(
                        lambda cmd: ["mock", cmd],
                        geo,
                        IDENTITY,
                        lambda: None,
                        client=client,
                        log_dir=Path(td),
                        ready_timeout_s=3.0,
                        shutdown_timeout_s=2.0,
                        process_factory=lambda _cmd: mock_pi,
                        loop_kwargs={"period_s": 0.025},
                    )
                    records = read_jsonl(logpath)
                t_feed.join(timeout=1.0)

                self.assertIn(f"FINISHED,{expected_reason}", buf.getvalue())
                self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)
                end_rec = [r for r in records if r["event"] == "session_end"][-1]
                self.assertEqual(end_rec["reason"], expected_reason)
                self.assertTrue(end_rec["stop_confirmed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
