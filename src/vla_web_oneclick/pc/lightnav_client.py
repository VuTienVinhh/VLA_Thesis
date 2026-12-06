"""LightNav client adapters (HTTP legacy 8785 and WebSocket lightnav-serve)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import http.client
import json
import math
import os
from threading import Event, Lock, Thread
import time
from typing import Any, Callable

STATE_POLL_S = 0.05
HTTP_TIMEOUT_S = 0.25
MAX_STATE_AGE_S = 0.30
MAX_PLAN_AGE_S = 1.65
MAX_CAMERA_AGE_S = 0.50
MAX_WORKER_AGE_S = 3.0
MAX_CHUNK_LEN = 10
MAX_STEP_M = 0.50

CONVENTION = {
    "columns": ["forward_m", "left_m", "yaw_rad"],
    "units": ["m", "m", "rad"],
    "frame": "robot_at_last_observation",
    "representation": "ego_absolute",
    "positive_yaw": "counterclockwise_left",
    "origin_in_rows": False,
}


@dataclass(frozen=True)
class LightNavPrediction:
    """Normalized prediction returned by any LightNav backend adapter."""

    source: str                                        # "http_legacy" | "ws_lightnav"
    job_id: str
    frame_seq: int
    capture_mono: float                                # PC monotonic timestamp when image was captured
    received_mono: float                               # PC monotonic timestamp when prediction arrived
    stop: bool                                         # True if stop / decoder_stop / apos_id == 1299
    visible: bool | None                               # From signals.visible or WS top-level visible
    opos_id: int | None                                # 1..1296 when valid, 0/None when not visible
    apos_id: int | None                                # 1297=rot_left, 1298=rot_right, 1299=stop
    waypoints: tuple[tuple[float, float, float], ...]  # [(fwd_m, left_m, yaw_rad), ...], len 0..10
    predict_ms: float | None = None
    pointing_px: tuple[float, float] | None = None


@dataclass(frozen=True)
class HealthStatus:
    """Health and session-match evaluation returned by LightNavClient.poll_health."""

    ok: bool
    fatal: bool = False
    waiting: bool = False
    reason: str | None = None


def is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _valid_waypoint_row(row: Any) -> tuple[float, float, float] | None:
    if not isinstance(row, (list, tuple)) or len(row) != 3:
        return None
    if any(not is_finite_number(v) for v in row):
        return None
    x, y, yaw = float(row[0]), float(row[1]), float(row[2])
    if abs(yaw) > math.pi:
        return None
    return (x, y, yaw)


def parse_waypoint_chunk(raw_points: Any) -> tuple[tuple[float, float, float], ...] | None:
    """Validate H=1..10 cumulative ego waypoints; fall back to waypoint[0] if tail is malformed."""
    if not isinstance(raw_points, (list, tuple)) or not raw_points:
        return None
    first = _valid_waypoint_row(raw_points[0])
    if first is None or math.hypot(first[0], first[1]) > MAX_STEP_M:
        return None
    parsed: list[tuple[float, float, float]] = [first]
    for raw in raw_points[1:MAX_CHUNK_LEN]:
        pt = _valid_waypoint_row(raw)
        if pt is None:
            return (first,)
        prev = parsed[-1]
        if math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > MAX_STEP_M:
            return (first,)
        parsed.append(pt)
    return tuple(parsed)


def parse_http_state(
    state: dict[str, Any],
    received_mono: float,
    *,
    max_plan_age_s: float = MAX_PLAN_AGE_S,
) -> LightNavPrediction | None:
    """Parse and strictly validate a /api/state JSON payload from the legacy 8785 server."""
    if not isinstance(state, dict):
        return None
    result = state.get("result") or {}
    if not isinstance(result, dict):
        return None
    if (
        result.get("status") != "ok"
        or result.get("stale") is not False
        or result.get("discarded_from_live") is not False
    ):
        return None
    if (result.get("session"), result.get("generation"), result.get("instruction")) != (
        state.get("session"),
        state.get("generation"),
        state.get("instruction"),
    ):
        return None
    observed = result.get("observed_frame_seqs")
    frame_seq = result.get("frame_seq")
    job_id = result.get("job_id")
    if (
        not isinstance(observed, list)
        or not observed
        or any(type(seq) is not int for seq in observed)
        or observed != sorted(observed)
        or observed[-1] != frame_seq
        or not job_id
    ):
        return None
    at = result.get("frame_received_mono")
    state_now = state.get("state_mono")
    if not is_finite_number(at) or not is_finite_number(state_now):
        return None
    if not 0.0 <= float(state_now) - float(at) <= max_plan_age_s:
        return None

    signals = result.get("signals") or {}
    if not isinstance(signals, dict):
        signals = {}
    apos_id = signals.get("apos_id") if type(signals.get("apos_id")) is int else None
    opos_id = signals.get("opos_id") if type(signals.get("opos_id")) is int else None
    visible = signals.get("visible") if type(signals.get("visible")) is bool else None
    predict_ms = float(result["predict_ms"]) if is_finite_number(result.get("predict_ms")) else None

    stop = (
        result.get("decoder_stop") is True
        or signals.get("stop") is True
        or apos_id == 1299
    )

    pointing_px: tuple[float, float] | None = None
    if opos_id is not None and 1 <= opos_id <= 1296:
        row, col = divmod(opos_id - 1, 48)
        pointing_px = ((col + 0.5) / 48.0, (row + 0.5) / 27.0)

    if stop:
        return LightNavPrediction(
            source="http_legacy",
            job_id=str(job_id),
            frame_seq=int(frame_seq),
            capture_mono=float(at),
            received_mono=float(received_mono),
            stop=True,
            visible=visible,
            opos_id=opos_id,
            apos_id=apos_id,
            waypoints=(),
            predict_ms=predict_ms,
            pointing_px=pointing_px,
        )

    if result.get("decoder_stop") is not False or signals.get("stop") is not False:
        return None
    convention = result.get("convention") or {}
    if not isinstance(convention, dict) or any(
        convention.get(key) != value for key, value in CONVENTION.items()
    ):
        return None

    waypoints = parse_waypoint_chunk(result.get("waypoints"))
    if waypoints is None:
        return None

    return LightNavPrediction(
        source="http_legacy",
        job_id=str(job_id),
        frame_seq=int(frame_seq),
        capture_mono=float(at),
        received_mono=float(received_mono),
        stop=False,
        visible=visible,
        opos_id=opos_id,
        apos_id=apos_id,
        waypoints=waypoints,
        predict_ms=predict_ms,
        pointing_px=pointing_px,
    )


def evaluate_http_health(
    snapshot: tuple[float, dict[str, Any]] | None,
    now: float,
    identity: tuple[Any, Any, Any],
    *,
    started_at: float,
    started_plan: bool,
    max_state_age_s: float = MAX_STATE_AGE_S,
) -> HealthStatus:
    """Validate freshness, session identity, camera/worker readiness, and clock alignment."""
    if snapshot is None or now - snapshot[0] > max_state_age_s:
        if now - started_at >= max_state_age_s or started_plan:
            return HealthStatus(ok=False, fatal=True, reason="AI_STATE_TIMEOUT")
        return HealthStatus(ok=False, fatal=False, waiting=True, reason="WAITING_AI_STATE")

    received_at, state = snapshot
    if (state.get("session"), state.get("generation"), state.get("instruction")) != identity:
        return HealthStatus(ok=False, fatal=False, reason="TASK_CHANGED")
    if state.get("running") is not True:
        return HealthStatus(ok=False, fatal=False, reason="AI_PAUSED")

    frame_age = state.get("camera_age_s")
    worker = state.get("worker") or {}
    worker_age = worker.get("age_s")
    if (
        any(state.get(k) for k in ("camera_error", "record_error", "last_result_error"))
        or not is_finite_number(frame_age)
        or not 0.0 <= float(frame_age) <= MAX_CAMERA_AGE_S
        or worker.get("state") != "READY"
        or not is_finite_number(worker_age)
        or not 0.0 <= float(worker_age) <= MAX_WORKER_AGE_S
    ):
        return HealthStatus(ok=False, fatal=True, reason="CAMERA_OR_LIGHTNAV_NOT_READY")

    clock = state.get("state_mono")
    if not is_finite_number(clock) or not -0.02 <= received_at - float(clock) <= 0.25:
        return HealthStatus(ok=False, fatal=True, reason="LIGHTNAV_CLOCK_MISMATCH")

    return HealthStatus(ok=True)


class LightNavClient(ABC):
    """Abstract interface separating LightNav transport from the control loop."""

    source: str = "unknown"

    @abstractmethod
    def start(self) -> None:
        """Start background networking without blocking the control loop."""

    @abstractmethod
    def close(self) -> None:
        """Stop background networking and release sockets."""

    @abstractmethod
    def poll_health(
        self,
        now: float,
        identity: tuple[Any, Any, Any],
        *,
        started_at: float = 0.0,
        started_plan: bool = False,
    ) -> HealthStatus:
        """Check backend health, clock alignment, and session/task identity."""

    @abstractmethod
    def latest_prediction(self) -> LightNavPrediction | None:
        """Return the newest valid LightNavPrediction, or None if none is available."""


class HttpLegacyAdapter(LightNavClient):
    """Polls 127.0.0.1:8785/api/state in a background thread at 20 Hz."""

    source = "http_legacy"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8785,
        path: str = "/api/state",
        *,
        poll_s: float = STATE_POLL_S,
        timeout_s: float = HTTP_TIMEOUT_S,
        auto_start: bool = False,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.poll_s = float(poll_s)
        self.timeout_s = float(timeout_s)
        self._lock = Lock()
        self._newest: tuple[float, dict[str, Any]] | None = None
        self._closed = Event()
        self._thread: Thread | None = None
        if auto_start:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._closed.clear()
        self._thread = Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        try:
            while not self._closed.is_set():
                try:
                    connection.request("GET", self.path, headers={"Cache-Control": "no-cache"})
                    response = connection.getresponse()
                    data = response.read()
                    if response.status != 200:
                        raise ValueError(f"AI_HTTP_{response.status}")
                    snapshot = (time.monotonic(), json.loads(data))
                    with self._lock:
                        self._newest = snapshot
                except (OSError, ValueError, http.client.HTTPException):
                    with self._lock:
                        self._newest = None
                    connection.close()
                self._closed.wait(self.poll_s)
        finally:
            connection.close()

    def close(self) -> None:
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def set_snapshot_for_test(self, received_mono: float, state: dict[str, Any] | None) -> None:
        """Inject a state snapshot directly for offline unit testing."""
        with self._lock:
            self._newest = None if state is None else (float(received_mono), state)

    def poll_health(
        self,
        now: float,
        identity: tuple[Any, Any, Any],
        *,
        started_at: float = 0.0,
        started_plan: bool = False,
    ) -> HealthStatus:
        with self._lock:
            snapshot = self._newest
        return evaluate_http_health(
            snapshot,
            now,
            identity,
            started_at=started_at,
            started_plan=started_plan,
        )

    def latest_prediction(self) -> LightNavPrediction | None:
        with self._lock:
            snapshot = self._newest
        if snapshot is None:
            return None
        received_mono, state = snapshot
        return parse_http_state(state, received_mono)


def _opos_id_from_pointing(pointing: dict[str, Any]) -> tuple[int | None, tuple[float, float] | None]:
    """Extract normalized pointing_px and 48x27 grid opos_id from lightnav-serve pointing payload."""
    if not isinstance(pointing, dict):
        return None, None
    opos_px = pointing.get("opos_px")
    frame_size = pointing.get("frame_size")
    pointing_px: tuple[float, float] | None = None
    opos_id: int | None = None
    if (
        isinstance(opos_px, (list, tuple))
        and len(opos_px) == 2
        and all(is_finite_number(v) for v in opos_px)
    ):
        u, v = float(opos_px[0]), float(opos_px[1])
        pointing_px = (u, v)
        if (
            pointing.get("opos_state") == "point"
            and isinstance(frame_size, (list, tuple))
            and len(frame_size) == 2
            and all(is_finite_number(v) and float(v) > 0 for v in frame_size)
        ):
            fw, fh = float(frame_size[0]), float(frame_size[1])
            col = min(47, max(0, int((u / fw) * 48)))
            row = min(26, max(0, int((v / fh) * 27)))
            opos_id = row * 48 + col + 1
    return opos_id, pointing_px


def parse_ws_response(
    payload: dict[str, Any],
    *,
    capture_mono: float,
    received_mono: float,
    session_tag: str = "ws",
) -> LightNavPrediction | None:
    """Parse a 'next' response message following ref/LightNav-0/docs/PROTOCOL.md."""
    if not isinstance(payload, dict) or payload.get("action") != "next":
        return None
    data = payload.get("data")
    if not isinstance(data, dict) or data.get("rc") != 0:
        return None
    if "actions" not in data:
        # Buffer-only acknowledgement (empty instruction).
        return None

    seq = data.get("seq")
    if type(seq) is not int:
        return None

    pointing = data.get("pointing") or {}
    apos_state = pointing.get("apos_state") if isinstance(pointing, dict) else None
    apos_map = {"rot_left": 1297, "rot_right": 1298, "stop": 1299}
    apos_id = apos_map.get(apos_state)
    opos_id, pointing_px = _opos_id_from_pointing(pointing)

    visible = data.get("visible") if type(data.get("visible")) is bool else None
    stop = data.get("stop") is True or apos_id == 1299
    predict_ms = float(data["latency_ms"]) if is_finite_number(data.get("latency_ms")) else None
    job_id = f"{session_tag}:{seq}"

    if stop:
        return LightNavPrediction(
            source="ws_lightnav",
            job_id=job_id,
            frame_seq=seq,
            capture_mono=float(capture_mono),
            received_mono=float(received_mono),
            stop=True,
            visible=visible,
            opos_id=opos_id,
            apos_id=apos_id,
            waypoints=(),
            predict_ms=predict_ms,
            pointing_px=pointing_px,
        )

    actions_obj = data.get("actions") or {}
    raw_actions = actions_obj.get("actions") if isinstance(actions_obj, dict) else None
    waypoints = parse_waypoint_chunk(raw_actions)
    if waypoints is None:
        return None

    return LightNavPrediction(
        source="ws_lightnav",
        job_id=job_id,
        frame_seq=seq,
        capture_mono=float(capture_mono),
        received_mono=float(received_mono),
        stop=False,
        visible=visible,
        opos_id=opos_id,
        apos_id=apos_id,
        waypoints=waypoints,
        predict_ms=predict_ms,
        pointing_px=pointing_px,
    )


class WebSocketLightNavAdapter(LightNavClient):
    """Protocol-compliant client frame for official lightnav-serve (WebSocket H=10)."""

    source = "ws_lightnav"

    def __init__(
        self,
        url: str = "ws://127.0.0.1:8050",
        *,
        client_id: str = "vla_mecanum_pc",
        instruction: str = "",
        frame_provider: Callable[[], tuple[float, int, bytes] | None] | None = None,
        rate_hz: float = 4.0,
        max_size: int = 64 * 1024 * 1024,
    ) -> None:
        self.url = url
        self.client_id = client_id
        self.instruction = instruction
        self.frame_provider = frame_provider
        self.period_s = 1.0 / max(0.5, float(rate_hz))
        self.max_size = int(max_size)
        self._lock = Lock()
        self._latest: LightNavPrediction | None = None
        self._identity: tuple[Any, Any, Any] | None = None
        self._error: str | None = None
        self._last_rx_mono: float | None = None
        self._reset_requested = Event()
        self._closed = Event()
        self._thread: Thread | None = None
        self._episode_counter = 0

    @staticmethod
    def build_login_message(client_id: str) -> str:
        return json.dumps({"action": "login", "data": {"clientId": client_id}})

    @staticmethod
    def build_reset_message() -> str:
        return json.dumps({"action": "reset", "data": {}})

    @staticmethod
    def build_next_message(seq: int, jpeg_bytes: bytes, instruction: str | None) -> str:
        return json.dumps(
            {
                "action": "next",
                "data": {
                    "seq": int(seq),
                    "image": base64.b64encode(jpeg_bytes).decode("ascii"),
                    "instruction": instruction,
                },
            }
        )

    def request_reset(self, instruction: str | None = None) -> None:
        with self._lock:
            if instruction is not None:
                self.instruction = instruction
            self._latest = None
            self._episode_counter += 1
        self._reset_requested.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._closed.clear()
        self._thread = Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        try:
            from websockets.sync.client import connect  # type: ignore
        except ImportError:
            with self._lock:
                self._error = "WEBSOCKETS_PACKAGE_NOT_INSTALLED"
            return

        if self.frame_provider is None:
            with self._lock:
                self._error = "WS_FRAME_PROVIDER_MISSING"
            return

        try:
            with connect(self.url, max_size=self.max_size) as ws:
                ws.send(self.build_login_message(self.client_id))
                login_resp = json.loads(ws.recv())
                if (login_resp.get("data") or {}).get("rc") != 0:
                    raise RuntimeError("WS_LOGIN_FAILED")

                ws.send(self.build_reset_message())
                reset_resp = json.loads(ws.recv())
                if (reset_resp.get("data") or {}).get("rc") != 0:
                    raise RuntimeError("WS_RESET_FAILED")

                last_seq_sent: int | None = None
                while not self._closed.is_set():
                    tick_start = time.monotonic()
                    if self._reset_requested.is_set():
                        self._reset_requested.clear()
                        ws.send(self.build_reset_message())
                        ws.recv()
                        last_seq_sent = None

                    frame = self.frame_provider()
                    if frame is not None:
                        capture_mono, frame_seq, jpeg_bytes = frame
                        if frame_seq != last_seq_sent:
                            with self._lock:
                                instr = self.instruction
                                ep = self._episode_counter
                            ws.send(self.build_next_message(frame_seq, jpeg_bytes, instr))
                            raw_reply = ws.recv()
                            rx_mono = time.monotonic()
                            pred = parse_ws_response(
                                json.loads(raw_reply),
                                capture_mono=capture_mono,
                                received_mono=rx_mono,
                                session_tag=f"ws_ep{ep}",
                            )
                            last_seq_sent = frame_seq
                            with self._lock:
                                self._last_rx_mono = rx_mono
                                if pred is not None:
                                    self._latest = pred

                    elapsed = time.monotonic() - tick_start
                    self._closed.wait(max(0.0, self.period_s - elapsed))
        except Exception as exc:
            with self._lock:
                self._error = f"WS_CLIENT_ERROR:{exc}"

    def close(self) -> None:
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def poll_health(
        self,
        now: float,
        identity: tuple[Any, Any, Any],
        *,
        started_at: float = 0.0,
        started_plan: bool = False,
    ) -> HealthStatus:
        with self._lock:
            err = self._error
            last_rx = self._last_rx_mono
            if self._identity is None:
                self._identity = identity
            elif self._identity != identity:
                return HealthStatus(ok=False, fatal=False, reason="TASK_CHANGED")
        if err is not None:
            return HealthStatus(ok=False, fatal=True, reason=err)
        if last_rx is None:
            if now - started_at >= MAX_PLAN_AGE_S or started_plan:
                return HealthStatus(ok=False, fatal=True, reason="AI_STATE_TIMEOUT")
            return HealthStatus(ok=False, fatal=False, waiting=True, reason="WAITING_WS_PREDICTION")
        if now - last_rx > MAX_PLAN_AGE_S:
            return HealthStatus(ok=False, fatal=True, reason="AI_STATE_TIMEOUT")
        return HealthStatus(ok=True)

    def latest_prediction(self) -> LightNavPrediction | None:
        with self._lock:
            return self._latest


def create_lightnav_client(
    backend: str | None = None,
    *,
    instruction: str = "",
    frame_provider: Callable[[], tuple[float, int, bytes] | None] | None = None,
) -> LightNavClient:
    """Instantiate the configured LightNav backend ('http' default or 'ws')."""
    selected = (backend or os.environ.get("LIGHTNAV_BACKEND") or "http").strip().lower()
    if selected in ("http", "http_legacy"):
        return HttpLegacyAdapter()
    if selected in ("ws", "ws_lightnav", "websocket"):
        ws_url = os.environ.get("LIGHTNAV_WS_URL", "ws://127.0.0.1:8050")
        return WebSocketLightNavAdapter(
            url=ws_url,
            instruction=instruction,
            frame_provider=frame_provider,
        )
    raise ValueError(f"Unsupported LIGHTNAV_BACKEND: {selected}")
