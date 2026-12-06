"""Track LightNav's first waypoint through one persistent SSH/USB session."""
from collections import deque
from datetime import datetime, timezone
import http.client
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Event, Thread
import time

from .chair_vision import VisionReader, chair_instruction
from .motion_policy import CommandRamp, MotionPolicy, ZERO
from .velocity_geometry import Odometry, world_waypoint

PERIOD = .08
STATE_POLL = .05
MAX_PLAN_AGE = 1.65
MOTION_PLAN_MAX_AGE = 2.0
PLAN_SLOWDOWN_S = .40
PLAN_REFRESH_GRACE = 2.0
MAX_STATE_AGE = .30
MAX_ODOM_AGE = .22
MAX_IN_FLIGHT = 3
VISION_MAX_AGE = .45
STOP_VISION_WAIT = .45
MAX_RUN_SECONDS = 180
STOPPED = ("STOPPED,", "HUB_STOP_UNCONFIRMED", "BRIDGE_EOF")
PROTOCOL = "VLA_VELOCITY_V1"
HUB_BUILD = "R15_WHEEL_CONTROL"
PC_BUILD = "R15_SMOOTH_TRACKING"
DRIVE_MODES = ("FOLLOW", "SEARCH_TURN", "SEARCH_MODEL", "TARGET_CHECK", "BOTTLE_TURN", "BOTTLE_PASS")
CONVENTION = dict(columns=["forward_m", "left_m", "yaw_rad"], units=["m", "m", "rad"],
                  frame="robot_at_last_observation", representation="ego_absolute",
                  positive_yaw="counterclockwise_left", origin_in_rows=False)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def model_result(state):
    result = state.get("result") or {}
    if (result.get("status") != "ok" or result.get("stale") is not False
            or result.get("discarded_from_live") is not False):
        return None
    if (result.get("session"), result.get("generation"), result.get("instruction")) != (
            state.get("session"), state.get("generation"), state.get("instruction")):
        return None
    observed = result.get("observed_frame_seqs")
    if (not isinstance(observed, list) or not observed or
            any(type(seq) is not int for seq in observed) or observed != sorted(observed) or
            observed[-1] != result.get("frame_seq") or not result.get("job_id")):
        return None
    at = result.get("frame_received_mono")
    now = state.get("state_mono")
    if not number(at) or not number(now) or not 0 <= now-at <= MAX_PLAN_AGE:
        return None
    signals = result.get("signals") or {}
    stop = (result.get("decoder_stop") is True or signals.get("stop") is True
            or signals.get("apos_id") == 1299)
    prediction = {"stop": stop, "at": at, "job": result["job_id"],
                  "frame": result["frame_seq"], "visible": signals.get("visible"),
                  "apos": signals.get("apos_id"), "opos": signals.get("opos_id"),
                  "predict_ms": result.get("predict_ms")}
    if stop:
        return prediction
    if result.get("decoder_stop") is not False or signals.get("stop") is not False:
        return None
    convention = result.get("convention") or {}
    if any(convention.get(key) != value for key, value in CONVENTION.items()):
        return None
    points = result.get("waypoints")
    point = points[0] if isinstance(points, list) and points else None
    if not isinstance(point, list) or len(point) != 3 or any(not number(v) for v in point):
        return None
    x, y, yaw = point
    if math.hypot(x, y) > .50 or abs(yaw) > math.pi:
        return None
    prediction["waypoint"] = point
    return prediction


class AIReader:
    """Keep local HTTP latency outside the velocity loop."""
    def __init__(self):
        self.newest = None
        self.closed = Event()
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        connection = http.client.HTTPConnection("127.0.0.1", 8785, timeout=.25)
        try:
            while not self.closed.is_set():
                try:
                    connection.request("GET", "/api/state", headers={"Cache-Control": "no-cache"})
                    response = connection.getresponse()
                    data = response.read()
                    if response.status != 200:
                        raise ValueError(f"AI_HTTP_{response.status}")
                    self.newest = time.monotonic(), json.loads(data)
                except (OSError, ValueError, http.client.HTTPException):
                    self.newest = None
                    connection.close()
                self.closed.wait(STATE_POLL)
        finally:
            connection.close()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=.5)


def read_relay(source, inbox):
    try:
        for line in source:
            inbox.put((time.monotonic(), line.strip().decode("utf-8", errors="replace")))
    finally:
        inbox.put((time.monotonic(), "BRIDGE_EOF"))


class ControlLoop:
    def __init__(self, process, inbox, ai, geometry, identity, log, halt, vision=None):
        self.process = process
        self.inbox = inbox
        self.ai = ai
        self.odom = Odometry(geometry)
        self.identity = identity
        self.log = log
        self.halt = halt
        self.vision = vision
        self.motion = MotionPolicy()
        self.ramp = CommandRamp()
        self.ready = False
        self.hub_build = None
        self.sent = 0
        self.ack = 0
        self.pending = deque()
        self.plan = None
        self.goal = None
        self.latest_observation_at = None
        self.reported_mode = None

    def event(self, event, **fields):
        self.log.write(json.dumps({"at": time.monotonic(), "event": event, **fields})+"\n")

    def receive(self):
        while True:
            try:
                at, line = self.inbox.get_nowait()
            except Empty:
                break
            if line == "BRIDGE_READY," + PROTOCOL:
                self.ready = True
            elif line.startswith("HUB_BUILD,"):
                self.hub_build = line.split(",", 1)[1]
                self.event("hub_build", build=self.hub_build)
                print("PI:", line, flush=True)
            elif line.startswith("ODOM,"):
                seq, fl, fr, rl, rr = (int(v) for v in line.split(",")[1:])
                if not self.ack <= seq <= self.sent:
                    raise RuntimeError("USB_ACK_OUT_OF_RANGE")
                if seq > self.ack:
                    while self.pending and self.pending[0][0] < seq:
                        self.pending.popleft()
                    if not self.pending or self.pending[0][0] != seq:
                        raise RuntimeError("USB_ACK_UNEXPECTED")
                    sent_at = self.pending.popleft()[1]
                    self.event("ack", seq=seq, round_trip_ms=1000*(at-sent_at))
                self.ack = seq
                self.odom.add(at, (fl, fr, rl, rr))
                self.event("odometry", received_at=at, seq=seq, ticks=(fl, fr, rl, rr),
                           pose=self.odom.history[-1][1])
            else:
                self.event("relay", received_at=at, line=line)
                print("PI:", line, flush=True)
                if line.startswith(STOPPED):
                    raise RuntimeError(line)

    def send_velocity(self, axes, now, target_axes=None):
        if self.pending and now-self.pending[0][1] >= MAX_ODOM_AGE:
            self.event("ack_timeout", ack=self.ack, sent=self.sent,
                       oldest_ms=round(1000*(now-self.pending[0][1])))
            raise RuntimeError("HUB_ACK_TIMEOUT")
        if len(self.pending) >= MAX_IN_FLIGHT:
            return
        self.sent += 1
        request = "V,{},{},{},{}\n".format(self.sent,*axes)
        self.process.stdin.write(request.encode("ascii"))
        self.process.stdin.flush()
        self.pending.append((self.sent, now))
        self.event("velocity", seq=self.sent, mm_s_mrad_s=axes,
                   target_mm_s_mrad_s=target_axes, job=self.plan["job"] if self.plan else None,
                   mode=self.reported_mode)

    def wait_ready(self):
        until = time.monotonic()+12
        while time.monotonic() < until:
            self.halt()
            self.receive()
            if self.ready and self.odom.history:
                if self.hub_build != HUB_BUILD:
                    raise RuntimeError("HUB_BUILD_MISMATCH," + str(self.hub_build))
                return
            time.sleep(.025)
        raise RuntimeError("VELOCITY_PI_OR_HUB_NOT_READY")

    def run(self):
        self.wait_ready()
        started = time.monotonic()
        next_tick = started
        started_plan = False
        waiting_for_plan = False
        vision_lost_at = None
        pending_stop = None
        stop_seen_at = None
        print("PHASE,VELOCITY_STREAM", flush=True)
        print(PC_BUILD + ",waypoint=0", flush=True)
        while time.monotonic()-started < MAX_RUN_SECONDS:
            self.halt()
            self.receive()
            now = time.monotonic()
            snapshot = self.ai.newest
            if snapshot is None or now-snapshot[0] > MAX_STATE_AGE:
                if now-started >= MAX_STATE_AGE or started_plan:
                    raise RuntimeError("AI_STATE_TIMEOUT")
            else:
                state = snapshot[1]
                if (state.get("session"), state.get("generation"), state.get("instruction")) != self.identity:
                    return "TASK_CHANGED"
                if state.get("running") is not True:
                    return "AI_PAUSED"
                frame_age, worker_age = state.get("camera_age_s"), (state.get("worker") or {}).get("age_s")
                if (any(state.get(k) for k in ("camera_error", "record_error", "last_result_error"))
                        or not number(frame_age) or not 0 <= frame_age <= .50
                        or (state.get("worker") or {}).get("state") != "READY"
                        or not number(worker_age) or not 0 <= worker_age <= 3):
                    raise RuntimeError("CAMERA_OR_LIGHTNAV_NOT_READY")
                clock = state.get("state_mono")
                if not number(clock) or not -.02 <= snapshot[0]-clock <= .25:
                    raise RuntimeError("LIGHTNAV_CLOCK_MISMATCH")
                prediction = model_result(state)
                if pending_stop is None and prediction and prediction["stop"]:
                    pending_stop = prediction
                    stop_seen_at = now
                    next_tick = now
                    self.event("model_stop", **prediction)
                if pending_stop is not None:
                    if self.vision is None:
                        return "AI_STOP"
                    self.request_vision(pending_stop)
                    checked = self.vision.examined
                    if checked and checked[0] == pending_stop["job"]:
                        scene = checked[1]
                        accepted = (scene is not None and not scene.blue_target
                                    and pending_stop["visible"] is True)
                        self.event("stop_check", frame=pending_stop["frame"], accepted=accepted,
                                   blue_target=scene.blue_target if scene else None)
                        return "AI_STOP" if accepted else "AI_STOP_TARGET_UNVERIFIED"
                    if now-stop_seen_at > STOP_VISION_WAIT:
                        return "AI_STOP_TARGET_UNVERIFIED"
                elif prediction and (self.latest_observation_at is None
                                     or prediction["at"] > self.latest_observation_at):
                    capture_pose = self.odom.at(prediction["at"])
                    if capture_pose is not None:
                        scene = None
                        if self.vision is not None:
                            self.request_vision(prediction)
                            checked = self.vision.examined
                            if checked and checked[0] == prediction["job"]:
                                scene = checked[1]
                        if self.vision is None or scene is not None:
                            self.latest_observation_at = prediction["at"]
                            pose = self.odom.history[-1][1]
                            resumed = self.accept_plan(prediction, capture_pose, pose, scene, now)
                            started_plan = started_plan or resumed
                            if waiting_for_plan and resumed:
                                waiting_for_plan = False
                                self.event("plan_resumed", frame=prediction["frame"], job=prediction["job"])
                                print("PLAN_RESUMED,frame={}".format(prediction["frame"]), flush=True)

            sample_time, pose = self.odom.history[-1]
            if now-sample_time > MAX_ODOM_AGE:
                raise RuntimeError("ODOMETRY_STALE")
            age = now - self.plan["at"] if self.plan else 0
            if self.plan and pending_stop is None:
                if age >= MAX_PLAN_AGE + PLAN_REFRESH_GRACE:
                    return "PLAN_EXPIRED"
                if age > MOTION_PLAN_MAX_AGE and not waiting_for_plan:
                    waiting_for_plan = True
                    next_tick = now
                    self.event("plan_wait", frame=self.plan["frame"], job=self.plan["job"], age_s=age)
                    print("PLAN_WAIT,frame={}".format(self.plan["frame"]), flush=True)
            if not self.plan and now-started > 4:
                return "NO_CHECKED_CAMERA_WAYPOINT" if self.vision else "NO_FRESH_WAYPOINT"
            if now >= next_tick:
                next_tick = now+PERIOD
                axes, mode = ZERO, "WAIT"
                if pending_stop is not None:
                    mode = "AI_STOP_CHECK"
                elif self.goal and not waiting_for_plan:
                    live = self.vision.live if self.vision else None
                    if self.vision and (not live or now-live[0] > VISION_MAX_AGE):
                        vision_lost_at = now if vision_lost_at is None else vision_lost_at
                        if now-vision_lost_at >= 2:
                            return "CAMERA_VISION_STALE"
                        mode = "WAIT_CAMERA_VISION"
                    else:
                        vision_lost_at = None
                        axes, mode, finished = self.motion.output(
                            self.plan, pose, self.goal, now, live[2] if live else None)
                        if finished:
                            return finished
                        remaining = min(1., max(0., (MOTION_PLAN_MAX_AGE - age) / PLAN_SLOWDOWN_S))
                        if remaining < 1:
                            axes = tuple(round(value * remaining) for value in axes)
                if mode != self.reported_mode:
                    self.reported_mode = mode
                    frame = self.plan["frame"] if self.plan else None
                    self.event("motion_mode", mode=mode, frame=frame)
                    print("MOTION_MODE,{},frame={}".format(mode, frame), flush=True)
                allow_ramp = mode in DRIVE_MODES and not (mode == "TARGET_CHECK" and axes == ZERO)
                self.ramp.update(axes, now, allow_ramp)
                command = self.ramp.restrict(mode)
                self.send_velocity(command, now, axes)
            time.sleep(.012)
        return "TIME_LIMIT"

    def request_vision(self, prediction):
        self.vision.requested = prediction["job"], prediction["frame"], prediction["opos"]

    def accept_plan(self, prediction, capture_pose, pose, scene, now):
        accepted = self.motion.set_plan(prediction, scene, pose, now)
        target = world_waypoint(capture_pose, prediction["waypoint"])
        self.event("plan", **prediction, accepted_at=now, used=accepted,
                   capture_pose=capture_pose, target=target,
                   blue_target=scene.blue_target if scene else None,
                   bottle_ahead=scene.bottle_ahead if scene else None)
        if accepted:
            self.plan, self.goal = prediction, target
            print("STREAM_PLAN,frame={},yaw_deg={:.1f},predict_ms={}".format(
                prediction["frame"], math.degrees(prediction["waypoint"][2]),
                prediction["predict_ms"]), flush=True)
        return accepted


def start_stream(ssh, geometry, identity, halt):
    args = (
        "/home/admin123/mecanum_robot/.venv/bin/python -u "
        "/home/admin123/mecanum_robot/tests/motion_pi_velocity_v1.py "
        f"--circ-mm {geometry.circumference_mm} --arm-mm {geometry.arm_mm}"
    )
    folder = Path(__file__).resolve().parent / "logs"
    folder.mkdir(exist_ok=True)
    logpath = folder / datetime.now(timezone.utc).strftime("velocity_%Y%m%d_%H%M%S_%f.jsonl")
    with logpath.open("w", encoding="utf-8", buffering=1) as log:
        inbox = SimpleQueue()
        process = subprocess.Popen(ssh(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=0)
        thread = Thread(target=read_relay, args=(process.stdout, inbox), daemon=True)
        thread.start()
        reader = None
        vision = None
        reason = None
        confirmed = False
        try:
            reader = AIReader()
            if chair_instruction(identity[2]):
                vision = VisionReader()
            control = ControlLoop(process, inbox, reader, geometry, identity, log, halt, vision)
            control.event("session", identity=identity, geometry=vars(geometry),
                          build=PC_BUILD, chair_vision=vision is not None)
            print("VELOCITY_LOG,"+str(logpath), flush=True)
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
                except OSError:
                    pass
            process.stdin.close()
            try:
                code = process.wait(timeout=3)
                if code:
                    print("VELOCITY_PI_EXIT,"+str(code), flush=True)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
                print("VELOCITY_STOP_UNCONFIRMED", flush=True)
            finally:
                if reader is not None:
                    reader.close()
                if vision is not None:
                    vision.close()
                thread.join(timeout=.5)
                process.stdout.close()
                while not inbox.empty():
                    at, line = inbox.get_nowait()
                    log.write(json.dumps({"at": at, "event": "relay_shutdown", "line": line})+"\n")
                    if line == "STOPPED,QUIT":
                        confirmed = True
                if not confirmed:
                    print("VELOCITY_STOP_UNCONFIRMED", flush=True)
                log.write(json.dumps({"at": time.monotonic(), "event": "finished", "reason": reason,
                                      "stop_confirmed": confirmed})+"\n")
        if not confirmed:
            raise RuntimeError("VELOCITY_STOP_UNCONFIRMED")
        print("FINISHED,"+reason, flush=True)
