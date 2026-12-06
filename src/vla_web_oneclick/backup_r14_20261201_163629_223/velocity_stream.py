"""Track LightNav's first waypoint through one persistent SSH/USB session."""
from datetime import datetime, timezone
import http.client
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Event, Thread
import time

from .velocity_geometry import Odometry, velocity, world_waypoint

PERIOD = .10
STATE_POLL = .05
MAX_PLAN_AGE = 1.65
MOTION_PLAN_MAX_AGE = 2.0
PLAN_REFRESH_GRACE = 2.0
MAX_STATE_AGE = .30
MAX_ODOM_AGE = .22
MAX_RUN_SECONDS = 180
STOPPED = ("STOPPED,", "HUB_STOP_UNCONFIRMED", "BRIDGE_EOF")
PROTOCOL = "VLA_VELOCITY_V1"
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
    stop = result.get("decoder_stop") is True or signals.get("stop") is True
    if stop:
        return {"stop": True, "at": at, "job": result["job_id"]}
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
    return {"stop": False, "at": at, "job": result["job_id"], "waypoint": point,
            "frame": result["frame_seq"], "visible": signals.get("visible"),
            "predict_ms": result.get("predict_ms")}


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
    def __init__(self, process, inbox, ai, geometry, identity, log, halt):
        self.process = process
        self.inbox = inbox
        self.ai = ai
        self.odom = Odometry(geometry)
        self.identity = identity
        self.log = log
        self.halt = halt
        self.ready = False
        self.sent = 0
        self.ack = 0
        self.last_sent_at = None
        self.plan = None
        self.goal = None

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
            elif line.startswith("ODOM,"):
                seq, fl, fr, rl, rr = (int(v) for v in line.split(",")[1:])
                if not self.ack <= seq <= self.sent:
                    raise RuntimeError("USB_ACK_OUT_OF_RANGE")
                if seq > self.ack:
                    self.event("ack", seq=seq, round_trip_ms=1000*(at-self.last_sent_at))
                self.ack = seq
                self.odom.add(at, (fl, fr, rl, rr))
                self.event("odometry", received_at=at, seq=seq, ticks=(fl, fr, rl, rr),
                           pose=self.odom.history[-1][1])
            else:
                print("PI:", line, flush=True)
                if line.startswith(STOPPED):
                    raise RuntimeError(line)

    def send_velocity(self, axes, now):
        if self.ack < self.sent:
            if now-self.last_sent_at >= MAX_ODOM_AGE:
                raise RuntimeError("HUB_ACK_TIMEOUT")
            return
        self.sent += 1
        request = "V,{},{},{},{}\n".format(self.sent,*axes)
        self.process.stdin.write(request.encode("ascii"))
        self.process.stdin.flush()
        self.last_sent_at = now
        self.event("velocity", seq=self.sent, mm_s_mrad_s=axes, job=self.plan["job"] if self.plan else None)

    def wait_ready(self):
        until = time.monotonic()+12
        while time.monotonic() < until:
            self.halt()
            self.receive()
            if self.ready and self.odom.history:
                return
            time.sleep(.025)
        raise RuntimeError("VELOCITY_PI_OR_HUB_NOT_READY")

    def run(self):
        self.wait_ready()
        started = time.monotonic()
        next_tick = started
        started_plan = False
        waiting_for_plan = False
        print("PHASE,VELOCITY_STREAM", flush=True)
        print("LIGHTNAV_DIRECT,waypoint=0", flush=True)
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
                if prediction and prediction["stop"]:
                    self.event("model_stop", **prediction)
                    return "AI_STOP"
                if prediction and (self.plan is None or prediction["at"] > self.plan["at"]):
                    capture_pose = self.odom.at(prediction["at"])
                    if capture_pose is not None:
                        self.plan = prediction
                        self.goal = world_waypoint(capture_pose, prediction["waypoint"])
                        self.event("plan", **prediction, capture_pose=capture_pose,
                                   target=self.goal)
                        print("STREAM_PLAN,frame={},yaw_deg={:.1f},predict_ms={}".format(
                            prediction["frame"], math.degrees(prediction["waypoint"][2]),
                            prediction["predict_ms"]), flush=True)
                        started_plan = True
                        if waiting_for_plan:
                            waiting_for_plan = False
                            self.event("plan_resumed", frame=prediction["frame"], job=prediction["job"])
                            print("PLAN_RESUMED,frame={}".format(prediction["frame"]), flush=True)

            sample_time, pose = self.odom.history[-1]
            if now-sample_time > MAX_ODOM_AGE:
                raise RuntimeError("ODOMETRY_STALE")
            if self.plan:
                age = now - self.plan["at"]
                if age >= MAX_PLAN_AGE + PLAN_REFRESH_GRACE:
                    return "PLAN_EXPIRED"
                if age > MOTION_PLAN_MAX_AGE and not waiting_for_plan:
                    waiting_for_plan = True
                    next_tick = now
                    self.event("plan_wait", frame=self.plan["frame"], job=self.plan["job"], age_s=age)
                    print("PLAN_WAIT,frame={}".format(self.plan["frame"]), flush=True)
            if not self.plan and now-started > 4:
                return "NO_FRESH_WAYPOINT"
            if now >= next_tick:
                next_tick = now+PERIOD
                axes = velocity(pose, self.goal) if self.goal and not waiting_for_plan else (0, 0, 0)
                self.send_velocity(axes, now)
            time.sleep(.02)
        return "TIME_LIMIT"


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
        reason = None
        confirmed = False
        try:
            reader = AIReader()
            control = ControlLoop(process, inbox, reader, geometry, identity, log, halt)
            control.event("session", identity=identity, geometry=vars(geometry))
            print("VELOCITY_LOG,"+str(logpath), flush=True)
            reason = control.run()
        except KeyboardInterrupt:
            reason = "USER_STOP"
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
