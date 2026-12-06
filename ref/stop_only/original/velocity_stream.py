"""Track LightNav's first waypoint through one persistent SSH/USB session."""
import base64
from collections import deque
from datetime import datetime, timezone
import http.client
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from threading import Event, Thread
import time

from .chair_vision import VisionReader
from .floor_camera import ground
from .motion_policy import CommandRamp, MotionPolicy, ZERO
from .obstacle_pass import footprint, threat
from .velocity_geometry import Odometry, world_waypoint

PERIOD = .08
STATE_POLL = .05
MAX_PLAN_AGE = 1.65
MOTION_PLAN_MAX_AGE = 2.0
PLAN_SLOWDOWN_S = .40
PLAN_REFRESH_GRACE = 2.0
MAX_STATE_AGE = .30
# Receipt times on the PC include USB, the Pi relay and Wi-Fi.
ODOM_HOLD_S = .30
ACK_HOLD_S = .34
LINK_LOST_S = 1.10
VISION_MAX_AGE = .45
STOP_VISION_WAIT = .45
STOPPED = ("STOPPED,", "HUB_STOP_UNCONFIRMED", "BRIDGE_EOF")
PROTOCOL = "VLA_VELOCITY_V1"
HUB_BUILD = "R17_DIRECTIONAL_EXIT"
PC_BUILD = "R22_LIGHTNAV_PASS"
DRIVE_MODES = ("GOAL_ALIGN", "GOAL_APPROACH", "FOLLOW", "SEARCH_TURN", "SEARCH_MODEL", "SEARCH_ADVANCE", "TARGET_CHECK",
               "TERRAIN_EXIT", "PASS_LOOK_LEFT", "PASS_LOOK_RIGHT", "PASS_FORWARD", "PASS_ALONG",
               "REACQUIRE", "TARGET_RECALL", "EXIT_LEFT", "EXIT_RIGHT", "SEARCH_ROLL", "PASS_CREEP", "PASS_BACKTRACK", "FOLLOW_ROLL", "PASS_LIGHTNAV", "PASS_RETRACE", "PASS_EXTEND")
BLOCKED_MODES = {"PASS_VERIFY_VIEW","GOAL_RANGE_HOLD","NO_SIDE_CLEAR", "PASS_WAIT_CLEAR", "PASS_LOOK_BLOCKED", "TERRAIN_WAIT_CLEAR",
                 "SEARCH_WAIT_CLEAR", "NEAR_VIEW_BLOCKED", "TARGET_NEAR", "STOP_UNVERIFIED"}
BLOCKED_TEXT = {
    'GOAL_RANGE_UNCERTAIN': 'Xe đã dừng gần mục tiêu. Các ảnh chưa cho khoảng hở đủ nhất quán.',
    'TERRAIN_EXIT_NOT_VISIBLE': 'Đã nhả bánh. Camera chưa xác nhận được đường thoát.',
    'CLOSE_OBSTACLE_NO_CLEAR_EXIT': 'Vật vẫn che sát đầu xe. Xe chưa xác nhận được đoạn đường lùi hoặc lối quay.',
    'PASSAGE_NOT_VERIFIED': 'Xe đã dừng vì chưa xác nhận được lối cho cả thân xe.',
    'TARGET_STOP_NOT_VERIFIED': 'Xe đã dừng vì chưa xác nhận được mục tiêu tại vị trí AI báo STOP.',
}

# The installed web already surfaces PHASE lines in its main status bar.
STATUS = {
    "GOAL_ALIGN":"Đang hướng lại về mục tiêu đã theo dõi",
    "GOAL_APPROACH":"Đang tiến tới mục tiêu trên phần sàn đã kiểm tra",
    "GOAL_RANGE_HOLD":"Đã nhả lực, đang xác nhận khoảng hở tới mục tiêu",
    "TARGET_RECALL": "Đang nhìn về hướng mục tiêu vừa mất dấu",
    "PASS_EXTEND": "Đang tiến thêm trên lối vòng vừa quan sát",
    "PASS_VERIFY_VIEW": "Đang xem lại hướng mục tiêu từ lối vòng",
    "PASS_LIGHTNAV": "Đang bám waypoint LightNav qua lối vừa kiểm tra",
    "PASS_RETRACE": "Đang lùi theo vệt cong vừa đi để lấy chỗ",
    "PASS_BACKTRACK": "Đang lùi một đoạn trên vệt xe vừa đi để lấy chỗ xoay",
    "TARGET_NEAR": "Đang giữ khoảng hở và chờ LightNav xác nhận mục tiêu",
    "NEAR_VIEW_BLOCKED": "Vật che vùng sát đầu xe, đang kiểm tra vệt đường lùi",
    "FOLLOW_ROLL": "Đang tiến chậm và chỉnh hướng tới mục tiêu sau khi bánh bị ghì",
    "TURN_SETTLE": "Đang nhả lực để bánh đổi chiều",
    "BYPASS_CHECK": "Kiểm tra vật cản trước bánh",
    "PASS_LOOK_LEFT": "Đang hướng camera sang lối trái", "PASS_LOOK_RIGHT": "Đang hướng camera sang lối phải",
    "PASS_FORWARD": "Đang vòng sang bên vật cản", "PASS_CORNER": "Đang chuyển hướng để đi qua vật cản",
    "OBSTACLE_REMOVED": "Vị trí cũ của vật cản đã trống",
    "PASS_ALONG": "Đang đi qua vật cản", "PASS_COMPLETE": "Đã đi qua vị trí vật cản theo encoder",
    "NO_SIDE_CLEAR": "Đang tìm lối đủ rộng bên vật cản",
    "PASS_CREEP": "Đang tiến chậm trên đoạn sàn đã quan sát",
    "PASS_REPLAN": "Đang nhìn sang lối khác để tiếp tục vòng",
    "PASS_WAIT_CLEAR": "Đã hướng xe sang bên, đang kiểm tra đường tiến",
    "PASS_LOOK_BLOCKED": "Chưa xác nhận đủ chỗ cho thân xe xoay",
    "TARGET_CHECK": "Đang xác nhận lại mục tiêu", "REACQUIRE": "Đang tìm lại mục tiêu sau khi né",
    "TERRAIN_ARM": "Hub phát hiện bánh bị ghì, đang xác nhận dừng",
    "TERRAIN_WAIT_CLEAR": "Đã nhả bánh, đang kiểm tra phần sàn ngay trước xe",
    "TERRAIN_EXIT": "Đang thoát chỗ bánh bị ghì",
    "EXIT_LEFT": "Đang thoát sang trái trên nền đã quan sát",
    "EXIT_RIGHT": "Đang thoát sang phải trên nền đã quan sát",
    "SEARCH_ROLL": "Đang vừa tiến vừa xoay để tiếp tục tìm mục tiêu",
    "AI_STOP_CHECK": "Đang kiểm tra mục tiêu trước khi kết thúc",
    "STOP_UNVERIFIED": "Xe đang chờ: AI báo STOP nhưng chưa xác nhận đúng mục tiêu",
    "FOLLOW": "Đang theo mục tiêu", "WAIT_NEW_VIEW": "Đang chờ ảnh mới sau chuyển động",
    "SEARCH_TURN": "Đang xoay tìm mục tiêu", "SEARCH_MODEL": "Đang tìm theo LightNav",
    "SEARCH_ADVANCE": "Đang tiến tìm mục tiêu", "SEARCH_WAIT_CLEAR": "Đang chờ lối tìm trống",
    "WAIT_CAMERA_VISION": "Xe đang chờ ảnh camera mới", "WAIT": "Xe đang chờ dự đoán mới",
}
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
        self.last_ack_at = None
        self.link_zero_seq = None
        self.terrain_zero_seq = None
        self.view_after = None
        self.motion = MotionPolicy(*footprint())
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
        self.saved_views = set()
        self.reversal_until = None

    def event(self, event, **fields):
        self.log.write(json.dumps({"at": time.monotonic(), "event": event, **fields})+"\n")

    def save_decision_view(self, tag, live):
        # Store a bounded set inside the same exported velocity log. An old
        # LightNav job may leave the web export window before a long hold ends.
        packet = getattr(self.vision, 'jpeg', None)
        if (tag in self.saved_views or len(self.saved_views) >= 12 or not packet or not live
                or packet[0] != live[1] or len(packet[1]) > 65536):
            return
        self.saved_views.add(tag)
        self.event("decision_jpeg", tag=tag, live_frame=packet[0],
                   jpeg_b64=base64.b64encode(packet[1]).decode("ascii"))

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
                    skipped = seq - self.ack - 1
                    while self.pending and self.pending[0][0] < seq:
                        self.pending.popleft()
                    if not self.pending or self.pending[0][0] != seq:
                        raise RuntimeError("USB_ACK_UNEXPECTED")
                    sent_at = self.pending.popleft()[1]
                    self.last_ack_at = at
                    self.event("ack", seq=seq, round_trip_ms=1000*(at-sent_at), superseded=skipped)
                self.ack = seq
                self.odom.add(at, (fl, fr, rl, rr))
                self.motion.wheel_progress(self.odom.ticks,self.odom.geometry.circumference_mm)
                self.event("odometry", received_at=at, seq=seq, ticks=(fl, fr, rl, rr),
                           pose=self.odom.history[-1][1])
            else:
                self.event("relay", received_at=at, line=line)
                print("PI:", line, flush=True)
                if line.startswith(STOPPED):
                    raise RuntimeError(line)
                if line.startswith('WHEEL_DRIVE,') and self.reported_mode == 'SEARCH_TURN':
                    live = self.vision.live if self.vision else None
                    if live and 0 <= at-live[0] <= VISION_MAX_AGE and self.odom.history:
                        if self.motion.relieve_search_turn(line, self.odom.history[-1][1], at, live[2]):
                            self.event("search_relief", wheel_sample=line, live_frame=live[1])
                if line.startswith("TERRAIN_AXIS,"):
                    _,_,x,y = line.split(",")
                    axis = 0 if int(x)>0 else (1 if int(y)>0 else -1)
                    self.motion.latch_axis(axis,self.odom.ticks)
                if line.startswith(("TURN_BIND,", "TERRAIN_CLEAR,")):
                    blocked = line.startswith("TURN_BIND,")
                    self.motion.terrain_event(blocked, self.odom.history[-1][1], at)
                    if blocked:
                        if self.vision is None:
                            self.vision = VisionReader()
                        self.terrain_zero_seq = self.sent + 1
                    else:
                        self.terrain_zero_seq = None
                        self.view_after = at

    def hold_for_feedback(self, now):
        odom_gap = now - self.odom.history[-1][0]
        ack_gap = 0.0
        if self.pending:
            # ODOM confirms the newest command applied. The relay can coalesce
            # adjacent requests, so an older seq need never appear on its own.
            oldest = self.pending[0][1]
            ack_gap = now - max(oldest, self.last_ack_at if self.last_ack_at is not None else oldest)
        if max(odom_gap, ack_gap) >= LINK_LOST_S:
            self.event("feedback_lost", ack=self.ack, sent=self.sent,
                       odom_gap_ms=round(1000*odom_gap), ack_gap_ms=round(1000*ack_gap))
            raise RuntimeError("HUB_FEEDBACK_LOST")
        if self.link_zero_seq is not None:
            if self.ack < self.link_zero_seq or odom_gap > .18 or ack_gap > .22:
                return True
            self.event("feedback_resumed", ack=self.ack, neutral_seq=self.link_zero_seq)
            print("HUB_FEEDBACK_RESUMED,seq={}".format(self.ack), flush=True)
            self.link_zero_seq = None
            self.view_after = now
        if odom_gap >= ODOM_HOLD_S or ack_gap >= ACK_HOLD_S:
            self.link_zero_seq = self.sent + 1
            self.event("feedback_hold", neutral_seq=self.link_zero_seq, ack=self.ack, sent=self.sent,
                       odom_gap_ms=round(1000*odom_gap), ack_gap_ms=round(1000*ack_gap))
            print("HUB_FEEDBACK_HOLD,seq={}".format(self.ack), flush=True)
            return True
        return False

    def send_velocity(self, axes, now, target_axes=None):
        # Always submit the current intent. Never retransmit an old moving packet.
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
        held_stop_at = None
        held_stop_job = None
        bypass_permission = look_permission = None
        hold_reason = None
        next_motion_sample = started
        blocked_since = blocked_pose = None
        while True:
            self.halt()
            self.receive()
            now = time.monotonic()
            was_link_held = self.link_zero_seq is not None
            link_held = self.hold_for_feedback(now)
            if (link_held and not was_link_held) or self.terrain_zero_seq == self.sent + 1:
                next_tick = now
            pose = self.odom.history[-1][1]
            live = self.vision.live if self.vision else None
            live_fresh = live is not None and 0 <= now-live[0] <= VISION_MAX_AGE
            if live_fresh:
                inspected = self.motion.observe_scene(live[1], live[2], self.odom.at(live[0]) or pose,
                                                      live[0])
                live = (live[0],live[1],inspected)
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
                if (pending_stop is None and prediction and prediction["stop"]
                        and prediction["job"] != held_stop_job):
                    pending_stop = prediction
                    stop_seen_at = now
                    if bypass_permission is None:
                        next_tick = now
                    self.event("model_stop", **prediction)
                if pending_stop is not None:
                    if self.vision is None:
                        raise RuntimeError("CAMERA_VISION_STALE")
                    self.request_vision(pending_stop)
                    checked = self.vision.examined
                    checked_job = checked and checked[0] == pending_stop["job"]
                    if checked_job or now-stop_seen_at > STOP_VISION_WAIT:
                        scene = checked[1] if checked_job else None
                        capture = self.odom.at(pending_stop['at'])
                        live_scene = live[2] if live_fresh else None
                        self.motion.current_pose = pose
                        accepted, hold_reason = self.motion.stop_evidence(
                            pending_stop, scene, live_scene, capture)
                        route = self.motion.pass_route
                        # Only the active obstacle maneuver may run from a STOP.
                        # Confirm the obstacle on a frame paired to this STOP;
                        # once past it, a new non-STOP model result is required.
                        same_obstacle = (scene and live_scene and route.matches_stop_frame(scene, capture, now)
                                         and (threat(scene, route.rails) or scene.target_on_obstacle
                                              or pending_stop['visible'] is False))
                        hidden_on_route = (scene and live_scene and pending_stop["visible"] is False
                                           and route.occluded_during_pass(capture))
                        close_occlusion = (route.stage == 'near_face' and scene and live_scene and
                                           live_scene.near_intrusion and pending_stop['visible'] is False)
                        bypass_permission = pending_stop if same_obstacle or hidden_on_route or close_occlusion else None
                        look_permission = (pending_stop if scene and live_scene and
                                           self.motion.can_look_after_stop(pending_stop, now) else None)
                        self.event("stop_check", look_only=bool(look_permission), frame=pending_stop["frame"], accepted=accepted,
                                   reason=hold_reason, bypass_only=bool(bypass_permission),
                                   live_frame=live[1] if live_fresh else None,
                                   supports=scene.supports if scene else None)
                        if accepted:
                            self.save_decision_view("goal_stop", live if live_fresh else None)
                            return "AI_STOP"
                        held_stop_at, held_stop_job = pending_stop["at"], pending_stop["job"]
                        pending_stop = None
                        self.plan = self.goal = None
                        self.latest_observation_at = held_stop_at
                        waiting_for_plan = False
                elif prediction and not prediction["stop"] and (self.latest_observation_at is None
                                     or prediction["at"] > self.latest_observation_at):
                    capture_pose = self.odom.at(prediction["at"])
                    if capture_pose is not None:
                        scene = None
                        if self.vision is not None:
                            self.request_vision(prediction)
                            checked = self.vision.examined
                            if checked and checked[0] == prediction["job"]:
                                scene = checked[1]
                        if scene is not None:
                            self.latest_observation_at = prediction["at"]
                            pose = self.odom.history[-1][1]
                            resumed = self.accept_plan(prediction, capture_pose, pose, scene, now)
                            if resumed:
                                held_stop_at = bypass_permission = look_permission = None
                                hold_reason = None
                            started_plan = started_plan or resumed
                            if waiting_for_plan and resumed:
                                waiting_for_plan = False
                                self.event("plan_resumed", frame=prediction["frame"], job=prediction["job"])
                                print("PLAN_RESUMED,frame={}".format(prediction["frame"]), flush=True)

            age = now - self.plan["at"] if self.plan else 0
            if self.plan and pending_stop is None:
                if age >= MAX_PLAN_AGE + PLAN_REFRESH_GRACE:
                    return "PLAN_EXPIRED"
                if age > MOTION_PLAN_MAX_AGE and not waiting_for_plan:
                    waiting_for_plan = True
                    next_tick = now
                    self.event("plan_wait", frame=self.plan["frame"], job=self.plan["job"], age_s=age)
                    print("PLAN_WAIT,frame={}".format(self.plan["frame"]), flush=True)
            if not self.plan and held_stop_at is None and pending_stop is None and now-started > 4:
                return "NO_CHECKED_CAMERA_WAYPOINT" if self.vision else "NO_FRESH_WAYPOINT"
            if now >= next_tick:
                next_tick = now+PERIOD
                axes, mode = ZERO, "WAIT"
                if link_held:
                    mode = "HUB_FEEDBACK_WAIT"
                elif self.terrain_zero_seq is not None and self.ack < self.terrain_zero_seq:
                    mode = "TERRAIN_ARM"
                elif self.view_after is not None and not (
                        (self.plan and self.plan["at"] >= self.view_after) or
                        (bypass_permission and bypass_permission["at"] >= self.view_after)):
                    mode = "WAIT_NEW_VIEW"
                elif pending_stop is not None and pending_stop['visible'] is True:
                    mode = "AI_STOP_CHECK"
                elif bypass_permission and self.motion.pass_route.stage and live_fresh and (
                        now-bypass_permission['at'] <= MAX_PLAN_AGE):
                    self.view_after = None
                    if self.motion.terrain:
                        axes, mode, _ = self.motion.terrain_output(live[2], pose)
                    else:
                        local = self.motion.route_output(pose, now, live[2])
                        if local:
                            axes, mode = local
                elif (look_permission and live_fresh and now-look_permission['at'] <= MAX_PLAN_AGE
                      and self.motion.can_look_after_stop(look_permission, now)):
                    # A fresh negative target observation can authorise looking
                    # back after a verified pass, never translating on a STOP.
                    look = self.motion.reacquire(look_permission, pose, now, live[2], look_only=True)
                    axes, mode = look or (ZERO, "STOP_UNVERIFIED")
                elif pending_stop is not None or held_stop_at is not None:
                    mode = ("AI_STOP_CHECK" if pending_stop or hold_reason == "WAIT_SECOND_TARGET_STOP"
                            else "STOP_UNVERIFIED")
                elif self.goal and not waiting_for_plan:
                    if not live_fresh:
                        vision_lost_at = now if vision_lost_at is None else vision_lost_at
                        if now-vision_lost_at >= 2:
                            return "CAMERA_VISION_STALE"
                        mode = "WAIT_CAMERA_VISION"
                    else:
                        vision_lost_at = None
                        self.view_after = None
                        axes, mode, finished = self.motion.output(
                            self.plan, pose, self.goal, now, live[2])
                        if finished:
                            return self.finish_range(finished,live,now)
                        remaining = min(1., max(0., (MOTION_PLAN_MAX_AGE - age) / PLAN_SLOWDOWN_S))
                        if remaining < 1:
                            axes = tuple(round(value * remaining) for value in axes)
                if (mode in ("AI_STOP_CHECK","STOP_UNVERIFIED") and not link_held
                        and not self.motion.terrain and live_fresh):
                    terminal=self.motion.goal_history.terminal(live[2],self.motion.pass_route,pose,now,allow_drive=False)
                    if terminal and terminal[2]:
                        return self.finish_range(terminal[2],live,now)
                # R19 could switch straight from a loaded forward arc to
                # opposite wheel torque in a pivot. Neutralize for two Hub
                # sample periods before that specific reversal.
                if (self.reported_mode == "SEARCH_ROLL" and mode == "SEARCH_TURN"
                        and self.ramp.axes[0] > 25):
                    self.reversal_until = now+.13
                if self.reversal_until is not None:
                    if now < self.reversal_until and mode == "SEARCH_TURN":
                        axes, mode = ZERO,"TURN_SETTLE"
                    else:
                        self.reversal_until = None
                if mode != self.reported_mode:
                    # On entering a sideways maneuver discard residual forward
                    # speed immediately; no forward ramp through the blocker.
                    forward_modes={"PASS_CREEP","PASS_FORWARD","PASS_ALONG","PASS_LIGHTNAV","PASS_EXTEND"}
                    same_forward=mode in forward_modes and self.reported_mode in forward_modes
                    if not same_forward and mode in ("PASS_LIGHTNAV","PASS_RETRACE","GOAL_ALIGN","GOAL_APPROACH","PASS_LOOK_LEFT", "PASS_LOOK_RIGHT", "PASS_FORWARD", "PASS_ALONG",
                                "EXIT_LEFT", "EXIT_RIGHT", "PASS_BACKTRACK"):
                        self.ramp.update(ZERO, now, False)
                    self.reported_mode = mode
                    frame = self.plan["frame"] if self.plan else None
                    self.event("motion_mode", mode=mode, frame=frame,
                               live_frame=live[1] if live_fresh else None,
                               floor_lanes=live[2].floor_coverage if live_fresh else None,
                               near_floor=live[2].near_floor if live_fresh else None,
                               obstacles=live[2].obstacles if live_fresh else None,
                               ground_objects=live[2].ground_supports if live_fresh else None,
                               entering_objects=live[2].entered if live_fresh else None,
                               step_floor=live[2].step_floor if live_fresh else None,
                               step_check=self.motion.short_reason,
                               remembered_bearing_rad=self.motion.memory.direction(pose),
                               supports=live[2].supports if live_fresh else None,
                               estimated_center=self.motion.pass_route.center, rails_m=self.motion.pass_route.rails,
                               side=self.motion.pass_route.side, terrain=self.motion.terrain)
                    tag = {"PASS_LIGHTNAV":"model_pass","PASS_RETRACE":"curved_retrace","BYPASS_CHECK": "obstacle", "PASS_LOOK_LEFT": "left", "PASS_LOOK_RIGHT": "right",
                           "PASS_EXTEND": "Đang tiến thêm trên lối vòng vừa quan sát",
    "PASS_VERIFY_VIEW": "Đang xem lại hướng mục tiêu từ lối vòng",
    "PASS_LIGHTNAV": "Đang bám waypoint LightNav qua lối vừa kiểm tra",
    "PASS_RETRACE": "Đang lùi theo vệt cong vừa đi để lấy chỗ",
    "PASS_BACKTRACK": "backtrack", "REACQUIRE": "reacquire", "TARGET_RECALL": "target_recall",
                           "PASS_FORWARD": "flank", "PASS_CREEP": "short_pass", "PASS_REPLAN": "look_again", "NO_SIDE_CLEAR": "no_side", "PASS_WAIT_CLEAR": "pass_wait",
                           "PASS_ALONG": "along", "PASS_COMPLETE": "passed", "TERRAIN_WAIT_CLEAR": "bind",
                           "EXIT_LEFT": "escape", "EXIT_RIGHT": "escape", "TERRAIN_EXIT": "escape",
                           "STOP_UNVERIFIED": "stop_unverified"}.get(mode)
                    if tag:
                        self.save_decision_view(tag, live if live_fresh else None)
                    print("PHASE,"+STATUS.get(mode, mode), flush=True)
                    print("MOTION_MODE,{},frame={}".format(mode, frame), flush=True)
                if now >= next_motion_sample and (self.motion.pass_route.stage or self.motion.terrain or self.motion.goal_history.landmarks):
                    next_motion_sample = now+1.
                    route = self.motion.pass_route
                    self.event("clearance_sample", mode=mode, pose=pose, stage=route.stage,
                               **self.motion.goal_history.detail(),
                               local_pose=route.relative(pose) if route.stage else None,
                               tracked_center=route.center, radius_m=route.radius, side=route.side,
                               local_waypoint=route.probe_goal or route.waypoint, front_views=route.forward_views,
                               creep_views=route.creep_views, primary_behind=route.primary_behind(pose),
                               near_edge=live[2].deck_contacts if live_fresh else None,
                               flank_recheck=route.check_phase, model_pass_check=self.motion.native_check, step_check=self.motion.short_reason,
                               step_floor=live[2].step_floor if live_fresh else None,
                               remembered_bearing_rad=self.motion.memory.direction(pose),
                               remembered_position=self.motion.memory.position,
                               near_floor=live[2].near_floor if live_fresh else None,
                               floor_lanes=live[2].floor_coverage if live_fresh else None,
                               supports=live[2].supports if live_fresh else None,
                               terrain=self.motion.terrain, escape_axis=self.motion.escape_side,
                               swept_check=route.check_reason,
                               rear_trail_m=round(route.trail.available(pose,now),3),
                               escape_remaining_m=round(self.motion.escape_remaining,3),
                               escape_travel_m=round(self.motion.escape_progress,3),
                               straight_clear_views=self.motion.escape_forward_views)
                if mode in BLOCKED_MODES and blocked_since is None:
                    blocked_since, blocked_pose = now, pose
                if blocked_since is not None:
                    moved = (math.dist(pose[:2], blocked_pose[:2]) >= .04
                             or abs(pose[2]-blocked_pose[2]) >= .13)
                    if moved or (mode != 'AI_STOP_CHECK' and mode not in BLOCKED_MODES and not (
                            self.motion.pass_route.stage or self.motion.terrain)):
                        blocked_since = blocked_pose = None
                    elif mode in BLOCKED_MODES and now-blocked_since >= 8:
                        self.send_velocity(ZERO, now, ZERO)
                        reason = ("TERRAIN_EXIT_NOT_VISIBLE" if self.motion.terrain else
                                  "CLOSE_OBSTACLE_NO_CLEAR_EXIT" if mode == "NEAR_VIEW_BLOCKED" else
                                  "GOAL_RANGE_UNCERTAIN" if mode == "GOAL_RANGE_HOLD" else
                                  "TARGET_STOP_NOT_VERIFIED" if mode in ("STOP_UNVERIFIED","TARGET_NEAR") else
                                  "PASSAGE_NOT_VERIFIED")
                        self.event("blocked", reason=reason, mode=mode, waited_s=round(now-blocked_since,2))
                        self.save_decision_view("blocked_end", live if live_fresh else None)
                        return reason
                allow_ramp = mode in DRIVE_MODES and not (mode == "TARGET_CHECK" and axes == ZERO)
                self.ramp.update(axes, now, allow_ramp)
                command = self.ramp.restrict(mode,axes)
                self.send_velocity(command, now, axes)
            time.sleep(.012)

    def finish_range(self,reason,live,now):
        self.ramp.update(ZERO,now,False)
        self.send_velocity(ZERO,now,ZERO)
        self.save_decision_view("goal_range",live)
        self.event("arrival_verified",frame=self.plan["frame"] if self.plan else None,
                   live_frame=live[1],reason=reason,**self.motion.goal_history.detail())
        print("PHASE,Đã xác nhận tới mục tiêu theo ảnh và encoder",flush=True)
        return reason

    def request_vision(self, prediction):
        self.vision.requested = prediction["job"], prediction["frame"], prediction["opos"]

    def accept_plan(self, prediction, capture_pose, pose, scene, now):
        accepted = self.motion.set_plan(prediction, scene, pose, now, capture_pose)
        target = world_waypoint(capture_pose, prediction["waypoint"])
        self.event("plan", **prediction, accepted_at=now, used=accepted,
                   capture_pose=capture_pose, target=target,
                   floor_lanes=scene.floor_coverage if scene else None,
                   obstacles=scene.obstacles if scene else None,
                   blue_at_model_point=scene.blue_target if scene else None,
                   target_on_obstacle=scene.target_on_obstacle if scene else None,
                   supports=scene.supports if scene else None,
                   obstacle_ahead=scene.obstacle_ahead if scene else None,
                   bottle_ahead=scene.obstacle_ahead if scene else None,
                   ground_objects=scene.ground_supports if scene else None,
                   remembered_bearing_rad=self.motion.memory.direction(pose),
                   remembered_position=self.motion.memory.position,
                   target_support_world=self.motion.goal_support.anchor,
                   target_identity=self.identity[2])
        if accepted:
            self.plan, self.goal = prediction, target
            print("STREAM_PLAN,frame={},yaw_deg={:.1f},predict_ms={}".format(
                prediction["frame"], math.degrees(prediction["waypoint"][2]),
                prediction["predict_ms"]), flush=True)
        return accepted


def start_stream(ssh, geometry, identity, halt):
    if sys.platform == "win32" and not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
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
        control = None
        vision = None
        reason = None
        confirmed = False
        try:
            reader = AIReader()
            vision = VisionReader()
            control = ControlLoop(process, inbox, reader, geometry, identity, log, halt, vision)
            control.event("session", identity=identity, geometry=vars(geometry),
                          build=PC_BUILD, target_vision=True,
                          floor_projection=dict(calibrated=bool(ground.rows), horizon=ground.horizon,
                                                scale=ground.scale, bias=ground.bias),
                          half_corridor_m=control.motion.pass_route.rails,
                          end_clearance_m=control.motion.pass_route.tail)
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
            try:
                process.stdin.close()
            except OSError:
                pass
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
                if control is not None and control.vision is not None:
                    control.vision.close()
                elif vision is not None:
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
        if reason in BLOCKED_TEXT:
            raise RuntimeError(reason + ' · ' + BLOCKED_TEXT[reason])
        if reason in ("PLAN_EXPIRED", "CAMERA_VISION_STALE", "NO_CHECKED_CAMERA_WAYPOINT", "NO_FRESH_WAYPOINT"):
            raise RuntimeError(reason)
        print("FINISHED,"+reason, flush=True)
