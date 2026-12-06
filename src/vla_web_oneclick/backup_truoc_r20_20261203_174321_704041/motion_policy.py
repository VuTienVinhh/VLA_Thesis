"""Keep loaded mecanum turns stable between new LightNav observations."""
import math

from .chair_vision import EnteringObjects, point
from .goal_memory import GoalMemory, target_ray
from .velocity_geometry import velocity, wrap
from .obstacle_pass import ObstaclePass, SeenFloor, threat

ZERO = (0, 0, 0)
TURN_RATE = 320  # mrad/s, or about 19 wheel RPM with a 185 mm turning arm.
TARGET_CHECK_TURN_RATE = 245
SEARCH_TRANSLATE = 65  # mm/s
SCAN_BEFORE_ADVANCE = math.radians(105)
OPEN_VIEWS = 2


def turn_hint(prediction):
    affordance = prediction.get("apos")
    if affordance in (1297, 1298):
        return 1 if affordance == 1297 else -1
    x, y, yaw = prediction["waypoint"]
    free_point = point(affordance)
    side = free_point and abs(free_point[0] - .5) >= .32
    if abs(yaw) >= .14 and (math.hypot(x, y) <= .085 or side):
        return 1 if yaw > 0 else -1
    return 0


def limit(axes, translation, yaw):
    x, y, w = axes
    scale = max(1, math.hypot(x, y) / translation, abs(w) / yaw)
    return tuple(round(v / scale) for v in axes)


class CommandRamp:
    """Limit changes to the commands sent at successive PC control ticks."""
    DRIVE_ACCEL = 240  # mm/s², as a vector in the robot's body frame
    YAW_ACCEL = 760  # mrad/s²

    def __init__(self):
        self.axes = ZERO
        self.at = None

    def update(self, axes, now, run):
        dt = min(.12, max(0, now - self.at)) if self.at is not None else .08
        self.at = now
        if not run:
            self.axes = ZERO
            return ZERO

        x, y, yaw = self.axes
        dx, dy, dw = (target - old for target, old in zip(axes, self.axes))
        if dt:
            scale = max(1, math.hypot(dx, dy) / (self.DRIVE_ACCEL * dt))
            dyaw = self.YAW_ACCEL * dt
            self.axes = (x + dx/scale, y + dy/scale, yaw + min(dyaw, max(-dyaw, dw)))
        return tuple(round(value) for value in self.axes)

    def restrict(self, mode):
        x, y, yaw = self.axes
        if mode in ("REACQUIRE", "PASS_LOOK_LEFT", "PASS_LOOK_RIGHT", "SEARCH_TURN", "TARGET_CHECK"):
            self.axes = (0, 0, yaw)
        elif mode in ("PASS_FORWARD", "PASS_ALONG", "PASS_CREEP"):
            self.axes = (min(55, max(0, x)) if mode == "PASS_CREEP" else max(0,x),
                         0, max(-80, min(80, yaw)))
        elif mode in ("EXIT_LEFT", "EXIT_RIGHT"):
            side = 1 if mode == "EXIT_LEFT" else -1
            self.axes = (0, side*max(0, side*y), 0)
        elif mode in ("TERRAIN_EXIT", "SEARCH_ADVANCE"):
            self.axes = (max(0, x), 0, 0)
        return tuple(round(value) for value in self.axes)


def travelled(origin, pose):
    return math.hypot(pose[0] - origin[0], pose[1] - origin[1])


class MotionPolicy:
    def __init__(self, rails=.24, tail=.25):
        self.mode = "WAIT"
        self.search_direction = 0
        self.search_yaw = None
        self.advance_origin = None
        self.advance_at = None
        self.advance_votes = 0
        self.last_seen = None
        self.confirmations = 0
        self.terrain = False
        self.scene_seq = None
        self.entering = EnteringObjects()
        self.live_scene = None
        self.scene_at = None
        self.open_views = [0, 0, 0]
        self.pass_route = ObstaclePass(rails, tail)
        self.rejoin_heading = None
        self.pass_done_at = None
        self.memory = GoalMemory()
        self.target_bearing = None
        self.look_offsets = []
        self.look_since = None
        self.short_reason = None
        self.last_candidate = None
        self.target_frame_at = None
        self.stop_vote = None
        self.floor = SeenFloor()
        self.escape_side = None
        self.escape_at_pose = None
        self.escape_grant = None
        self.escape_forward_views = 0
        self.bind_direction = 0
        self.rolling_origin = None
        self.rolling_at = None

    def reset_scan(self, pose):
        self.search_yaw = pose[2]
        self.advance_origin = None
        self.advance_votes = 0

    def terrain_event(self, blocked, pose, now):
        if blocked:
            self.bind_direction = (self.search_direction if self.mode in ("SEARCH_TURN", "TARGET_CHECK")
                                   and not self.pass_route.stage else 0)
            self.rolling_origin = None
        elif self.bind_direction:
            self.rolling_origin = pose
            self.rolling_at = now
        self.terrain = blocked
        self.escape_side = None
        self.escape_at_pose = None
        self.escape_grant = None
        self.escape_forward_views = 0
        self.open_views = [0, 0, 0]
        self.reset_scan(pose)
        self.pass_route.reset_views()

    def relieve_search_turn(self, line, pose, now, scene):
        if (self.mode != 'SEARCH_TURN' or not self.search_direction or self.terrain
                or self.pass_route.stage or self.rolling_origin is not None
                or self.escape_forward_views < 2 or not self.pass_route.pivot_room(scene, self.search_direction)
                or (self.rolling_at is not None and now-self.rolling_at < 4.0)):
            return False
        wheels = line.split(',')[2:]
        if len(wheels) != 4:
            return False
        directed = []
        try:
            for field, name in zip(wheels, ('FL','FR','RL','RR')):
                label, values = field.split(':')
                target, speed, pwm = map(float, values.split('/'))
                if label != name or not 12 <= abs(target) <= 30 or not math.isfinite(speed):
                    return False
                directed.append((math.copysign(1, target)*speed, abs(pwm)))
        except ValueError:
            return False
        # Only unload a lagging rear wheel during an otherwise advancing
        # rotation. Opposite encoder motion and a whole-vehicle stall remain
        # with the Hub. A second report cannot retrigger the same maneuver.
        if (min(v for v,_ in directed) <= -2 or sum(v >= 5 for v,_ in directed) < 2
                or not any(-2 < v < 2 and pwm >= 30 for v,pwm in directed[2:])):
            return False
        self.rolling_origin, self.rolling_at = pose, now
        self.bind_direction = self.search_direction
        return True

    def observe_scene(self, seq, scene, pose, at, chair=True):
        if seq == self.scene_seq:
            return self.live_scene
        self.live_scene = scene = self.entering.update(scene, pose, at)
        if self.scene_at is None or at-self.scene_at > .45:
            self.open_views = [0, 0, 0]
            self.escape_forward_views = 0
            self.pass_route.reset_views()
        self.scene_at, self.scene_seq = at, seq
        self.open_views = [min(OPEN_VIEWS, n+1) if scene.lane_open(i) else 0
                           for i, n in enumerate(self.open_views)]
        short_clear, self.short_reason = self.pass_route.short_clear(scene, pose, .12)
        self.escape_forward_views = min(2, self.escape_forward_views+1) if short_clear else 0
        self.floor.observe(pose, scene, at)
        if chair and (not self.terrain or self.pass_route.stage):
            scanning = self.search_direction if self.mode in ("SEARCH_TURN", "TARGET_CHECK") else 0
            self.pass_route.observe(scene, pose, at, self.memory.direction(pose), scanning)
        return scene

    def stop_evidence(self, pred, scene, live, pose):
        # A goal STOP refers to the target at capture time. Establish a recent
        # track before the first vote and require a distinct camera frame.
        location = point(pred.get('opos'))
        if (scene is None or live is None or pose is None or not location
                or pred['visible'] is not True or scene.target_on_obstacle
                or self.terrain or self.pass_route.stage or self.pass_route.votes
                or self.rejoin_heading is not None
                or threat(scene, self.pass_route.rails) or threat(live, self.pass_route.rails)):
            self.stop_vote = None
            return False, 'OBSTACLE_OR_TARGET_UNVERIFIED'
        bearing = target_ray(pose, location)
        previous = self.stop_vote
        if previous and (0 < pred['at']-previous[0] <= 1.65 and pred['frame']>previous[1]
                         and abs(wrap(bearing-previous[2])) < .23):
            self.stop_vote = None
            return True, 'TWO_TARGET_STOPS'
        if (self.mode == 'FOLLOW' and self.confirmations >= 2 and self.target_frame_at is not None
                and 0 <= pred['at']-self.target_frame_at <= 1.65 and self.target_bearing is not None
                and abs(wrap(bearing-self.target_bearing)) < .38):
            self.stop_vote = (pred['at'], pred['frame'], bearing)
            return False, 'WAIT_SECOND_TARGET_STOP'
        self.stop_vote = None
        return False, 'NO_RECENT_TARGET_TRACK'

    def set_plan(self, plan, scene, pose, now, capture_pose=None):
        self.stop_vote = None
        if self.rejoin_heading is not None and plan['at'] <= self.pass_done_at:
            # A late result captured during the pass cannot confirm reacquisition.
            return True
        hint = turn_hint(plan)
        visible = plan["visible"]
        suspect = scene and scene.target_on_obstacle
        target_seen = visible is True or (visible is None and scene is None)
        where = point(plan.get('opos'))
        capture = capture_pose or pose
        observed_bearing = target_ray(capture, where) if where else None
        # Ignore physical occluders for memory even if the model still points
        # at a real chair behind them. Continue consuming fresh plans in a pass.
        occluded = bool(self.pass_route.stage or self.pass_route.votes or
                        (scene and threat(scene, self.pass_route.rails)))
        if self.rejoin_heading is not None and observed_bearing is not None:
            expected = self.memory.direction(capture)
            if expected is not None and abs(wrap(observed_bearing-expected)) > math.radians(65):
                suspect = True
        if target_seen and not suspect and not occluded:
            if observed_bearing is not None:
                previous = self.last_candidate
                if previous and (plan['at']-previous[0] > 1.8 or
                                 abs(wrap(observed_bearing-previous[1])) > .36):
                    self.confirmations = 0
                self.last_candidate = plan['at'], observed_bearing
            self.confirmations += 1
            if (self.search_direction or self.rejoin_heading is not None) and self.confirmations < 2:
                self.mode = "TARGET_CHECK"
                return True
            self.last_seen = now
            self.rolling_origin = None
            if self.confirmations >= 2 and observed_bearing is not None:
                self.target_frame_at = plan['at']
                self.target_bearing = observed_bearing
                self.memory.update(plan['frame'], plan['at'], capture, observed_bearing)
            self.search_direction = 0
            self.reset_scan(pose)
            self.mode = "FOLLOW"
            return True

        self.confirmations = 0
        self.last_candidate = None
        if occluded and self.pass_route.stage:
            # Pass geometry owns the axes until the complete footprint clears.
            return True
        if (self.mode == "FOLLOW" and not suspect and self.last_seen is not None
                and now-self.last_seen < .95):
            x, y, yaw = plan["waypoint"]
            return not hint and x >= .045 and abs(y) <= .045 and abs(yaw) <= .12
        if self.search_yaw is None:
            self.search_yaw = pose[2]
        if hint:
            self.advance_votes = 0
            self.search_direction = self.search_direction or hint
        else:
            free_point = point(plan.get("apos"))
            x, y, yaw = plan["waypoint"]
            advance = (x >= .055 and abs(yaw) < .12 and abs(y) <= .05 and free_point
                       and (scene is None or scene.clear_floor(free_point[0])))
            self.advance_votes = self.advance_votes + 1 if advance else 0
            if self.advance_votes >= 2:
                self.search_direction = 0
        self.mode = "SEARCH_TURN" if self.search_direction else "SEARCH_MODEL"
        return True

    def open(self, lane):
        return self.open_views[lane] >= OPEN_VIEWS

    def choose_side(self, scene, plan):
        available = [sign for sign, lane in ((1, 0), (-1, 2)) if self.open(lane)]
        if not available:
            return 0
        free = point(plan.get("apos"))
        model_side = 1 if free and free[0] < .38 else -1 if free and free[0] > .62 else 0
        return max(available, key=lambda sign: scene.floor_coverage[0 if sign == 1 else 2]
                   + (.06 if sign == model_side else 0))

    def terrain_output(self, live, pose):
        route = self.pass_route
        if not live:
            return ZERO, 'TERRAIN_WAIT_CLEAR', None
        hit = threat(live, route.rails)
        clear_front = self.escape_forward_views >= 2
        if self.escape_side is None:
            if clear_front:
                self.escape_side = 0
            else:
                sides = (route.side,) if route.side else ((-1, 1) if hit and hit[1] > 0 else (1, -1))
                for side in sides:
                    if (self.open(0 if side == 1 else 2) and not (hit and side*hit[1] > .04)
                            and self.floor.allows_side_exit(pose, side, route.rails, route.tail)):
                        self.escape_side = side
                        self.escape_at_pose = pose
                        self.escape_grant = self.scene_at
                        break
        if self.escape_side == 0 and clear_front:
            return (80, 0, 0), 'TERRAIN_EXIT', None
        side = self.escape_side
        if side and self.floor.allows_side_exit(self.escape_at_pose, side, route.rails, route.tail):
            self.escape_grant = self.scene_at
        if (side and self.open(0 if side==1 else 2)
                and travelled(self.escape_at_pose, pose) < .16
                and abs(wrap(pose[2]-self.escape_at_pose[2])) < .18
                and self.scene_at-self.escape_grant <= 2.4
                and not (hit and side*hit[1] > .04)):
            return (0, side*62, 0), ('EXIT_LEFT' if side==1 else 'EXIT_RIGHT'), None
        return ZERO, 'TERRAIN_WAIT_CLEAR', None

    def route_output(self, pose, now, live):
        route = self.pass_route
        target = route.entry_target
        side = route.side
        old_entry = route.entry
        result = route.command(live, pose, now)
        if result and result[1] in ('PASS_COMPLETE', 'OBSTACLE_REMOVED'):
            self.pass_done_at = now
            direction = self.memory.direction(pose)
            self.rejoin_heading = (direction if direction is not None else
                                   target if target is not None else old_entry[2])
            # If translation made a bearing-only estimate imprecise, first
            # look back towards the original track, then to its other side.
            first = -(side or 1)
            self.look_offsets = [first*.46, -first*.46] if direction is not None else []
            self.look_since = None
            self.last_candidate = None
            self.confirmations = 0
            self.target_frame_at = None
            self.reset_scan(pose)
        return result

    def can_look_after_stop(self, pred, now):
        return (pred['visible'] is False and self.rejoin_heading is not None
                and self.memory.last is not None and not self.pass_route.stage and not self.terrain
                and self.pass_done_at < pred['at'] <= now and now-self.pass_done_at <= 14.)

    def reacquire(self, plan, pose, now, live, look_only=False):
        if self.rejoin_heading is None:
            return None
        if plan['at'] <= self.pass_done_at:
            return ZERO, 'WAIT_NEW_VIEW'
        if not look_only and self.mode == 'FOLLOW' and self.confirmations >= 2:
            self.rejoin_heading = None
            return None
        error = wrap(self.rejoin_heading-pose[2])
        if abs(error) > .12:
            sign = 1 if error > 0 else -1
            if live is None or not self.pass_route.pivot_room(live,sign):
                return ZERO, 'PASS_LOOK_BLOCKED'
            return (0,0,sign*230), 'REACQUIRE'
        if self.look_since is None:
            self.look_since = now
        if now-self.look_since < 1.25:
            return ZERO, 'WAIT_NEW_VIEW'
        if self.look_offsets:
            base = self.memory.direction(pose)
            self.rejoin_heading = (base if base is not None else self.rejoin_heading) + self.look_offsets.pop(0)
            self.look_since = None
            return ZERO, 'WAIT_NEW_VIEW'
        self.rejoin_heading = None
        self.reset_scan(pose)
        return None

    def output(self, plan, pose, goal, now, live_scene):
        if self.terrain:
            return self.terrain_output(live_scene, pose)
        if live_scene:
            result = self.route_output(pose, now, live_scene)
            if result:
                return result[0], result[1], None
            # The model can reacquire the chair on the same tick an old
            # search pivot yields to forward motion. Check that frame before
            # the next camera vote can open a bypass.
            if self.mode in ("FOLLOW", "SEARCH_MODEL") and threat(live_scene, self.pass_route.rails):
                return ZERO, "BYPASS_CHECK", None
        reorient = self.reacquire(plan, pose, now, live_scene)
        if reorient:
            return reorient[0], reorient[1], None

        mode = self.mode
        if (mode in ("SEARCH_TURN", "TARGET_CHECK", "SEARCH_MODEL") and live_scene
                and self.pass_route.sweep_obstructed(live_scene)):
            return ZERO, "PASS_LOOK_BLOCKED", None
        if mode == "TARGET_CHECK":
            return (0, 0, self.search_direction * TARGET_CHECK_TURN_RATE), mode, None
        if mode == "FOLLOW":
            return limit(velocity(pose, goal), 120, 430), mode, None
        if mode not in ("SEARCH_TURN", "SEARCH_MODEL"):
            return ZERO, "WAIT", None

        ahead_open = (self.open(1) and live_scene and live_scene.short_path_open()
                      and threat(live_scene, self.pass_route.rails) is None)
        if self.advance_origin is not None:
            if (not ahead_open or travelled(self.advance_origin, pose) >= .18
                    or now-self.advance_at > 4):
                self.reset_scan(pose)
            else:
                return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if (ahead_open and self.search_yaw is not None
                and abs(pose[2] - self.search_yaw) >= SCAN_BEFORE_ADVANCE):
            self.advance_origin, self.advance_at = pose[:2], now
            return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if mode == "SEARCH_TURN":
            if self.rolling_origin is not None:
                if (self.escape_forward_views < 2 and live_scene and live_scene.short_path_open()
                        and 0 <= now-self.rolling_at <= .45):
                    return ZERO, "WAIT_NEW_VIEW", None
                if (self.bind_direction == self.search_direction and self.escape_forward_views >= 2
                        and live_scene and self.pass_route.pivot_room(live_scene, self.bind_direction)
                        and now-self.rolling_at < 1.8
                        and travelled(self.rolling_origin, pose) < .12
                        and abs(pose[2]-self.rolling_origin[2]) < .38):
                    return (80, 0, self.bind_direction*205), "SEARCH_ROLL", None
                self.rolling_origin = None
            return (0, 0, self.search_direction * TURN_RATE), mode, None
        axes = velocity(pose, goal)
        if live_scene and not self.open(1):
            side = self.choose_side(live_scene, plan)
            if side:
                self.search_direction = side
                self.mode = "SEARCH_TURN"
                return (0, 0, side*TURN_RATE), self.mode, None
            if self.search_direction:
                side = self.search_direction
            else:
                side = 1 if live_scene.near_floor[0] >= live_scene.near_floor[2] else -1
            if self.pass_route.pivot_room(live_scene, side):
                self.search_direction, self.mode = side, "SEARCH_TURN"
                return (0, 0, side*TURN_RATE), self.mode, None
            return ZERO, "SEARCH_WAIT_CLEAR", None
        axes = limit((max(0, axes[0]), axes[1], axes[2]), SEARCH_TRANSLATE, 220)
        return (ZERO if abs(axes[0]) < 15 else axes), mode, None
