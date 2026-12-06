"""Keep loaded mecanum turns stable between new LightNav observations."""
import math

from .chair_vision import point
from .velocity_geometry import velocity, wrap

ZERO = (0, 0, 0)
TURN_RATE = 320  # mrad/s, or about 19 wheel RPM with a 185 mm turning arm.
TARGET_CHECK_TURN_RATE = 245
SEARCH_TRANSLATE = 65  # mm/s
PASS_TRANSLATE = 75
SCAN_BEFORE_ADVANCE = math.radians(105)
AVOID_MAX_YAW = math.radians(48)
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
        if mode in ("BYPASS_TURN", "REACQUIRE"):
            self.axes = (0, 0, yaw)
        elif mode in ("TERRAIN_EXIT", "SEARCH_ADVANCE"):
            self.axes = (max(0, x), 0, 0)
        elif mode == "BYPASS_PASS":
            self.axes = limit((max(0, x), 0, yaw), PASS_TRANSLATE, 120)
        return tuple(round(value) for value in self.axes)


def travelled(origin, pose):
    return math.hypot(pose[0] - origin[0], pose[1] - origin[1])


class MotionPolicy:
    def __init__(self):
        self.mode = "WAIT"
        self.search_direction = 0
        self.search_yaw = None
        self.advance_origin = None
        self.advance_at = None
        self.advance_votes = 0
        self.last_seen = None
        self.target_heading = None
        self.confirmations = 0
        self.terrain = False
        self.scene_seq = None
        self.scene_at = None
        self.open_views = [0, 0, 0]
        self.blocked_views = 0
        self.last_blocked_at = None
        self.detour = None
        self.detour_side = 0
        self.side_closed_at = None
        self.tried_sides = set()
        self.turn_from_yaw = None
        self.entry_yaw = None
        self.pass_yaw = None
        self.pass_origin = None
        self.inner_clear_views = 0
        self.reacquire_at = None

    def reset_scan(self, pose):
        self.search_yaw = pose[2]
        self.advance_origin = None
        self.advance_votes = 0

    def terrain_event(self, blocked, pose):
        self.terrain = blocked
        self.open_views = [0, 0, 0]
        self.reset_scan(pose)
        if not blocked and self.detour:
            # The escape changed our location. Inspect the corridor again here.
            self.detour = "choose"
            self.detour_side = 0
            self.entry_yaw = pose[2]
            self.tried_sides.clear()
            self.side_closed_at = None

    def observe_scene(self, seq, scene, pose, at, chair=True):
        if seq == self.scene_seq:
            return
        if self.scene_at is None or at-self.scene_at > .45:
            self.open_views = [0, 0, 0]
            self.blocked_views = 0
        self.scene_at, self.scene_seq = at, seq
        self.open_views = [min(OPEN_VIEWS, n+1) if scene.lane_open(i) else 0
                           for i, n in enumerate(self.open_views)]
        blocked = chair and scene.bottle_ahead
        self.blocked_views = min(2, self.blocked_views + 1) if blocked else 0
        if blocked:
            self.last_blocked_at = at
        if self.detour == "pass":
            inner_lane = 2 if self.detour_side == 1 else 0
            self.inner_clear_views = (0 if scene.occupied(inner_lane) or blocked
                                      else min(3, self.inner_clear_views+1))
        if self.blocked_views >= 2 and self.detour in (None, "return", "pass"):
            if self.detour != "pass":
                self.entry_yaw = pose[2]
                self.tried_sides.clear()
                # If we see the same jug again while turning back to the chair,
                # continue past it on the selected side while that side is open.
                if self.detour is None:
                    self.detour_side = 0
                self.turn_from_yaw = pose[2]
            self.detour = "choose"
            self.side_closed_at = None
            self.reset_scan(pose)

    def set_plan(self, plan, scene, pose, now, capture_pose=None):
        hint = turn_hint(plan)
        visible = plan["visible"]
        suspect = scene and scene.blue_target
        target_seen = visible is True or (visible is None and scene is None)
        if target_seen and not suspect and not (scene and scene.bottle_ahead):
            self.confirmations += 1
            if self.search_direction and self.confirmations < 2:
                self.mode = "TARGET_CHECK"
                return True
            self.last_seen = now
            if self.detour in (None, "return") and self.confirmations >= 2:
                self.target_heading = (capture_pose or pose)[2] + plan["waypoint"][2]
            self.search_direction = 0
            self.reset_scan(pose)
            self.mode = "FOLLOW"
            return True

        self.confirmations = 0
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

    def bypass(self, plan, pose, now, scene):
        if self.detour == "return":
            if self.mode == "FOLLOW" and self.confirmations >= 2 and plan["at"] >= self.reacquire_at:
                self.detour = None
                return None
            heading = self.target_heading if self.target_heading is not None else self.entry_yaw
            error = wrap(heading - pose[2])
            if abs(error) <= .10 or now-self.reacquire_at >= 4:
                self.detour = None
                self.reset_scan(pose)
                return None
            return (0, 0, int(math.copysign(min(240, max(145, 650*abs(error))), error))), "REACQUIRE"
        if self.detour == "pass":
            if not self.open(1):
                if self.side_closed_at is None:
                    self.side_closed_at = now
                elif now-self.side_closed_at >= 1.2 and self.choose_side(scene, plan):
                    self.detour = "choose"
                    self.entry_yaw = pose[2]
                    self.detour_side = 0
                    self.tried_sides.clear()
                    self.side_closed_at = None
                return ZERO, "BYPASS_WAIT"
            self.side_closed_at = None
            distance = travelled(self.pass_origin, pose)
            clear_to_return = self.inner_clear_views >= 3 or not self.detour_side
            if (distance >= .30 and clear_to_return) or distance >= .48:
                self.detour = "return"
                self.reacquire_at = now
                return self.bypass(plan, pose, now, scene)
            error = wrap(self.pass_yaw - pose[2])
            return (PASS_TRANSLATE, 0, round(max(-110, min(110, error*600)))), "BYPASS_PASS"

        if self.open(1):
            if (not self.detour_side and self.mode == "FOLLOW" and self.confirmations >= 2
                    and self.last_blocked_at is not None and plan["at"] >= self.last_blocked_at):
                self.detour = None
                return None
            self.detour = "pass"
            self.inner_clear_views = 0
            self.pass_origin, self.pass_yaw = pose[:2], pose[2]
            return (PASS_TRANSLATE, 0, 0), "BYPASS_PASS"

        if not self.detour_side:
            self.detour_side = self.choose_side(scene, plan)
            self.turn_from_yaw = pose[2]
        side = self.detour_side
        if not side:
            return ZERO, "BYPASS_WAIT"
        at_limit = (side * (pose[2] - self.entry_yaw) >= AVOID_MAX_YAW or
                    side * (pose[2] - self.turn_from_yaw) < -.22)
        if not self.open(0 if side == 1 else 2) or at_limit:
            if self.side_closed_at is None:
                self.side_closed_at = now
            elif (now-self.side_closed_at >= 1.2 and -side not in self.tried_sides
                  and self.open(2 if side == 1 else 0)):
                self.tried_sides.add(side)
                self.detour_side = -side
                self.turn_from_yaw = pose[2]
                self.side_closed_at = None
            return ZERO, "BYPASS_WAIT"
        self.side_closed_at = None
        return (0, 0, side * 260), "BYPASS_TURN"

    def output(self, plan, pose, goal, now, live_scene):
        if self.terrain:
            if live_scene and self.open(1):
                return (80, 0, 0), "TERRAIN_EXIT", None
            return ZERO, "TERRAIN_WAIT_CLEAR", None
        if self.blocked_views == 1 and live_scene:
            return ZERO, "BYPASS_CHECK", None
        if live_scene and self.detour:
            result = self.bypass(plan, pose, now, live_scene)
            if result is not None:
                return result[0], result[1], None
        if self.blocked_views and live_scene:
            return ZERO, "BYPASS_CHECK", None

        mode = self.mode
        if mode == "TARGET_CHECK":
            return (0, 0, self.search_direction * TARGET_CHECK_TURN_RATE), mode, None
        if mode == "FOLLOW":
            return limit(velocity(pose, goal), 120, 430), mode, None
        if mode not in ("SEARCH_TURN", "SEARCH_MODEL"):
            return ZERO, "WAIT", None

        if self.advance_origin is not None:
            if (not self.open(1) or travelled(self.advance_origin, pose) >= .18
                    or now-self.advance_at > 4):
                self.reset_scan(pose)
            else:
                return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if (live_scene and self.search_yaw is not None and self.open(1)
                and abs(pose[2] - self.search_yaw) >= SCAN_BEFORE_ADVANCE):
            self.advance_origin, self.advance_at = pose[:2], now
            return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if mode == "SEARCH_TURN":
            return (0, 0, self.search_direction * TURN_RATE), mode, None
        axes = velocity(pose, goal)
        if live_scene and not self.open(1):
            side = self.choose_side(live_scene, plan)
            if side:
                self.search_direction = side
                self.mode = "SEARCH_TURN"
                return (0, 0, side*TURN_RATE), self.mode, None
            return ZERO, "SEARCH_WAIT_CLEAR", None
        axes = limit((max(0, axes[0]), axes[1], axes[2]), SEARCH_TRANSLATE, 220)
        return (ZERO if abs(axes[0]) < 15 else axes), mode, None
