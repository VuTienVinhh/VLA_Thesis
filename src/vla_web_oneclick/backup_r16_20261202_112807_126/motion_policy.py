"""Keep loaded mecanum turns stable between new LightNav observations."""
import math

from .chair_vision import point
from .velocity_geometry import velocity

ZERO = (0, 0, 0)
TURN_RATE = 320  # mrad/s, or about 19 wheel RPM with a 185 mm turning arm.
TARGET_CHECK_TURN_RATE = 245
SEARCH_TRANSLATE = 65  # mm/s
PASS_TRANSLATE = 50  # mm/s when LightNav proposes moving past a detected bottle
SCAN_LIMIT_SECONDS = 36
SCAN_LIMIT_RADIANS = math.radians(405)
OBSTACLE_WAIT_SECONDS = 4
OBSTACLE_TURN_RADIANS = math.radians(65)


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
        if mode == "BOTTLE_TURN":
            self.axes = (0, 0, yaw)
        elif mode == "BOTTLE_PASS":
            self.axes = limit((max(0, x), y, yaw), PASS_TRANSLATE, 160)
        return tuple(round(value) for value in self.axes)


class MotionPolicy:
    def __init__(self):
        self.mode = "WAIT"
        self.search_direction = 0
        self.search_started = None
        self.search_yaw = None
        self.last_seen = None
        self.confirmations = 0
        self.advance_votes = 0
        self.last_bottle = None
        self.bottle_yaw = None
        self.pass_started = None
        self.wait_started = None

    def observe_bottle(self, pose, now):
        if self.last_bottle is None:
            self.bottle_yaw = pose[2]
        self.last_bottle = now
        self.pass_started = None

    def set_plan(self, plan, scene, pose, now):
        """Choose how to track a fresh waypoint. Return whether to replace the goal."""
        hint = turn_hint(plan)
        visible = plan["visible"]
        if scene and scene.bottle_ahead and self.last_bottle is None:
            self.observe_bottle(pose, now)
        if scene and scene.blue_target:
            self.confirmations = 0
            self.advance_votes = 0
            self.mode = "TARGET_SUSPECT"
            return True
        if visible is not False:
            self.confirmations += 1
            if self.search_direction and self.confirmations < 2:
                self.mode = "TARGET_CHECK"
                return True
            self.last_seen = now
            self.search_direction = 0
            self.search_started = None
            self.advance_votes = 0
            self.mode = "FOLLOW"
            return True
        self.confirmations = 0
        if self.mode == "FOLLOW" and self.last_seen is not None and now - self.last_seen < .95:
            # Keep the mode through one missed sighting. A new, nearly straight
            # waypoint can still be tracked without carrying an older goal.
            x, y, yaw = plan["waypoint"]
            return not hint and x >= .045 and abs(y) <= .045 and abs(yaw) <= .12
        if self.search_started is None:
            self.search_started = now
            self.search_yaw = pose[2]
        if hint:
            self.advance_votes = 0
            self.search_direction = self.search_direction or hint
        else:
            # One straight proposal can be a transient between two turn plans.
            # Require two fresh results before leaving a turn to drive forward.
            free_point = point(plan.get("apos"))
            x, y, yaw = plan["waypoint"]
            advance = (x >= .055 and abs(yaw) < .12 and abs(y) <= .05 and free_point
                       and (scene is None or scene.clear_floor(free_point[0])))
            self.advance_votes = self.advance_votes + 1 if advance else 0
            if self.advance_votes >= 2:
                self.search_direction = 0
        self.mode = "SEARCH_TURN" if self.search_direction else "SEARCH_MODEL"
        return True

    def output(self, plan, pose, goal, now, live_scene):
        if self.search_started is not None and (
                now - self.search_started >= SCAN_LIMIT_SECONDS or
                abs(pose[2] - self.search_yaw) >= SCAN_LIMIT_RADIANS):
            return ZERO, "SEARCH_TIMEOUT", "SEARCH_TIMEOUT"
        if live_scene and live_scene.bottle_ahead:
            self.observe_bottle(pose, now)

        axes = ZERO
        mode = self.mode
        if mode == "SEARCH_TURN":
            axes = (0, 0, self.search_direction * TURN_RATE)
        elif mode == "TARGET_CHECK":
            axes = (0, 0, self.search_direction * TARGET_CHECK_TURN_RATE)
        elif mode in ("FOLLOW", "SEARCH_MODEL"):
            axes = limit(velocity(pose, goal), 120, 430)
            if mode == "SEARCH_MODEL":
                axes = limit((max(0, axes[0]), axes[1], axes[2]), SEARCH_TRANSLATE, 220)
                if abs(axes[0]) < 15:
                    axes = ZERO

        reason = None
        if self.last_bottle is not None and mode != "TARGET_SUSPECT":
            free_point = point(plan.get("apos"))
            can_turn = abs(pose[2] - self.bottle_yaw) < OBSTACLE_TURN_RADIANS
            if mode == "FOLLOW" and turn_hint(plan):
                axes = (0, 0, turn_hint(plan) * TURN_RATE)
            if (axes[2] and not axes[0] and not axes[1] and can_turn
                    and mode != "TARGET_CHECK"):
                mode = "BOTTLE_TURN"
            elif (axes[0] > 0 and free_point and live_scene and not live_scene.bottle_ahead
                    and live_scene.clear_floor(free_point[0]) and live_scene.clear_floor(.5)
                    and plan["at"] >= self.last_bottle and now - self.last_bottle >= .35):
                # LightNav provides the new waypoint. Do not create a blind side-step.
                axes = limit(axes, PASS_TRANSLATE, 160)
                mode = "BOTTLE_PASS"
                self.pass_started = now if self.pass_started is None else self.pass_started
                if now - self.pass_started >= 1 and self.mode == "FOLLOW":
                    self.last_bottle = None
                    self.pass_started = None
            else:
                axes = ZERO
                if mode != "TARGET_CHECK":
                    mode = "BOTTLE_WAIT"
            if mode != "BOTTLE_PASS":
                self.pass_started = None
        if mode in ("BOTTLE_WAIT", "TARGET_SUSPECT"):
            self.wait_started = now if self.wait_started is None else self.wait_started
            if now - self.wait_started >= OBSTACLE_WAIT_SECONDS:
                reason = "OBSTACLE_NO_CLEAR_WAYPOINT" if mode == "BOTTLE_WAIT" else "TARGET_UNVERIFIED"
        else:
            self.wait_started = None
        return axes, mode, reason
