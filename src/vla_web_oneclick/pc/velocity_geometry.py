"""Robot-relative mecanum kinematics and time-aligned wheel odometry."""
from collections import deque
from dataclasses import dataclass
import json
import math

TPR = (1090.0, 1088.0, 2539.3, 2538.3)  # Seen in the installed Hub encoder driver.
DEFAULT_BODY_WIDTH_MM = 220
DEFAULT_BODY_LENGTH_MM = 204
DEFAULT_SAFETY_MARGIN_MM = 35


@dataclass(frozen=True)
class Geometry:
    circumference_mm: int
    arm_mm: int
    body_width_mm: int = DEFAULT_BODY_WIDTH_MM
    body_length_mm: int = DEFAULT_BODY_LENGTH_MM
    safety_margin_mm: int = DEFAULT_SAFETY_MARGIN_MM
    geometry_estimated: bool = True


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_geometry(path):
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    keys = ("wheel_circumference_mm", "wheelbase_mm", "track_width_mm")
    dims = [values.get(key) for key in keys]
    if any(not _is_finite_number(size) for size in dims):
        raise ValueError("Điền ba kích thước đo thật trong robot_geometry.json (đơn vị mm).")
    circumference, length, width = dims
    if not (80 <= circumference <= 400 and 80 <= length <= 500 and 80 <= width <= 500):
        raise ValueError("Kích thước robot ngoài giới hạn cấu hình. Kiểm tra đơn vị mm.")

    optional_specs = (
        ("body_width_mm", DEFAULT_BODY_WIDTH_MM, 80, 800),
        ("body_length_mm", DEFAULT_BODY_LENGTH_MM, 80, 800),
        ("safety_margin_mm", DEFAULT_SAFETY_MARGIN_MM, 0, 200),
    )
    resolved = []
    estimated = False
    for key, default, lo, hi in optional_specs:
        raw = values.get(key)
        if raw is None:
            resolved.append(default)
            estimated = True
        else:
            if not _is_finite_number(raw) or not (lo <= raw <= hi):
                raise ValueError(f"Giá trị {key} trong robot_geometry.json không hợp lệ (đơn vị mm).")
            resolved.append(round(raw))

    body_width_mm, body_length_mm, safety_margin_mm = resolved
    return Geometry(
        circumference_mm=round(circumference),
        arm_mm=round((length + width) / 2),
        body_width_mm=body_width_mm,
        body_length_mm=body_length_mm,
        safety_margin_mm=safety_margin_mm,
        geometry_estimated=estimated,
    )


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c*x - s*y, s*x + c*y


class Odometry:
    def __init__(self, geometry):
        self.history = deque(maxlen=100)
        self.geometry = geometry
        self.ticks = None

    def add(self, at, ticks):
        pose = (0., 0., 0.)
        if self.history:
            if at <= self.history[-1][0]:
                return
            x, y, yaw = self.history[-1][1]
            distance = self.geometry.circumference_mm / 1000
            fl, fr, rl, rr = ((v-p)*distance/tpr for v,p,tpr in zip(ticks,self.ticks,TPR))
            forward = (fl+fr+rl+rr)/4
            left = (-fl+fr+rl-rr)/4
            turn = (-fl+fr-rl+rr)/(4*self.geometry.arm_mm/1000)
            dx, dy = rotate(forward, left, yaw + turn/2)
            pose = (x+dx, y+dy, yaw+turn)
        self.ticks = ticks
        self.history.append((at, pose))

    def at(self, at):
        if not self.history or not self.history[0][0] <= at <= self.history[-1][0]:
            return None
        older = self.history[0]
        for newer in self.history:
            if newer[0] == at:
                return newer[1]
            if newer[0] > at:
                fraction = (at-older[0])/(newer[0]-older[0])
                return tuple(a+fraction*(b-a) for a,b in zip(older[1], newer[1]))
            older = newer
        return self.history[-1][1]


def world_waypoint(origin, waypoint):
    dx, dy = rotate(*waypoint[:2], origin[2])
    return origin[0]+dx, origin[1]+dy, origin[2]+waypoint[2]


def world_trajectory(origin, waypoints):
    """Project a body-frame waypoint chunk (H=1..10) into the odom frame."""
    return tuple(world_waypoint(origin, wp) for wp in waypoints)


def velocity(pose, goal):
    """Track one local waypoint using body-frame error and a bounded velocity."""
    x, y = rotate(goal[0]-pose[0], goal[1]-pose[1], -pose[2])
    yaw = wrap(goal[2]-pose[2])
    vx, vy, w = (0 if abs(v) < tolerance else v/.45
                 for v,tolerance in ((x,.006),(y,.006),(yaw,.015)))
    # Preserve the ratios when any platform limit is reached.
    scale = max(1.0, math.hypot(vx,vy)/.12, abs(vy)/.08, abs(w)/.35)
    return tuple(round(1000*v/scale) for v in (vx, vy, w))
