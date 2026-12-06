"""Remember confirmed target rays in this run's encoder frame."""
from collections import deque
import math

from .obstacle_pass import CAMERA_FORWARD, FOCAL
from .velocity_geometry import wrap


def camera_xy(pose):
    x, y, yaw = pose
    return x + CAMERA_FORWARD*math.cos(yaw), y + CAMERA_FORWARD*math.sin(yaw)


def target_ray(pose, point):
    return wrap(pose[2] + math.atan((.5-point[0])*160/FOCAL))


class GoalMemory:
    def __init__(self):
        self.rays = deque(maxlen=10)
        self.last = self.position = None

    def update(self, frame, at, pose, bearing):
        if self.last and (frame <= self.last[0] or at <= self.last[1]):
            return
        origin = camera_xy(pose)
        self.last = frame, at, origin, bearing
        # Do not give a stationary camera ten votes in a distance estimate.
        if self.rays and math.dist(origin, self.rays[-1][0]) < .075:
            self.rays[-1] = (origin, bearing)
        else:
            self.rays.append((origin, bearing))
        self.position = self.intersection()

    def intersection(self):
        if len(self.rays) < 3:
            return None
        # Least-squares intersection of bearing lines. Collinear/near-parallel
        # views contribute a bearing only. Require actual sideways parallax.
        xx = yy = xy = bx = by = 0.
        for (x,y), a in self.rays:
            nx, ny = -math.sin(a), math.cos(a)
            b = nx*x + ny*y
            xx += nx*nx
            yy += ny*ny
            xy += nx*ny
            bx += nx*b
            by += ny*b
        det = xx*yy-xy*xy
        if det < .0035 * len(self.rays)**2:
            return None
        gx, gy = (yy*bx-xy*by)/det, (xx*by-xy*bx)/det
        (x0,y0), a0 = self.rays[0]
        if max(abs((x-x0)*math.sin(a0)-(y-y0)*math.cos(a0)) for (x,y),_ in self.rays) < .15:
            return None
        for (x,y), a in self.rays:
            dx, dy = gx-x, gy-y
            if not (.23 <= math.hypot(dx,dy) <= 5 and abs(wrap(math.atan2(dy,dx)-a)) < .15):
                return None
        return gx, gy

    def direction(self, pose):
        if not self.last:
            return None
        x, y = camera_xy(pose)
        if self.position is not None and math.dist((x,y), self.position) >= .18:
            return math.atan2(self.position[1]-y, self.position[0]-x)
        return self.last[3]
