"""Remember confirmed target rays in this run's encoder frame."""
from collections import deque
import math

from .chair_vision import point
from .obstacle_pass import observations
from .passage_geometry import CAMERA_FORWARD, FOCAL
from .velocity_geometry import rotate, wrap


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


    def viewpoints(self, pose, obstacle_xy, radius):
        """Directions to inspect from the new pose if range was unobservable."""
        if self.last is None:
            return []
        if self.position is not None or obstacle_xy is None:
            return [self.direction(pose)]
        _,_,(ox,oy),ray = self.last
        depth,offset = rotate(obstacle_xy[0]-ox,obstacle_xy[1]-oy,-ray)
        if depth<=0 or abs(offset)>radius+.35:
            return [ray]
        cx,cy = camera_xy(pose)
        def view(z):
            return math.atan2(oy+z*math.sin(ray)-cy,ox+z*math.cos(ray)-cx)
        # Only search bearings, never send these hypothetical ranges as goals.
        near = view(depth+radius+.20)
        return [wrap(ray+.5*wrap(near-ray)),near,ray]


class GoalSupport:
    """Associate a grounded object with the model pointer in this mission only."""
    def __init__(self):
        self.anchor = self.candidate = self.signature = None

    @staticmethod
    def world(box,pose):
        x,y = rotate(*box[:2],pose[2])
        return pose[0]+x,pose[1]+y

    @staticmethod
    def alike(a,b):
        return a is not None and b is not None and sum(abs(x-y) for x,y in zip(a,b)) < .36

    def matching(self,scene,pose):
        if self.anchor is None or scene is None or pose is None:
            return None
        matches = []
        for image,box,sig in zip(scene.supports,observations(scene),scene.support_colours):
            d = math.dist(self.world(box,pose),self.anchor)
            if d <= .16 and not box[3] and image not in scene.entered and self.alike(sig,self.signature):
                matches.append((d,box))
        return min(matches,default=(None,None))[1]

    def vote(self,pred,scene,pose,memory,passing):
        location = point(pred.get('opos'))
        if scene is None or pose is None or not location or pred['visible'] is not True:
            self.candidate = None
            return None
        col,row = 160*location[0],120*location[1]
        matches = []
        for img,box,sig in zip(scene.supports,observations(scene),scene.support_colours):
            lo,hi,base = img
            if (box[3] or img in scene.entered or not lo-1<=col<=hi+1 or
                    not max(0,base-2.25*(hi-lo)) <= row <= base+1):
                continue
            xy = self.world(box,pose)
            if self.anchor:
                if math.dist(xy,self.anchor)>.17 or not self.alike(sig,self.signature):
                    continue
            elif memory.last:
                # A new foreground item on the old bearing is not evidence of
                # the old target's depth. Require independent parallax here.
                if memory.position is None or math.dist(xy,memory.position)>.18 or passing:
                    continue
            elif passing:
                continue
            matches.append((abs((lo+hi)*.5-col),xy,box,sig))
        if not matches:
            self.candidate = None
            return None
        _,xy,box,sig = min(matches,key=lambda m:m[0])
        prev = self.candidate
        if self.anchor or (prev and 0 < pred['at']-prev[0] <= 1.8 and
                           pred['frame']>prev[1] and math.dist(prev[2],xy)<.15 and self.alike(sig,prev[3])):
            self.anchor = xy if self.anchor is None else tuple(.65*p+.35*q for p,q in zip(self.anchor,xy))
            self.signature = sig
        self.candidate = pred['at'],pred['frame'],xy,sig
        return box if self.anchor is not None else None
