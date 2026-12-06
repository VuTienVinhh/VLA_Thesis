"""Face and drive around a tracked obstacle in the entry odometry frame."""
import json
import math
from pathlib import Path

from .velocity_geometry import rotate, wrap

ZERO = (0, 0, 0)
FOCAL = 94.0                 # working pixels, empirical on the installed view
HORIZON = 51.0
GROUND_SCALE = 14.0          # px*m, estimated from base motion in the supplied clips
CAMERA_FORWARD = .10         # assumed offset from odometry origin, metres
MARGIN = .10                 # includes projection and wheel-slip allowance


def footprint():
    # Use the user's measured axle and track, not their average turning arm.
    # Wheel centres exclude tyre width, bumper, camera and wiring.
    data = json.loads((Path(__file__).resolve().parents[1]/'robot_geometry.json').read_text('utf-8-sig'))
    track, wheelbase = (data[k] for k in ('track_width_mm', 'wheelbase_mm'))
    if any(type(v) not in (float, int) or not 80 <= v <= 500 for v in (track, wheelbase)):
        raise ValueError('INVALID_CHASSIS_DIMENSIONS')
    return max(.21, track/2000+.045+MARGIN), max(.22, wheelbase/2000+.055+MARGIN)


def observations(scene):
    return project_boxes(scene.supports, scene.ground_supports)


def project_boxes(intervals, compact=()):
    boxes = []
    for left, right, bottom in intervals:
        # Floor intersection, not an assumed bottle diameter; clipped boxes
        # still veto a side even though their centre is incomplete.
        z = max(.23, min(2.2, GROUND_SCALE/max(5, bottom-HORIZON)))
        front = z + CAMERA_FORWARD
        yl, yr = (80-left)*z/FOCAL, (80-right)*z/FOCAL
        boxes.append((front, (yl+yr)/2, max(.032 if (left,right,bottom) in compact else .055, (yl-yr)/2), left <= 2 or right >= 158))
    return boxes


def threat(scene, half_width, ahead=1.18):
    close = [o for o in observations(scene)
             if o[0]-o[2] <= ahead and abs(o[1])-o[2] <= half_width]
    return min(close, key=lambda o: o[0], default=None)


class ObstaclePass:
    def __init__(self, rails, tail):
        self.rails, self.tail = rails, tail
        self.sweep = math.hypot(rails, tail)
        self.finish()

    def finish(self):
        self.stage = self.waypoint = None
        self.entry = self.entry_target = self.center = self.seen_at = None
        self.radius = 0.
        self.side = self.votes = 0
        self.candidate = None
        self.side_views = [0, 0, 0]
        self.look_views = {-1: 0, 1: 0}
        self.forward_views = 0
        self.tried = set()
        self.wider = set()
        self.blocked_at = None
        self.has_driven = False
        self.removed_views = 0
        self.creep_views = 0
        self.creep_start = None
        self.probe_goal = None
        self.probed = set()
        self.secondary = []

    def relative(self, pose):
        return rotate(pose[0]-self.entry[0], pose[1]-self.entry[1], -self.entry[2])

    def as_local(self, obstacle, pose):
        dx, dy = rotate(*obstacle[:2], pose[2]-self.entry[2])
        x, y = self.relative(pose)
        return x+dx, y+dy

    def body_obstacle(self, pose):
        x, y = self.relative(pose)
        return rotate(self.center[0]-x, self.center[1]-y, self.entry[2]-pose[2])

    def reset_views(self):
        self.votes = self.forward_views = self.removed_views = self.creep_views = 0
        self.side_views = [0, 0, 0]
        self.look_views = {-1: 0, 1: 0}

    def pivot_room(self, scene, direction, pose=None):
        # The footprint can sweep farther than its half-width in a turn.
        lane = 0 if direction > 0 else 1
        if self.stage and pose is not None:
            x,y = self.relative(pose)
            if any(math.hypot(sx-x,sy-y)-r <= self.sweep+.02 for sx,sy,r,_ in self.secondary):
                return False
        return (scene.pivot_floor[lane] >= .74 and scene.pivot_floor[1-lane] >= .58
                and not self.sweep_obstructed(scene))

    def sweep_obstructed(self, scene):
        return any(math.hypot(x, y)-radius <= self.sweep+.02
                   for x, y, radius, _ in observations(scene))

    def observe(self, scene, pose, now, last_target, scanning=False):
        hit = threat(scene, self.rails)
        for lane in (0, 2):
            self.side_views[lane] = (min(3, self.side_views[lane]+1)
                                    if scene.near_floor[lane] >= .72 else 0)
            side = 1 if lane == 0 else -1
            self.look_views[side] = min(2,self.look_views[side]+1) if self.pivot_room(scene,side,pose) else 0
        # This grants only a short segment along the CURRENT camera axis.
        # The next image can revoke it immediately.
        clear = scene.short_path_open() and threat(scene, self.rails, self.tail+.32) is None
        self.forward_views = min(3, self.forward_views+1) if clear else 0
        checked, _ = self.short_clear(scene, pose, .17)
        self.creep_views = min(3,self.creep_views+1) if (
            checked and scene.near_floor[1] >= .74 and min(scene.near_floor) >= .54) else 0
        if self.stage is None:
            # While already rotating, a distant jug does not obstruct the
            # swept chassis. Re-evaluate when a new intent includes travel.
            if scanning and hit and self.pivot_room(scene, scanning, pose):
                hit = None
            if hit is None:
                self.votes, self.candidate = 0, None
                return
            if self.candidate is None or math.dist(hit[:2], self.candidate[:2]) > .26:
                self.votes = 0
            self.candidate = hit
            self.votes += 1
            if self.votes < 2:
                return
            self.entry, self.entry_target = pose, last_target
            self.center = hit[:2]
            # A detector box can cover just the blue label. Allow another
            # 5 cm per side plus a lower bound for this trial's large jug.
            compact = any(abs(f-hit[0]) < .03 and abs(y-hit[1]) < .035
                          for f,y,_,_ in project_boxes(scene.ground_supports))
            self.radius = max(.09 if compact else .14, hit[2]+.05)
            self.seen_at, self.stage = now, 'choose'
        candidates = [(math.dist(self.as_local(o, pose), self.center), o)
                      for o in observations(scene) if not o[3]]
        # Keep the other visible objects in the entry frame while turning.
        # An obstacle just outside the lens can still lie in the wheel path.
        self.secondary = [o for o in self.secondary if now-o[3] < 14.]
        for delta,o in candidates:
            if delta <= .27:
                continue
            px,py = self.as_local(o,pose)
            self.secondary = [v for v in self.secondary if math.hypot(v[0]-px,v[1]-py) > .18]
            self.secondary.append((px,py,o[2]+.04,now))
        self.secondary = self.secondary[-10:]
        matched = False
        if candidates:
            distance, obs = min(candidates, key=lambda pair: pair[0])
            if distance <= .27:
                matched = True
                self.seen_at = now
                # Settle the estimate at entry. While turning, a clipped
                # label must not move the world-frame target with the camera.
                if self.stage == 'choose':
                    mx, my = self.as_local(obs, pose)
                    self.center = (.8*self.center[0]+.2*mx, .8*self.center[1]+.2*my)
                    self.radius = max(self.radius, obs[2]+.05)
        # Cancel a bypass only if the tracked base itself is visible as bare
        # floor again on several fresh images. An off-screen jug is retained.
        self.removed_views = self.removed_views+1 if (
            not matched and self.base_now_floor(scene, pose)) else 0

    def base_now_floor(self, scene, pose):
        x, y = self.body_obstacle(pose)
        z = x-CAMERA_FORWARD
        if z <= .20:
            return False
        col, row = 80-FOCAL*y/z, HORIZON+GROUND_SCALE/z
        half = min(14., FOCAL*self.radius/z)
        if not (10+half < col < 150-half and 67 < row < 83):
            return False
        # Probe above the old base where the body used to occlude the tile.
        return all(any(abs(c-t) <= 3 and abs(r-(row-3)) <= 2 for c,r in scene.floor_points)
                   for t in (col-half*.55, col, col+half*.55))

    def matches_stop_frame(self, scene, pose, now):
        if not self.stage or pose is None or self.seen_at is None or now-self.seen_at >= 1.1:
            return False
        return any(math.dist(self.as_local(obs, pose), self.center) <= .27
                   for obs in project_boxes(scene.supports + scene.faces))

    def occluded_during_pass(self, pose):
        if pose is None or self.stage not in ('flank','along') or self.entry_target is None:
            return False
        dx,dy = self.body_obstacle(pose)
        # The obstacle was paired to this route. A new negative target result
        # can authorise only this geometric maneuver while its base is off-screen.
        return dx < CAMERA_FORWARD+.15 or abs(dy) > .83*(dx-CAMERA_FORWARD)

    def set_waypoint(self, pose, side):
        x, y = self.relative(pose)
        dx, dy = self.center[0]-x, self.center[1]-y
        distance = math.hypot(dx, dy)
        envelope = self.sweep+self.radius+.035
        if distance <= envelope:
            return False
        extra_angle = .26 if side in self.wider else .08
        heading = math.atan2(dy, dx)+side*(math.asin(envelope/distance)+extra_angle)
        lateral = side*math.sin(heading)
        if lateral < .10:
            return False
        length = max(distance*math.cos(heading-math.atan2(dy, dx))+.12,
                     (envelope+.09+side*dy)/lateral)
        self.waypoint = x+length*math.cos(heading), y+length*math.sin(heading)
        self.probe_goal = None
        self.side, self.stage = side, 'flank'
        self.forward_views = 0
        self.blocked_at = None
        return True

    def wait_or_look_other_side(self, pose, now, mode):
        if self.blocked_at is None:
            self.blocked_at = now
        x, y = self.relative(pose)
        at_entry = not self.has_driven and math.hypot(x, y) < .06
        before_flank = self.stage == 'flank' and x < self.center[0]
        if (mode == 'PASS_WAIT_CLEAR' and self.probe_goal is None and before_flank and now-self.blocked_at >= .70
                and self.side not in self.wider):
            self.wider.add(self.side)
            if self.set_waypoint(pose, self.side):
                self.creep_start = None
                return ZERO, mode
        if now-self.blocked_at >= 1.2 and at_entry and self.side and not self.tried:
            self.tried.add(self.side)
            self.side, self.stage, self.waypoint = 0, 'choose', None
            self.blocked_at = None
        return ZERO, mode

    def short_clear(self, scene, pose, length):
        # The nearest visible strip is evidence only for a short move. Also
        # veto any projected occupied volume, including objects now off camera.
        if min(scene.step_floor) < .82:
            return False, "NEAR_TILE_UNKNOWN"
        if threat(scene, self.rails, self.tail+length+.055):
            return False, "LIVE_OBJECT_IN_STEP"
        if self.stage:
            dx,dy = self.body_obstacle(pose)
            if -self.tail-self.radius < dx < self.tail+length+.055+self.radius and abs(dy)<self.rails+self.radius:
                return False, "TRACKED_OBJECT_IN_STEP"
            if self.other_in_path(pose, 0., length):
                return False, "SECOND_OBJECT_IN_STEP"
        return True, "CLEAR_SHORT_FOOTPRINT"

    def other_in_path(self, pose, turn, length):
        x, y = self.relative(pose)
        for sx,sy,r,_ in self.secondary:
            dx,dy = rotate(sx-x,sy-y,self.entry[2]-pose[2]-turn)
            if -self.tail-r <= dx <= self.tail+length+r and abs(dy) <= self.rails+r:
                return True
        return False

    def try_probe(self, scene, pose):
        x,y = self.relative(pose)
        dx,dy = self.body_obstacle(pose)
        left_first = scene.near_floor[0] + scene.floor_coverage[0] >= scene.near_floor[2] + scene.floor_coverage[2]
        for side in ((1,-1) if left_first else (-1,1)):
            if side in self.probed or not self.pivot_room(scene,side,pose):
                continue
            angle = side*.45
            u,v = rotate(dx,dy,-angle)
            gap = math.hypot(u-min(.20,max(0.,u)),v)-self.sweep-self.radius
            if gap < .018 or self.other_in_path(pose,angle,.18):
                continue
            self.probed.add(side)
            a = pose[2]-self.entry[2]+angle
            self.probe_goal = (x+.20*math.cos(a),y+.20*math.sin(a))
            self.forward_views = self.creep_views = 0
            self.creep_start = self.blocked_at = None
            return True
        return False

    def command(self, scene, pose, now):
        if self.stage is None:
            return (ZERO, 'BYPASS_CHECK') if self.votes else None
        if self.removed_views >= 4 and now-self.seen_at >= .8:
            self.finish()
            return ZERO, 'OBSTACLE_REMOVED'
        x, y = self.relative(pose)
        cx, cy = self.center
        if self.stage == 'choose':
            options = [(scene.near_floor[lane] + .25*scene.floor_coverage[lane]
                        + .10*(self.side_views[lane] >= 2) - side*cy,
                        side) for side, lane in ((1,0),(-1,2))
                       if self.look_views[side] >= 2 and side not in self.tried]
            if not any(self.set_waypoint(pose, side) for _,side in sorted(options, reverse=True)):
                return ZERO, 'NO_SIDE_CLEAR'
        wx, wy = self.probe_goal or self.waypoint
        remaining = math.hypot(wx-x, wy-y)
        if remaining <= .055:
            if self.probe_goal:
                self.probe_goal = None
                self.creep_start = self.blocked_at = None
                return ZERO, 'PASS_CORNER'
            if self.stage == 'flank':
                self.waypoint = max(x+.12, cx+self.sweep+self.radius+.13), wy
                self.stage = 'along'
                self.probed.clear()
                self.creep_start = None
                self.forward_views = 0
                return ZERO, 'PASS_CORNER'
            self.finish()
            return ZERO, 'PASS_COMPLETE'
        heading = math.atan2(wy-y, wx-x)
        error = wrap(self.entry[2]+heading-pose[2])
        dx, dy = self.body_obstacle(pose)
        if abs(error) > .12:
            direction = 1 if error > 0 else -1
            if (not self.pivot_room(scene, direction, pose)
                    or math.hypot(dx,dy) <= self.sweep+self.radius+.015):
                return self.wait_or_look_other_side(pose, now, 'PASS_LOOK_BLOCKED')
            self.blocked_at = None
            yaw = max(.235, min(.32, abs(error)*1.3))
            return (0, 0, round(direction*yaw*1000)), 'PASS_LOOK_LEFT' if direction>0 else 'PASS_LOOK_RIGHT'
        # The forward ray and the forecast body motion must miss the tracked
        # obstacle even if it has moved outside the lens. Check live objects
        # separately so a newly introduced obstacle revokes translation.
        lookahead = min(.30, remaining)
        closest = math.hypot(dx-max(0., min(lookahead, dx)), dy)
        full = self.forward_views >= 2 and closest >= self.radius+self.sweep+.01 and not self.other_in_path(pose,0.,lookahead)
        short = (self.creep_views >= 2 and (self.creep_start is None or
                 math.dist(pose[:2],self.creep_start) < .125) and
                 math.hypot(dx-max(0.,min(.15,dx)),dy) > self.radius+self.sweep+.01)
        if not (full or short):
            if (self.blocked_at is not None and now-self.blocked_at >= 1.1 and
                    self.has_driven and self.try_probe(scene,pose)):
                return ZERO, 'PASS_REPLAN'
            return self.wait_or_look_other_side(pose, now, 'PASS_WAIT_CLEAR')
        self.blocked_at = None
        self.has_driven = True
        if not full:
            if self.creep_start is None:
                self.creep_start = pose[:2]
            return (55, 0, round(error*420)), 'PASS_CREEP'
        self.creep_start = None
        speed = min(85, max(60, round(remaining*450)))
        return (speed, 0, round(error*550)), 'PASS_FORWARD' if self.stage=='flank' else 'PASS_ALONG'

class SeenFloor:
    """Recent floor on the chosen side, retained while it moves out of view."""
    def __init__(self):
        self.cells = {}

    @staticmethod
    def cell(x, y):
        return round(x/.05), round(y/.05)

    def observe(self, pose, scene, now):
        self.cells = {k:v for k,v in self.cells.items() if now-v < 12}
        cosine, sine = math.cos(pose[2]), math.sin(pose[2])
        for col, row in scene.floor_points:
            z = GROUND_SCALE/(row-HORIZON)
            x, y = z+CAMERA_FORWARD, (80-col)*z/FOCAL
            dx, dy = x*cosine-y*sine, x*sine+y*cosine
            self.cells[self.cell(pose[0]+dx, pose[1]+dy)] = now

        for z, left, radius, _ in observations(scene):
            cx = pose[0] + z*cosine-left*sine
            cy = pose[1] + z*sine+left*cosine
            key_x, key_y = self.cell(cx, cy)
            limit = min(8, math.ceil((radius+.04)/.05))
            for dx in range(-limit, limit+1):
                for dy in range(-limit, limit+1):
                    if dx*dx+dy*dy <= limit*limit:
                        self.cells.pop((key_x+dx, key_y+dy), None)

    def allows_side_exit(self, pose, side, rails, tail):
        # The camera cannot see the ground beside the rear tyre now. Check
        # that it was seen during the approach. No inference from missing cells.
        for forward in (-tail+.06, 0., tail-.06):
            for left in (rails, rails+.05, rails+.11):
                dx, dy = rotate(forward, side*left, pose[2])
                key = self.cell(pose[0]+dx, pose[1]+dy)
                if key not in self.cells:
                    return False
        return True
