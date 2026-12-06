"""A camera-checked offset around one obstacle in the entry odometry frame."""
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
    boxes = []
    for left, right, bottom in scene.supports:
        # Floor intersection, not an assumed bottle diameter; clipped boxes
        # still veto a side even though their centre is incomplete.
        z = max(.23, min(2.2, GROUND_SCALE/max(5, bottom-HORIZON)))
        front = z + CAMERA_FORWARD
        yl, yr = (80-left)*z/FOCAL, (80-right)*z/FOCAL
        boxes.append((front, (yl+yr)/2, max(.055, (yl-yr)/2), left <= 2 or right >= 158))
    return boxes


def threat(scene, half_width, ahead=1.18):
    close = [o for o in observations(scene)
             if o[0]-o[2] <= ahead and abs(o[1])-o[2] <= half_width]
    return min(close, key=lambda o: o[0], default=None)


class ObstaclePass:
    def __init__(self, rails, tail):
        self.rails = rails
        self.tail = tail
        self.entry = None
        self.center = None
        self.radius = 0.
        self.side = 0
        self.stage = None
        self.votes = 0
        self.candidate = None
        self.clear_count = 0
        self.seen_at = None
        self.entry_target = None
        self.closed_since = None
        self.changed_side = False

    def relative(self, pose):
        return rotate(pose[0]-self.entry[0], pose[1]-self.entry[1], -self.entry[2])

    def as_local(self, obstacle, pose):
        dx, dy = rotate(*obstacle[:2], pose[2]-self.entry[2])
        x, y = self.relative(pose)
        return x+dx, y+dy

    def finish(self):
        self.stage = None
        self.votes = self.clear_count = 0
        self.side = 0
        self.candidate = None

    def observe(self, scene, pose, now, last_target):
        hit = threat(scene, self.rails)

        if self.stage is None:
            if hit is None:
                self.votes, self.candidate = 0, None
                return
            # A single frame holds motion. Two spatially consistent frames
            # open a route. A repeated sequence is excluded by the caller.
            if self.candidate is None or math.dist(hit[:2], self.candidate[:2]) > .30:
                self.votes = 0
            self.candidate = hit
            self.votes += 1
            if self.votes < 2:
                return
            self.entry, self.entry_target = pose, last_target
            self.center, self.radius = hit[:2], hit[2]
            self.seen_at, self.stage = now, 'offset'
            self.side = 0
            self.closed_since, self.changed_side = None, False
        candidates = [(math.dist(self.as_local(o, pose), self.center), o)
                      for o in observations(scene) if not o[3]]
        if candidates:
            distance, obs = min(candidates, key=lambda pair: pair[0])
            if distance <= .27:
                # Do not drag the stored obstacle along with an edge-clipped
                # sliver or a rib mistaken for the base.
                mx, my = self.as_local(obs, pose)
                self.center = (.88*self.center[0]+.12*mx, .88*self.center[1]+.12*my)
                self.radius = max(self.radius, min(.24, obs[2]))
                self.seen_at = now
        if hit is not None:
            self.clear_count = 0
            if self.stage == 'along':
                # Evidence of another obstacle in the actual direction of
                # travel invalidates forward permission immediately.
                if math.dist(self.as_local(hit, pose), self.center) > .30 and not hit[3]:
                    self.center, self.radius = self.as_local(hit, pose), hit[2]
                self.stage = 'offset'
        else:
            self.clear_count = min(3, self.clear_count+1)

    def command(self, scene, pose, open_views, now):
        if self.stage is None:
            return (ZERO, 'BYPASS_CHECK') if self.votes else None
        x, y = self.relative(pose)
        cx, cy = self.center
        if not self.side:
            options = [(side, lane) for side, lane in ((1,0),(-1,2)) if open_views[lane] >= 2]
            if not options:
                return ZERO, 'NO_SIDE_CLEAR'
            self.side = max(options, key=lambda sl: scene.floor_coverage[sl[1]]-.65*sl[0]*cy)[0]
        align = wrap(self.entry[2]-pose[2])
        if abs(align) > math.radians(18):
            nearby = observations(scene)
            swept = math.hypot(self.rails, self.tail)
            known_clear = math.dist((x, y), self.center) > swept+self.radius
            if (known_clear and open_views[1] >= 2 and open_views[0 if align>0 else 2] >= 2
                    and all(math.hypot(o[0],o[1])-o[2] > swept for o in nearby)):
                return (0, 0, round(math.copysign(235, align))), 'PASS_ALIGN'
            return ZERO, 'PASS_HEADING_HOLD'
        side = self.side
        lane = 0 if side == 1 else 2
        # Displacement is measured across the approach line. An empty centre
        # image or a yaw change cannot by itself clear the inner front wheel.
        clearance = side*(y-cy) - self.radius
        if self.stage == 'offset':
            if clearance >= self.rails+.035 and self.clear_count >= 3 and open_views[1] >= 2:
                self.stage = 'along'
            elif open_views[lane] < 2:
                self.closed_since = now if self.closed_since is None else self.closed_since
                if (not self.changed_side and abs(y) < .03 and now-self.closed_since >= .8
                        and open_views[2-lane] >= 2):
                    self.side, self.changed_side = -side, True
                    self.closed_since = None
                return ZERO, 'NO_SIDE_CLEAR'
            elif clearance > self.rails+.12 and not self.clear_count:
                return ZERO, 'PASS_WAIT_CLEAR'
            elif side*y >= 1.0:
                return ZERO, 'OFFSET_UNVERIFIED'
            else:
                # Use lateral translation, keeping the original forward view;
                # with the jug close, allow only movement away from it.
                self.closed_since = None
                vx = 18 if cx-x > self.tail+.28 and scene.floor_coverage[1] >= .68 else 0
                return self.body_command(vx, side*62, pose), 'OFFSET_LEFT' if side==1 else 'OFFSET_RIGHT'
        if open_views[1] < 2 or threat(scene, self.rails) is not None:
            return ZERO, 'PASS_WAIT_CLEAR'
        if clearance < self.rails or side*y < -.02:
            self.stage = 'offset'
            return ZERO, 'BYPASS_CHECK'
        if x >= cx+self.radius+self.tail:
            self.finish()
            return ZERO, 'PASS_COMPLETE'
        # Maintain lateral offset until the rear of the estimated envelope has
        # passed. No return towards the original line while alongside the jug.
        return self.body_command(75, side*max(0, min(14, 400*(self.rails+.055-clearance))), pose), 'PASS_ALONG'

    def blocks_short_forward(self, pose):
        if not self.stage:
            return False
        x, y = self.relative(pose)
        dx, dy = rotate(self.center[0]-x, self.center[1]-y, self.entry[2]-pose[2])
        return (-self.tail < dx < self.tail+.19+self.radius
                and abs(dy) < self.rails+self.radius)

    def body_command(self, vx, vy, pose):
        err = wrap(self.entry[2]-pose[2])
        x, y = rotate(vx, vy, err)
        return round(x), round(y), round(max(-85, min(85, err*450)))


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
