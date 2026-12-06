"""Short swept footprints and recent traversed ground in the encoder frame."""
from collections import deque
import math

from .velocity_geometry import rotate, wrap

FOCAL = 94.0
HORIZON = 51.0
GROUND_SCALE = 14.0
CAMERA_FORWARD = .10


def rect_gap(x, y, radius, half_width, half_length, distance=0.):
    """Signed clearance of a disk from a rectangle translating on its x axis."""
    lo = min(distance, 0.) - half_length
    hi = max(distance, 0.) + half_length
    return math.hypot(max(lo-x, x-hi, 0.), max(abs(y)-half_width, 0.)) - radius


def turn_gap(x, y, radius, width, length, angle):
    # Between samples a corner moves by at most this interpolation allowance.
    count = max(1, math.ceil(abs(angle)/.07))
    allowance = math.hypot(width, length)*abs(angle)/(2*count)
    return min(rect_gap(*rotate(x, y, -angle*i/count), radius, width, length)
               for i in range(count+1)) - allowance


def visible_tracks(scene, width, finishing=False):
    """Find bare tile in both wheel paths and the middle at the nearest visible rows."""
    # The most distant part of a broad lane can contain furniture off the route.
    # Use the actual metre-to-pixel projection for each rail and avoid the deck.
    patches = set(scene.floor_points)
    if not patches:
        return False
    for y in (-width, 0., width):
        hits = 0
        for row in (78, 80, 82, 84):
            z = GROUND_SCALE/(row-HORIZON)
            col = 80-FOCAL*y/z
            if not 10 <= col <= 150:
                return False
            # Leads and deck cover part of the right rail in the bottom rows.
            if (col > 110 and row >= 82) or (col > 92 and row >= 84):
                continue
            start = round(col/4)*4
            if sum((c,row) in patches for c in (start-4,start,start+4)) >= 2:
                hits += 1
        if hits < (1 if y < 0 or (finishing and y == 0) else 2):
            return False
    return True


class TravelTrail:
    """A short reverse is available only over an actually traversed clear approach."""
    def __init__(self):
        self.nodes = deque(maxlen=20)
        self.previous = None

    def observe(self, pose, now, clear):
        if self.previous and (now-self.previous[1] > .55 or now < self.previous[1]):
            self.nodes.clear()
        if not self.nodes:
            self.nodes.append((pose, now))
        origin, then = self.nodes[-1]
        dx,dy = rotate(pose[0]-origin[0],pose[1]-origin[1],-origin[2])
        if math.hypot(dx,dy) >= .018 or abs(wrap(pose[2]-origin[2])) >= .08:
            if (dx < .012 or dx > .10 or abs(dy) > .018 or
                    abs(wrap(pose[2]-origin[2])) > .11 or
                    not self.previous or not self.previous[2]):
                self.nodes.clear()
            self.nodes.append((pose,now))
        self.previous = pose,now,clear

    def available(self, pose, now):
        distance = 0.
        for previous, t in reversed(self.nodes):
            dx,dy = rotate(previous[0]-pose[0],previous[1]-pose[1],-pose[2])
            if (now-t > 5. or dx > .02 or abs(dy) > .023 or
                    abs(wrap(previous[2]-pose[2])) > .13 or -dx < distance-.012):
                break
            distance = max(distance,-dx)
        return max(0.,min(.14,distance-.025))
