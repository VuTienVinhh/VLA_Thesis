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
    from .floor_camera import ground
    patches = set(scene.floor_points)
    if not patches:
        return False
    for y in (-width, 0., width):
        hits = 0
        for row in (78, 80, 82, 84):
            z = ground.depth(row)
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
            if (now-t > 8. or dx > .02 or abs(dy) > .023 or
                    abs(wrap(previous[2]-pose[2])) > .16 or -dx < distance-.012):
                break
            distance = max(distance,-dx)
        return max(0.,min(.14,distance-.025))


def swept_poses(forward, left, yaw):
    """Rigid-body sweep for a constant body twist, including the rear corners."""
    n = max(1, math.ceil(math.hypot(forward,left)/.026), math.ceil(abs(yaw)/.06))
    for i in range(n+1):
        f = i/n
        a = yaw*f
        if abs(yaw) < .0001:
            yield f*forward, f*left, a
        else:
            s, c = math.sin(a)/yaw, 2*math.sin(a/2)**2/yaw
            yield s*forward-c*left, c*forward+s*left, a


def path_gap(disks, rails, tail, forward, left, yaw):
    samples = list(swept_poses(forward,left,yaw))
    allowance = (math.hypot(forward,left)+math.hypot(rails,tail)*abs(yaw))/(2*(len(samples)-1))
    clearance = math.inf
    for dx,dy,a in samples:
        for x,y,r in disks:
            u,v = rotate(x-dx,y-dy,-a)
            clearance=min(clearance,rect_gap(u,v,r,rails,tail))
    return clearance-allowance


class ApproachTrail:
    """An encoder-measured approach, including mild curves; used only in reverse."""
    def __init__(self):
        self.points = deque(maxlen=120)
        self.last_at = None

    def observe(self, pose, now):
        if self.last_at is not None and not 0 <= now-self.last_at <= .55:
            self.points.clear()
        self.last_at=now
        while self.points and now-self.points[0][1]>8.:
            self.points.popleft()
        if self.points:
            p=self.points[-1][0]
            step=math.dist(pose[:2],p[:2])
            angle=abs(wrap(pose[2]-p[2]))
            if step>.12 or angle>.33:
                self.points.clear()
            elif step<.008 and angle<.035:
                return
        self.points.append((pose,now))

    def retreat(self, pose, now):
        # Fit a reverse twist to the actual recent track. Rotation on the spot,
        # lateral excursions and a discontinuity cannot certify unseen rear space.
        points=[(0.,0.,0.)]
        far=0.
        if self.last_at is None or not 0<=now-self.last_at<=.45:
            return None
        for p,t in reversed(self.points):
            if not 0<=now-t<=6.:
                break
            x,y=rotate(p[0]-pose[0],p[1]-pose[1],-pose[2])
            a=wrap(p[2]-pose[2])
            if x>.014 or -x<far-.012 or abs(a)>.26 or abs(y)>.037:
                break
            if -x>far+.003:
                points.append((-x,y,a))
                far=-x
            elif abs(a)>.09 and far<.020:
                break
            if far>=.13:
                break
        if far<.078:
            return None
        curvature=max(-1.65,min(1.65,points[-1][2]/far))
        for d,y,a in points:
            # The candidate must follow the previously occupied strip and yaw.
            end=list(swept_poses(-d,0.,curvature*d))[-1]
            if abs(y-end[1])>.016 or abs(wrap(a-end[2]))>.07:
                return None
        return min(.105,far-.018),curvature


def front_strip(scene, rails):
    """Measure tile beneath the front objects up to the silhouette of this chassis."""
    if scene.front_tile is None or scene.near_intrusion or scene.deck_contacts:
        return False
    from .floor_camera import ground
    from .floor_objects import GROUND_END
    for y in (-rails, -.5*rails, 0., .5*rails, rails):
        run=0
        for row in range(90,75,-1):
            col=round(80-FOCAL*y/ground.depth(row))
            if not 5<=col<=154 or row+1>=min(GROUND_END[col-2:col+3])-2:
                continue
            if scene.front_tile[row-1:row+2,col-2:col+3].sum()>=12:
                run+=1
                if run>=3:
                    break
            else:
                run=0
        if run<3:
            return False
    return True
