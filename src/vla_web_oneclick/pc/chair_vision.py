"""Camera-space obstacle intervals and floor corridors for the installed RGB camera."""
from dataclasses import dataclass, field, replace
from collections import deque
import http.client
import math
from io import BytesIO
from threading import Event, Thread
import time

import numpy as np
from PIL import Image

from .target_history import chroma
from .jug_vision import find_jugs
from .floor_objects import GROUND_END, clipped_silhouettes, ground_objects, solid_faces, deck_contacts

WIDTH, HEIGHT = 160, 120
MAX_JPEG = 1024 * 1024


def point(token):
    """Decode the center of a cell in LightNav-0's 48 by 27 pointing grid."""
    if type(token) is int and 1 <= token <= 1296:
        row, col = divmod(token - 1, 48)
        return (col + .5) / 48, (row + .5) / 27
    return None


@dataclass(frozen=True)
class Scene:
    bottles: tuple
    blue_target: bool
    floor_coverage: tuple

    # lo, hi, bottom in the 160 x 120 working image. Only grounded boxes
    # are projected. The RGB classifier by itself cannot give metric depth.
    supports: tuple = ()
    target_on_obstacle: bool = False
    floor_points: tuple = ()
    near_floor: tuple = (0., 0., 0.)
    pivot_floor: tuple = (0., 0.)
    step_floor: tuple = (0., 0., 0.)
    ground_supports: tuple = ()
    faces: tuple = ()
    entered: tuple = ()
    support_colours: tuple = ()
    covered_front: tuple = ()
    near_intrusion: bool = False

    deck_contacts: tuple = ()
    hsv: object = field(default=None, compare=False, repr=False)

    front_tile: object = field(default=None, compare=False, repr=False)

    @property
    def obstacles(self):
        return self.bottles

    def short_path_open(self):
        # Require tile over both wheel tracks and the middle of the vehicle.
        return min(self.near_floor) >= .76

    def occupied(self, lane):
        left, right = ((13, 58), (53, 107), (102, 147))[lane]
        return any(min(right, hi) - max(left, lo) >= min(6, .45 * (hi - lo))
                   for lo, hi in self.bottles)

    @property
    def obstacle_ahead(self):
        return self.occupied(1)

    @property
    def bottle_ahead(self):
        return self.obstacle_ahead

    def lane_open(self, lane):
        return self.floor_coverage[lane] >= .68 and not self.occupied(lane)

    def clear_floor(self, bearing):
        return self.lane_open(0 if bearing < .42 else 2 if bearing > .58 else 1)


def intervals(mask):
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(ends[::2], ends[1::2])


def jug_bands(red, green, blue):
    # A blue label alone can be furniture or a reflection. Look for the band
    # and the translucent blue body continuing below it towards the tile.
    label = (blue-red > 35) & (blue-green > 21) & (green-red > -9) & (blue > 92)
    body = (blue-red > 15) & (blue-green > 13) & (blue > 60)
    active = np.zeros(WIDTH, dtype=bool)
    for row in range(9, 57, 4):
        stripe = label[row:row+6].sum(axis=0) >= 2
        connected = np.convolve(stripe.astype(np.uint8), (1, 1, 1, 1, 1), mode="same") >= 2
        for lo, hi in intervals(connected):
            if (hi-lo >= 10 and body[row+6:min(row+30, 70), lo:hi].mean() > .40
                    and body[max(50, row+9):68, lo:hi].mean() > .25):
                active[max(0, lo-3):min(WIDTH, hi+3)] = True
    # The bottle's cyan print distinguishes it from the purple hammock and
    # clothing behind the chair under this room's pink colour cast.
    cyan_print = label & (green-red > 5)
    result = []
    for lo, hi in intervals(active):
        density = cyan_print[8:58, lo:hi].mean(axis=1)
        if np.convolve(density, np.ones(7)/7, mode="valid").max() >= .09:
            result.append((int(lo), int(hi)))
    return result


def floor_mask(red, green, blue, gray):
    # Local tile reference above the bumper follows the exposure and colour cast.
    rg, bg = red-green, blue-green
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    smooth = np.maximum(dx, dy) < 12
    valid = smooth & (gray > 54) & (gray < 230) & (np.abs(rg) < 32) & (np.abs(bg) < 40)
    ref = np.s_[79:85, 24:100]
    sites = valid[ref]
    if sites.sum() < 70:
        return None, [], []
    light, r0, b0 = (np.median(channel[ref][sites]) for channel in (gray, rg, bg))
    tile = (smooth & (gray > max(44, .42*light)) & (gray < min(245, 1.7*light+16))
            & (np.abs(rg-r0) < 14) & (np.abs(bg-b0) < 15))
    args = (gray, rg, bg, tile, (light, r0, b0))
    return tile, ground_objects(*args), solid_faces(*args)


def floor_lanes(tile, supports):
    if tile is None:
        return (0., 0., 0.), (), (0., 0., 0.), (0., 0.), (0., 0., 0.)
    coverage = tuple(round(float(min(tile[60:72, lo:hi].mean(), tile[72:82, lo:hi].mean())), 2)
                 for lo, hi in ((15, 58), (59, 101), (102, 145)))
    # Logically distinct from the coarse lane score. Sample actual tile
    # patches for a short-term ground map, excluding obstacle silhouettes.
    free = tile.copy()
    for lo, hi, base in supports:
        free[:min(120, base+4), max(0, lo-4):min(160, hi+4)] = False
    # Far furniture can fill rows 60..68 even when the ground immediately
    # ahead is clear. Use two successive bands, excluding obstacle bases.
    near = tuple(round(float(min(free[69:76, lo:hi].mean(), free[76:84, lo:hi].mean())), 2)
                 for lo, hi in ((29, 57), (62, 98), (103, 131)))
    # Nearest visible ground only. A 9 cm encoder escape gets a separate
    # footprint collision check; far furniture must not mask these pixels.
    step = tuple(round(float(free[78:84, lo:hi].mean()), 2)
                 for lo, hi in ((22, 59), (59, 101), (101, 138)))
    pivot = tuple(round(float(tile[76:84, lo:hi].mean()), 2) for lo,hi in ((22,58),(102,138)))
    rows = np.arange(64, 85, 2)
    cols = np.arange(8, 153, 4)
    counts = np.pad(free.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    top, left = np.ix_(rows-2, cols-2)
    patches = counts[top+5, left+5]+counts[top, left]-counts[top+5, left]-counts[top, left+5]
    ys, xs = np.nonzero(patches >= 23)
    return coverage, tuple(zip(cols[xs].tolist(), rows[ys].tolist())), near, pivot, step


def inspect_jpeg(data, target=None):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != (640, 480):
            raise ValueError("CHAIR_VISION_EXPECTS_640x480_JPEG")
        rgb = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR),
                         dtype=np.float32)
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = rgb.mean(axis=2)
    tile, ground, faces = floor_mask(red, green, blue, gray)
    supports = list(find_jugs(red, green, blue))
    # The printed side of the same jug can be much more saturated.
    for lo, hi in jug_bands(red, green, blue):
        if not any(min(hi, h) > max(lo, l) for l, h, _ in supports):
            supports.append((lo, hi, min(88, round(52+.55*(hi-lo)))))
    dark_bases = []
    for row in range(60, 77):
        core = gray[row-10:row-2].mean(axis=0)
        top = gray[row-16:row-7].mean(axis=0)
        bottom = gray[row:row+4].mean(axis=0)
        floor = gray[row+4:row+8].mean(axis=0)
        edge = (core < 39) & (top < 49) & (bottom-core > 35) & (floor > 64)
        bounds = np.flatnonzero(np.diff(np.r_[False, edge, False]))
        for lo, hi in zip(bounds[::2], bounds[1::2]):
            if (8 <= hi-lo <= 25 and lo > 6 and hi < 154 and core[lo:hi].mean() < 32
                    and np.quantile(gray[row-7:row-2, lo-6:lo-2], .25) > 54
                    and np.quantile(gray[row-7:row-2, hi+2:hi+6], .25) > 54):
                dark_bases.append((int(lo), int(hi), row+1))
    # One contour can match several adjacent scan rows.
    for lo, hi, base in sorted(dark_bases, key=lambda item: -item[2]):
        if not any(min(hi, h) > max(lo, l) for l, h, _ in supports):
            supports.append((lo, hi, base))
    # The upper rib and the blue label can produce overlapping fragments
    # of the same jug. Use the lowest observed base for their full width.
    supports.extend(ground)
    supports.extend((lo,hi,base) for lo,hi,base in faces if hi-lo>=52 and base>=70)
    merged = []
    for lo, hi, base in sorted(supports):
        if merged and lo < merged[-1][1] and abs(base-merged[-1][2]) <= 16:
            left, right, previous_base = merged.pop()
            merged.append((left, max(right, hi), max(base, previous_base)))
        else:
            merged.append((lo, hi, base))
    supports = merged
    bottles = tuple((l, h) for l, h, _ in supports)
    on_obstacle = False
    blue_target = False
    where = point(target)
    if where:
        x, y = int(where[0] * WIDTH), int(where[1] * HEIGHT)
        on_obstacle = any(l-2 <= x <= h+2 and max(0, b-2.25*(h-l)) <= y <= b+2
                          for l, h, b in supports)
        mask = (blue > 1.18*red) & (blue > 1.07*green) & (blue-red > 14) & (blue > 43)
        patch = mask[max(0, y-10):y+10, max(0, x-11):x+11]
        blue_target = float(patch.mean()) >= .13
    coverage, floor, near, pivot, step = floor_lanes(tile, supports)
    covered = ()
    if tile is not None:
        # No grounded base is visible when an object is put right against
        # the camera. Record the disappearing ground strip without inferring depth.
        dark = (tile[73:82,28:132].mean(axis=0) < .19)
        covered = tuple((int(lo)+28,int(hi)+28) for lo,hi in intervals(dark)
                        if hi-lo>=24 and hi+28>64 and lo+28<96)
    colours = []
    for lo,hi,base in supports:
        # A photometric descriptor independent of the named target or its colour.
        crop = rgb[max(0,base-min(20,max(4,hi-lo))):base,max(0,lo):hi]
        norm = crop/(crop.sum(axis=2,keepdims=True)+1.)
        colours.append(tuple(float(v) for v in np.median(norm,axis=(0,1))) +
                       (float(np.median(crop))/255.,))
    front_tile = None
    if tile is not None:
        front_tile = tile & (np.arange(120)[:,None] < GROUND_END[None,:]-2)
        for lo,hi,base in supports:
            front_tile[:base+2,max(0,lo-2):min(WIDTH,hi+2)] = False
    return Scene(bottles, blue_target, coverage, tuple(supports), on_obstacle, floor, near, pivot,
                 step, tuple(ground),tuple(faces),support_colours=tuple(colours),covered_front=covered,deck_contacts=tuple(sorted(set(deck_contacts(rgb)+clipped_silhouettes(tile,rgb)))),hsv=chroma(rgb),front_tile=front_tile)


class EnteringObjects:
    """Use recent bare-floor observations to disambiguate a large new solid face."""
    def __init__(self):
        self.views = deque(maxlen=12)
        self.cover = ()
        self.active = ()

    @staticmethod
    def overlapped(one, other):
        a,b,y = one
        c,d,v = other
        return abs(y-v) < 7 and min(b,d)-max(a,c) > .55*min(b-a,d-c)

    def update(self, scene, pose, at):
        if self.views and at-self.views[-1][0] > .55:
            self.active = ()
            self.views.clear()
            self.cover = ()
        refs = [(p, tiles) for t,p,tiles in self.views if .32 <= at-t <= 1.4
                and math.dist(p[:2],pose[:2]) < .07 and abs(p[2]-pose[2]) < .055]
        cover = []
        for lo,hi in scene.covered_front:
            probes = [(lo+(hi-lo)*f,r) for f in (.3,.7) for r in (76,80)]
            if (any(min(hi,b)-max(lo,a) >= 12 for a,b in self.cover) or
                any(all(any(abs(u-x)<=2 and abs(v-y)<=1 for u,v in tiles)
                        for x,y in probes) for _,tiles in refs)):
                cover.append((lo,hi))
        self.cover = tuple(cover)
        if cover:
            scene = replace(scene,near_intrusion=True)
        active = []
        for face in scene.faces:
            lo,hi,base = face
            if any(self.overlapped(face, old) for old in self.active):
                active.append(face)
                continue
            # Four previously bare patches above the new base. Restrict
            # viewpoint motion to less than the margin of the sampled face.
            # At the foot of a close chair its dark shadow can cross the
            # bumper and appear as a new horizontal band. Start tracking a
            # tall silhouette in the mid-field where there is floor on both
            # sides; it may subsequently approach or leave the image.
            if not (71 <= base <= 79 and 4 < lo < hi < 156):
                continue
            probes = [(lo+(hi-lo)*f, base-h) for f in (.32,.68) for h in (3,7)]
            if any(all(any(abs(u-x)<=2 and abs(v-y)<=1 for u,v in tiles)
                       for x,y in probes) for _,tiles in refs):
                active.append(face)
        self.views.append((at,pose,scene.floor_points))
        self.active = tuple(active)
        extra = [f for f in active if not any(self.overlapped(f,s) for s in scene.supports)]
        if not extra:
            return scene
        supports = scene.supports + tuple(extra)
        return replace(scene, supports=supports, bottles=tuple(s[:2] for s in supports), entered=tuple(extra))


class VisionReader:
    """Fetch actual model frames and recent camera frames outside motor timing."""
    def __init__(self):
        self.requested = None
        self.examined = None
        self.live = None
        self.jpeg = None
        self.closed = Event()
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    def fetch(self, connection, query):
        connection.request("GET", "/frame.jpg" + query, headers={"Cache-Control": "no-cache"})
        response = connection.getresponse()
        data = response.read(MAX_JPEG+1)
        if response.status == 204:
            return None
        seq = response.getheader("X-Frame-Sequence", "")
        if response.status != 200 or len(data) > MAX_JPEG or not str(seq).isdigit():
            raise ValueError("CHAIR_VISION_HTTP_FRAME")
        return int(seq), data

    def read(self):
        connection = http.client.HTTPConnection("127.0.0.1", 8785, timeout=.15)
        last_frame = None
        next_live = 0.0
        try:
            while not self.closed.is_set():
                requested = self.requested
                try:
                    if requested and (not self.examined or requested[0] != self.examined[0]):
                        job, frame, target = requested
                        try:
                            fetched = self.fetch(connection, "?seq=" + str(frame))
                            scene = inspect_jpeg(fetched[1], target) if fetched and fetched[0] == frame else None
                        except (OSError, ValueError, http.client.HTTPException, Image.DecompressionBombError):
                            connection.close()
                            scene = None
                        self.examined = job, scene
                    now = time.monotonic()
                    if now >= next_live:
                        next_live = now + .16
                        fetched = self.fetch(connection, "?after="+str(last_frame) if last_frame is not None else "")
                        if fetched and (last_frame is None or fetched[0] > last_frame):
                            last_frame, data = fetched
                            scene = inspect_jpeg(data)
                            self.jpeg = last_frame, data
                            self.live = now, last_frame, scene
                except (OSError, ValueError, http.client.HTTPException, Image.DecompressionBombError):
                    connection.close()
                self.closed.wait(.025)
        finally:
            connection.close()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=.5)
