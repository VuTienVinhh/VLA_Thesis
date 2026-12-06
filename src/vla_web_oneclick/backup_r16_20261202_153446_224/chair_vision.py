"""Camera-space obstacle intervals and floor corridors for the installed RGB camera."""
from dataclasses import dataclass
import http.client
from io import BytesIO
import re
from threading import Event, Thread
import time

import numpy as np
from PIL import Image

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

    def occupied(self, lane):
        left, right = ((13, 58), (53, 107), (102, 147))[lane]
        return any(min(right, hi) - max(left, lo) >= min(6, .45 * (hi - lo))
                   for lo, hi in self.bottles)

    @property
    def bottle_ahead(self):
        return self.occupied(1)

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


def floor_lanes(red, green, blue, gray):
    # Local tile reference above the bumper follows the exposure and colour cast.
    rg, bg = red-green, blue-green
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    smooth = np.maximum(dx, dy) < 12
    valid = smooth & (gray > 54) & (gray < 230) & (np.abs(rg) < 32) & (np.abs(bg) < 40)
    ref = np.s_[79:85, 24:100]
    sites = valid[ref]
    if sites.sum() < 70:
        return (0., 0., 0.)
    light, r0, b0 = (np.median(channel[ref][sites]) for channel in (gray, rg, bg))
    tile = (smooth & (gray > max(44, .42*light)) & (gray < min(245, 1.7*light+16))
            & (np.abs(rg-r0) < 14) & (np.abs(bg-b0) < 15))
    return tuple(round(float(min(tile[60:72, lo:hi].mean(), tile[72:82, lo:hi].mean())), 2)
                 for lo, hi in ((15, 58), (59, 101), (102, 145)))


def inspect_jpeg(data, target=None):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != (640, 480):
            raise ValueError("CHAIR_VISION_EXPECTS_640x480_JPEG")
        rgb = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR),
                         dtype=np.float32)
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = rgb.mean(axis=2)
    bottles = jug_bands(red, green, blue)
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
                bottles.append((int(lo), int(hi)))
    blue_target = False
    where = point(target)
    if where:
        x, y = int(where[0] * WIDTH), int(where[1] * HEIGHT)
        mask = (blue > 1.18*red) & (blue > 1.07*green) & (blue-red > 14) & (blue > 43)
        patch = mask[max(0, y-10):y+10, max(0, x-11):x+11]
        blue_target = float(patch.mean()) >= .13
    return Scene(tuple(bottles), blue_target, floor_lanes(red, green, blue, gray))


def chair_instruction(instruction):
    words = instruction.casefold()
    return bool(re.search(r"\b(chair|ghế)\b", words)
                and not re.search(r"\b(blue|xanh)\b", words))


class VisionReader:
    """Fetch actual model frames and recent camera frames outside motor timing."""
    def __init__(self):
        self.requested = None
        self.examined = None
        self.live = None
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
                            self.live = now, last_frame, inspect_jpeg(data)
                except (OSError, ValueError, http.client.HTTPException, Image.DecompressionBombError):
                    connection.close()
                self.closed.wait(.025)
        finally:
            connection.close()

    def close(self):
        self.closed.set()
        self.thread.join(timeout=.5)
