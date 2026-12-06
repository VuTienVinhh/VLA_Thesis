"""Image checks for the floor and two bottles in the recorded chair runs."""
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

    @property
    def bottle_ahead(self):
        return any(lo < 107 and hi > 53 for lo, hi in self.bottles)

    def clear_floor(self, bearing):
        # Compare the proposed side and the route directly in front at the
        # current mounting. Image coverage is evidence of tile, not distance.
        index = 0 if bearing < .42 else 2 if bearing > .58 else 1
        return self.floor_coverage[index] >= .78


def inspect_jpeg(data, target=None):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != (640, 480):
            raise ValueError("CHAIR_VISION_EXPECTS_640x480_JPEG")
        rgb = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR),
                         dtype=np.float32)
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = rgb.mean(axis=2)
    bottles = []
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
    tile = ((gray > 62) & (blue-red > 4) & (blue-red < 60)
            & (green-red > 1) & (np.abs(blue-green) < 35))
    coverage = tuple(round(float(tile[68:82, lo:hi].mean()), 2)
                     for lo, hi in ((35, 67), (59, 101), (93, 125)))
    return Scene(tuple(bottles), blue_target, coverage)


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
                        if fetched:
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
