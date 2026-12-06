"""Detect the base and matte translucent body of the large test water jug."""
from functools import lru_cache
import numpy as np

# Grid at 160 x 120. Window widths and bottom rows span the views from
# far ahead to just above the visible front deck on this camera mount.
@lru_cache(maxsize=1)
def windows():
    xs, bottoms, widths = [], [], []
    for width in (15, 19, 24, 30, 37, 45, 55, 66, 80):
        for bottom in range(round(51+.50*width)-5, min(91, round(54+.61*width)+5), 2):
            for center in range(0, 160, 3):
                xs.append(center)
                bottoms.append(bottom)
                widths.append(width)
    return tuple(np.asarray(a, dtype=np.int32) for a in (xs, bottoms, widths))


def integral(channel):
    return np.pad(channel.cumsum(0, dtype=np.float32).cumsum(1), ((1, 0), (1, 0)))


@lru_cache(maxsize=32)
def regions(x1, x2, y1, y2):
    x, bottom, w = windows()
    l = np.clip(np.rint(x+x1*w).astype(int), 0, 160)
    r = np.clip(np.rint(x+x2*w).astype(int), 0, 160)
    top = np.clip(np.rint(bottom+y1*w).astype(int), 0, 120)
    base = np.clip(np.rint(bottom+y2*w).astype(int), 0, 120)
    return top, base, l, r, np.maximum(1, (base-top)*(r-l))


def mean(ii, box):
    t, b, l, r, area = regions(*box)
    return (ii[b,r]+ii[t,l]-ii[b,l]-ii[t,r])/area


def find_jugs(red, green, blue):
    x, b, w = windows()
    gray = (red+green+blue)/3.
    cool = ((green-red >= 3) & (blue-red >= 8) & (blue-green >= -3)
            & (blue-green < 27) & (green-red < 35) & (gray > 31) & (gray < 150))
    ii = integral(cool)
    # Demand a broad solid surface at three heights; a blue chair has open
    # space underneath the seat and its blue back is much more saturated.
    upper = mean(ii, (-.38,.38,-1.26,-.91))
    middle = mean(ii, (-.38,.38,-.88,-.53))
    lower = mean(ii, (-.36,.36,-.49,-.17))
    gray_i = integral(gray)
    shade = mean(gray_i, (-.31,.31,.03,.15)) - mean(gray_i, (-.31,.31,-.12,-.025))
    horiz = np.abs(gray[:,2:]-gray[:,:-2])
    grad = integral(np.pad(horiz, ((0,0),(1,1))))
    inner = mean(grad, (-.29,.29,-1.25,-.22))
    left = mean(grad, (-.56,-.39,-1.20,-.24))
    right = mean(grad, (.39,.56,-1.20,-.24))
    # At the screen edge retain one visible outline. Do not estimate physical
    # range from a clipped observation in the motion controller.
    outline = np.maximum(left, right)
    score = np.minimum.reduce((upper, middle, lower)) + .32*(upper+middle+lower)/3
    good = ((upper > .57) & (middle > .58) & (lower > .56) & (shade > 8)
            & (inner < 8) & (outline > inner+1.1) & (outline > 3.4))
    score = score + np.clip(outline-inner, 0, 10)*.018 + np.clip(shade,0,35)*.004
    candidates = np.flatnonzero(good)
    hits = []
    for i in candidates[np.argsort(score[candidates])[::-1]]:
        cx, width, bottom = int(x[i]), int(w[i]), int(b[i])
        lo, hi = max(0, cx-width//2), min(160, cx+(width+1)//2)
        if any(min(hi, h)-max(lo, l) > .15*min(hi-lo, h-l) for l,h,_ in hits):
            continue
        hits.append((lo, hi, bottom))
        if len(hits) == 3:
            break
    return tuple(hits)
