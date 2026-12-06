"""Find solid regions supported by the floor in this camera's ground view."""
import numpy as np
from PIL import Image, ImageFilter

# Last visible ground row, above the fixed bumper and leads at 160 x 120.
GROUND_END = np.interp(np.arange(160), (0, 22, 46, 75, 94, 112, 132, 159),
                       (86, 88, 92, 92, 88, 83, 83, 88))
ROWS = np.arange(120)[:, None]


def spans(row):
    edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
    return zip(edges[::2], edges[1::2])


def components(mask):
    """Join overlapping horizontal runs without another vision dependency."""
    parents, runs = [], []
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    previous = []
    for y in range(52, 93):
        line = []
        start = 0
        for lo, hi in spans(mask[y]):
            idx = len(parents)
            parents.append(idx)
            while start < len(previous) and previous[start][1] < lo:
                start += 1
            for left, right, older in previous[start:]:
                if left > hi:
                    break
                parents[root(older)] = idx
            line.append((lo, hi, idx))
            runs.append((int(lo), int(hi), y, idx))
        previous = line
    groups = {}
    for lo, hi, y, idx in runs:
        key = root(idx)
        box = groups.get(key)
        if box is None:
            groups[key] = [lo, hi, y, y, hi-lo]
        else:
            box[0] = min(box[0], lo)
            box[1] = max(box[1], hi)
            box[3] = y
            box[4] += hi-lo
    return groups.values()


def ground_objects(gray, rg, bg, tile, reference):
    """Find solid foreground regions with a visible contact edge on the floor."""
    light, r0, b0 = reference
    chroma = np.maximum(np.abs(rg-r0), np.abs(bg-b0))
    foreign = ((chroma > 20) | (gray < .66*light-3) | (gray > 1.36*light+10))
    # Close pinholes within a textured item. A grout line cannot fill a solid box.
    mask = Image.fromarray(foreign.astype(np.uint8)*255)
    mask = np.asarray(mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))) != 0
    mask &= (ROWS >= 52) & (ROWS < GROUND_END)
    boxes = []
    for lo, hi, top, base, area in components(mask):
        width, height = hi-lo, base-top+1
        if not (64 <= base and 5 <= width <= 100 and height >= 4 and .48 <= width/height <= 4.6
                and area >= max(24, .48*width*height)):
            continue
        # A compact island needs floor above and below. This excludes chair
        # legs connected to the rest of the chair, the deck and long reflections.
        if top <= 53 or base >= np.min(GROUND_END[lo:hi])-1:
            continue
        # JPEG resampling blends the first row past a high-contrast edge.
        # Sample the next ground rows while excluding the front deck.
        end = min(base+7, int(np.min(GROUND_END[lo:hi])))
        if end <= base+2:
            continue
        rim = tile[base+2:end, lo:hi]
        above = tile[top-4:top, lo:hi]
        inset = max(1, width//6)
        body = foreign[top:base+1, lo+inset:hi-inset]
        if (rim.mean() >= .58 and above.mean() >= .45 and body.size
                and body.mean() >= .52 and mask[base-3:base+1, lo:hi].mean() >= .45):
            boxes.append((lo, hi, base+1))

    # In a low camera view the top of a small object can overlap furniture.
    # Separate strongly different surfaces from the floor even if their
    # grayscale silhouette joins that furniture. No particular hue is required.
    coloured = (chroma > 34) & (ROWS < GROUND_END)
    for lo, hi, top, base, area in components(coloured):
        w, h = hi-lo, base-top+1
        if not (2 <= lo and hi <= 158 and top > 53 and base >= 66
                and base+2 < GROUND_END[lo:hi].min() and 5 <= w <= 68 and h >= 5
                and .43 <= w/h <= 3.2 and area >= max(26, .63*w*h)):
            continue
        if any(min(hi,b)-max(lo,a) >= .6*min(w,b-a) for a,b,_ in boxes):
            continue
        rim = tile[base+1:base+6, lo:hi]
        side = max(tile[base-3:base+2, max(0,lo-5):lo].mean(),
                   tile[base-3:base+2, hi:min(160,hi+5)].mean())
        if rim.mean() >= .53 and side >= .56:
            boxes.append((lo,hi,base+1))
    return boxes


def solid_faces(gray, rg, bg, tile, reference):
    """Candidate contact edges for large objects that enter a previously clear lane."""
    light, r0, b0 = reference
    strong = ((np.maximum(abs(rg-r0), abs(bg-b0)) > 20)
              | (gray < .66*light-3) | (gray > 1.36*light+10))
    boxes = []
    for base in range(86, 65, -2):
        grounded = tile[base+1:base+5].mean(axis=0) >= .72
        line = (strong[base-8:base-1].mean(axis=0) >= .82) & grounded & (GROUND_END > base+3)
        for lo, hi in spans(line):
            if hi-lo < 15 or strong[base-11:base-2,lo:hi].mean() < .82:
                continue
            if not any(min(hi,b)-max(lo,a) >= .48*min(hi-lo,b-a) for a,b,_ in boxes):
                boxes.append((int(lo),int(hi),base))
    return boxes


def deck_contacts(rgb):
    """Strong foreground colour still visible above the fixed lower camera mask."""
    # A grounded small object can reach the deck mask and lose its visible
    # bottom edge. Keep its covered angular columns without inventing a range.
    span=rgb.max(axis=2)-rgb.min(axis=2)
    strong=(span>=42) & (rgb.max(axis=2)>=55)
    cols=np.arange(160)
    bottom=GROUND_END.astype(int)-2
    near=strong[bottom[None,:]-np.arange(6)[:,None],cols].sum(axis=0)>=4
    upper=strong[bottom[None,:]-np.arange(6,12)[:,None],cols].sum(axis=0)>=3
    return tuple((int(l),int(r)) for l,r in spans(near & upper) if r-l>=5)


def clipped_silhouettes(tile, rgb):
    """A pale or textured object can cover the lower tile strip without a visible foot."""
    if tile is None:
        return ()
    cols=np.arange(tile.shape[1])
    bottom=GROUND_END.astype(int)-4
    rows=bottom[None,:]-np.arange(13)[:,None]
    strip=tile[rows,cols]
    # Require a vertical, filled surface, with two independent flanks of tile.
    # A horizon edge or a narrow wire crossing the deck does not fill both bands.
    solid=(strip[:5].sum(axis=0)<=1) & (strip[5:].sum(axis=0)<=2)
    near=Image.fromarray(solid[None,:].astype(np.uint8)*255).resize((160,3))
    solid=np.asarray(near.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3)))[1]>0
    result=[]
    for lo,hi in spans(solid):
        w=hi-lo
        if not (6<=lo and hi<=154 and 7<=w<=51):
            continue
        l=tile[int(bottom[lo])-10:int(bottom[lo])-2,lo-5:lo]
        r=tile[int(bottom[hi])-10:int(bottom[hi])-2,hi:hi+5]
        if min(l.mean(),r.mean())<.64:
            continue
        body=rgb[rows[2:11,lo+1:hi-1],cols[None,lo+1:hi-1]]
        flank=np.concatenate((rgb[int(bottom[lo])-10:int(bottom[lo])-2,lo-5:lo].reshape(-1,3),
                              rgb[int(bottom[hi])-10:int(bottom[hi])-2,hi:hi+5].reshape(-1,3)))
        ref=np.median(flank,axis=0)
        color=body-body.mean(axis=2,keepdims=True)
        different=(np.abs(color-(ref-ref.mean())).max(axis=2)>12) | (abs(body.mean(axis=2)-ref.mean())>23)
        if different.mean()>=.57:
            result.append((int(lo),int(hi)))
    return tuple(result)
