"""Associate a model point with a coloured, multi-support silhouette across camera views."""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from .floor_objects import GROUND_END
from .floor_camera import ground
from .velocity_geometry import rotate, wrap
from .passage_geometry import CAMERA_FORWARD, FOCAL


@dataclass(frozen=True)
class Profile:
    hue: int
    box: tuple
    feet: tuple
    paired: bool
    mass: int


def chroma(rgb):
    hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert('HSV'))
    return hsv


def hue_distance(a, b):
    return abs((a-b+128) % 256 - 128)


def profile_at(hsv, u, v, hue=None):
    if hsv is None:
        return None
    u, v = int(round(u)), int(round(v))
    if not 0 <= u < 160 or not 0 <= v < 93:
        return None
    h, s, val = hsv.transpose(2, 0, 1)
    saturated = (s >= 82) & (val >= 32)
    if hue is None:
        region = np.s_[max(1,v-3):v+4,max(0,u-4):min(160,u+5)]
        samples = h[region][saturated[region]]
        if len(samples) < 10:
            return None
        counts = np.bincount(samples//8, minlength=32)
        k = int(np.argmax(np.roll(counts,1) + 2*counts + np.roll(counts,-1)))
        hue = 8*k+4
    diff = np.abs((h.astype(np.int16)-hue+128)%256-128)
    mask = (diff <= 18) & saturated & (np.arange(120)[:,None] <= GROUND_END[None,:]-1)
    # Fill small gaps from gloss and JPEG compression, without joining a separate
    # foreground object across a wide floor gap. Work at half resolution.
    small = mask.reshape(60,2,80,2).sum(axis=(1,3)) >= 2
    img = Image.fromarray(small.astype(np.uint8)*255)
    img = img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    a = np.asarray(img)
    x,y = u//2,v//2
    sy,sx = np.nonzero(a[max(0,y-3):y+4,max(0,x-3):x+4])
    if len(sx) == 0:
        return None
    sx += max(0,x-3)
    sy += max(0,y-3)
    i = np.argmin((sx-x)**2+(sy-y)**2)
    ImageDraw.floodfill(img,(int(sx[i]),int(sy[i])),128)
    member = np.repeat(np.repeat(np.asarray(img)==128,2,0),2,1) & mask
    yy,xx = np.nonzero(member)
    if len(yy)<40:
        return None
    left,right,top,base = int(xx.min()),int(xx.max()),int(yy.min()),int(yy.max())
    if base-top<9 or right-left<4 or base<53:
        return None
    # The nearest contacts form the lowest separated strips of this component.
    # Use a percentile, rather than one coloured tile pixel or a reflection.
    bottom = np.where(member,np.arange(120)[:,None],0).max(axis=0)
    deep = np.percentile(bottom[bottom>0],88)
    valid = (bottom >= deep-max(3,(base-top)*.13)) & (bottom>top+(base-top)*.48)
    bounds = np.flatnonzero(np.diff(np.r_[False,valid,False]))
    feet = []
    for a,b in zip(bounds[::2],bounds[1::2]):
        if b-a < 2:
            continue
        row = float(np.median(bottom[a:b]))
        feet.append((float((a+b-1)/2),row,int(b-a)))
    paired = any(b[0]-a[0] > max(7,.43*(right-left)) and
                 a[2]+b[2] < .85*(right-left+1) for a,b in zip(feet,feet[1:]))
    return Profile(hue,(left,top,right,base),tuple(feet),paired,len(yy))


def camera_xy(pose):
    return (pose[0]+CAMERA_FORWARD*math.cos(pose[2]), pose[1]+CAMERA_FORWARD*math.sin(pose[2]))


def ray(pose, col):
    return pose[2]+math.atan((80-col)/FOCAL)


def project(pose, world):
    cx,cy = camera_xy(pose)
    z,y = rotate(world[0]-cx,world[1]-cy,-pose[2])
    return (80-FOCAL*y/max(.05,z), z)


def fit_front(views):
    # In a common horizontal frame a stationary front edge of width W has
    # W = (X_goal - X_camera) * (tan(left_ray) - tan(right_ray)).
    # Estimate W from changes in angular width during measured translation.
    heading = ray(views[-1][0],sum(views[-1][1].box[::2])/2)
    samples=[]
    for pose,p in views:
        rays = [wrap(ray(pose,f[0])-heading) for f in (p.feet[0],p.feet[-1])]
        if max(map(abs,rays))>.95:
            continue
        l,r=map(math.tan,rays)
        if l-r > .05:
            x,y=rotate(*camera_xy(pose),-heading)
            samples.append((x,y,l,r,1/(l-r)))
    if len(samples)<5:
        return None
    widths=[]
    for j,(x,_,_,_,inv) in enumerate(samples):
        for x0,_,_,_,inv0 in samples[:j]:
            if x-x0>.16 and inv0>1.18*inv:
                widths.append((x-x0)/(inv0-inv))
    if len(widths)<5:
        return None
    w=median(widths)
    if not .13<=w<=1.20:
        return None
    # Use the closer measurements for the intercept to limit far-field noise.
    front=median([x+w*inv for x,_,_,_,inv in samples[-6:]])
    coords=[(x+w*inv,y+l*w*inv,y+r*w*inv) for x,y,l,r,inv in samples]
    spread=float(np.median([abs(x-front) for x,_,_ in coords]))
    if spread>.16:
        return None
    near = coords[-6:]
    left,right=(median(v[i] for v in near) for i in (1,2))
    scale_error=float(np.median(np.abs(np.array(widths)-w)))*samples[-1][-1]
    error=max(.035,spread,scale_error)
    if error>.14:
        return None
    return [(rotate(front,side,heading),error) for side in (left,right)]


class TargetHistory:
    """Triangulate two distinct goal contacts from model-indexed images and encoder poses."""
    def __init__(self, rails, tail):
        self.rails, self.tail = rails,tail
        self.views = deque(maxlen=32)
        self.leg_samples=[deque(maxlen=22),deque(maxlen=22)]
        self.landmarks = None
        self.fit_at = self.semantic_at = self.last_live = None
        self.last_frame = -1
        self.hue = None
        self.live_frame = None
        self.current = None
        self.contacts = ()
        self.gap = self.error = None
        self.confirm = 0
        self.reason = 'NO_MATCHED_HISTORY'
        self.near_history=deque(maxlen=12)
        self.semantic_pose = None
        self.last_pair_at = None
        self.hold_pose = None
        self.hold_frames=deque(maxlen=3)
        self.range_source = None

    def observe_model(self, pred, scene, pose):
        n, at = pred['frame'],pred['at']
        if scene is None or pose is None or pred.get('visible') is not True or n<=self.last_frame:
            return
        self.last_frame = n
        token = pred.get('opos')
        if type(token) is not int or not 1<=token<=1296:
            return
        row,col=divmod(token-1,48)
        u,v=(col+.5)*160/48,(row+.5)*120/27
        p = profile_at(scene.hsv,u,v)
        if not p or not p.paired or p.box[0]<=1 or p.box[2]>=158:
            return
        if self.hue is not None and (hue_distance(p.hue,self.hue)>20 or at-self.semantic_at>4):
            self.views.clear()
            self.near_history.clear()
            for samples in self.leg_samples:
                samples.clear()
            self.landmarks = self.fit_at = None
            self.current=self.last_live=self.hold_pose=None
            self.confirm=0
        if self.landmarks:
            projected = [project(pose, q[0])[0] for q in self.landmarks]
            slack = max(10., .28*(p.box[2]-p.box[0]))
            if max(abs(projected[i]-p.feet[idx][0]) for i,idx in enumerate((0,-1)))>slack and at-self.fit_at<2.:
                # Short outliers cannot move an established goal; reacquire
                # from fresh semantic views after the track ages out.
                return
        self.hue,self.semantic_at = p.hue,at
        self.last_pair_at=at
        self.semantic_pose = pose
        if self.views and math.dist(self.views[-1][0][:2],pose[:2])<.032:
            return
        self.views.append((pose,p))
        if len(self.views)<5 or max(math.dist(pose[:2],o[:2]) for o,_ in self.views)<.25:
            return
        feet = fit_front(self.views)
        if not feet:
            return
        span = math.dist(feet[0][0],feet[1][0])
        if not .13 <= span <= 1.20:
            return
        self.landmarks = feet
        self.fit_at = at

    def inspect_live(self, seq, scene, pose, at):
        if self.live_frame == seq:
            return
        self.live_frame = seq
        previous,previous_at = self.current,self.last_live
        self.current = None
        self.gap = self.error = None
        self.contacts = ()
        recent_lock = (previous_at is not None and 0 <= at-previous_at <= .75
                       and self.semantic_pose is not None and math.dist(pose[:2],self.semantic_pose[:2]) <= .58)
        if (not self.landmarks or at-self.semantic_at > (12 if recent_lock else 3.)
                or at-self.fit_at > 15):
            self.confirm=0
            self.near_history.clear()
            self.reason='NO_RECENT_GOAL_GEOMETRY'
            return
        projected = [project(pose,w[0]) for w in self.landmarks]
        span = abs(projected[1][0]-projected[0][0])
        contacts=[]
        # Probe both predicted physical feet. The chair back may already be
        # above the image. A same-colour surface alone is insufficient.
        for i, (col,z) in enumerate(projected):
            if not 3<=col<=156 or not .08<z<2.5:
                continue
            # Search the lower portion only. Reuse a connected match for its
            # other foot rather than accepting a different nearby blue object.
            p = None
            for row in (61,53,70,43,78):
                candidate = profile_at(scene.hsv,col,row,self.hue)
                if not candidate or candidate.mass<65:
                    continue
                fs=[f for f in candidate.feet if abs(f[0]-col)<=max(5.,min(14.,span*.22))]
                if not fs:
                    continue
                f=min(fs,key=lambda q:abs(q[0]-col))
                if f[1]<55 or f[2]>min(42,max(9,.37*span)):
                    continue
                p=candidate
                break
            if p:
                contacts.append((i,f,p))
        # A single foot is admissible when its mate is truly outside the
        # image, with a continuous multi-view identity and recent live matches.
        single_ok = (len(contacts)==1 and
                     not 4 <= projected[1-contacts[0][0]][0] <= 155 and
                     self.last_pair_at is not None and 0 <= at-self.last_pair_at<=10.
                     and (at-self.last_pair_at<=2.2 or (previous_at is not None and at-previous_at<=.75)) and contacts[0][2].box[1]<=5
                     and (contacts[0][2].box[0]<=3 or contacts[0][2].box[2]>=156))
        if len(contacts)==2:
            a,b=contacts[0][2],contacts[1][2]
            if a.box != b.box and not (a.box[1]==0 and b.box[1]==0):
                contacts=[]
        if not (len(contacts)==2 or single_ok):
            self.confirm=0
            self.reason='LIVE_GOAL_CONTACTS_MISSING'
            return
        if len(contacts)==2:
            self.last_pair_at=max(self.last_pair_at or at,at)
        estimates=[]
        # Measured half-body excludes the extra clearance used for manoeuvres.
        half_w,half_l=self.rails-.05,self.tail-.05
        for i,(u,v,width),p in contacts:
            world,uncertainty=self.landmarks[i]
            x,y=rotate(world[0]-pose[0],world[1]-pose[1],-pose[2])
            if x<half_l-.04 or abs(y)>half_w+.20:
                continue
            pixel_radius=min(.065,max(.012,width*projected[i][1]/(2*FOCAL)))
            gap=math.hypot(max(0., x-half_l), max(0., abs(y)-half_w))-pixel_radius
            calibrated = ground.calibrated_contact(v,u,pixel_radius,half_w)
            on_tile = (v < GROUND_END[min(159,round(u))]-3 and any(
                abs(col-u)<=max(5,width*.65) and 0 < row-v <= 7 for col,row in scene.floor_points))
            source='ENCODER_AND_ANGULAR_SIZE'
            shaft=foot_width(scene.hsv,self.hue,u,v)
            samples=self.leg_samples[i]
            if shaft is not None:
                close_range=range_from_leg(samples,pose,u,shaft,half_w,half_l)
                if not samples or math.dist(pose[:2],samples[-1][0][:2])>=.025:
                    samples.append((pose,shaft))
                if close_range and abs(close_range[0]-gap)<=uncertainty+close_range[1]+.065:
                    gap,uncertainty=close_range
                    source='TRACKED_FOOT_EXPANSION' 
            if calibrated and on_tile:
                measured, spread = calibrated
                if abs(measured-gap)>max(.14,2*(uncertainty+spread)):
                    self.confirm=0
                    self.reason='RANGES_DISAGREE'
                    return
                gap,uncertainty,source=measured,spread,'CALIBRATED_GROUND'
            estimates.append((gap,uncertainty,i,source))
        if not estimates:
            self.confirm=0
            return
        self.gap,self.error,nearest,self.range_source=min(estimates)
        close_pose = lambda p: math.dist(pose[:2],p[:2])<=.028 and abs(wrap(pose[2]-p[2]))<=.064
        # At rest a shaft edge can flicker by pixels. Intersect the independent
        # whole-target and foot intervals only with repeated, recent agreement.
        if self.near_history and (at-self.near_history[-1][0]>.65 or
                not close_pose(self.near_history[-1][1])):
            self.near_history.clear()
        self.near_history.append((at,pose,nearest,self.gap,self.error,self.range_source))
        recent=[m for m in self.near_history if at-m[0]<=1.45 and close_pose(m[1]) and m[2]==nearest]
        shaft=[m for m in recent if m[5]=='TRACKED_FOOT_EXPANSION']
        if len(shaft)>=2 and len(recent)>=3 and self.range_source!='CALIBRATED_GROUND':
            old=[m for m in recent if m[5]=='ENCODER_AND_ANGULAR_SIZE']
            estimates_to_merge=(shaft,old) if old else (shaft,)
            lower=max(median(m[3]-m[4] for m in group) for group in estimates_to_merge)
            upper=min(median(m[3]+m[4] for m in group) for group in estimates_to_merge)
            if lower<=upper and upper-lower<.15:
                self.gap=(lower+upper)/2
                self.error=max(.025,(upper-lower)/2)
                self.range_source='MULTIVIEW_FOOT_RANGE'
        self.contacts=tuple(f for _,f,_ in contacts)
        self.current=contacts[0][2]
        self.last_live=at
        self.reason='GOAL_TRACKED'
        near=(self.gap+self.error<=.20 and self.error<=.075 and max(f[1] for f in self.contacts)>=70)
        self.confirm=(self.confirm+1 if near and previous is not None and at-previous_at<=.45 else int(near))
        if near:
            self.reason='NEAR_GOAL_CONTACT'

    def center(self):
        return tuple(sum(v[i] for v,_ in self.landmarks)/2 for i in (0,1))

    def detail(self):
        return dict(track_reason=self.reason, model_poses=len(self.views), contacts=self.contacts,
                    range_source=self.range_source if self.gap is not None else None,
                    estimated_gap_m=None if self.gap is None else round(self.gap,3),
                    range_spread_m=None if self.error is None else round(self.error,3),
                    distinct_near_views=self.confirm)

    def owns_support(self, scene, box):
        if not self.current or scene.hsv is None:
            return False
        lo,hi,base=box
        for u,v,w in self.contacts:
            if (abs((lo+hi)/2-u)>max(3.,.6*w) or abs(base-v)>5
                    or hi-lo>1.7*w+4 or hi-lo<max(2,.3*w)):
                continue
            x0=max(lo,round(u-w/2))
            x1=min(hi,round(u+w/2)+1)
            patch=scene.hsv[max(0,base-6):base,max(0,x0):min(160,x1)]
            if patch.size:
                hue=patch[:,:,0].astype(np.int16)
                same=(np.abs((hue-self.hue+128)%256-128)<=18) & (patch[:,:,1]>=82)
                if same.mean()>=.45:
                    return True
        return False

    def terminal(self, scene, route, pose, now, *, allow_drive):
        """Return a short approach or a stationary arrival only with current visual identity."""
        if self.gap is None or self.last_live is None or not 0<=now-self.last_live<=.45:
            self.hold_pose=None
            return None
        if self.gap>.57 or self.error>.10 or scene.near_intrusion:
            self.hold_pose=None
            return None
        from .obstacle_pass import observations
        from .passage_geometry import rect_gap
        distance=max(.065,min(.16,self.gap-.10))
        owned=[]
        for box,(x,y,r,_) in zip(scene.supports,observations(scene)):
            if self.owns_support(scene,box):
                owned.append((x,y,r))
        goal_edges=[]
        if self.confirm or self.gap<=.195:
            for lo,hi in scene.deck_contacts:
                if any(abs((lo+hi)/2-u)<=max(4.,w*.45) and hi-lo<=w*1.5+4
                       and self.owns_support(scene,(lo,hi,round(v))) for u,v,w in self.contacts):
                    goal_edges.append((lo,hi))
        for x,y,r in route.body_disks(scene,pose,goal_edges):
            if rect_gap(x,y,r,route.rails,route.tail,distance)>.025:
                continue
            # A tracked obstacle can be exempted only at a current, visually
            # matched contact. An unrelated obstacle in front keeps authority.
            if not any(math.hypot(x-a,y-b)<.07 and abs(r-c)<.06 for a,b,c in owned):
                self.hold_pose=None
                self.reason='INDEPENDENT_FOREGROUND'
                return None
        nominal_near=(self.gap<=.195 and self.error<=.08 and
                      max(f[1] for f in self.contacts)>=74)
        if self.confirm or nominal_near:
            # Accept only three distinct camera frames and a short neutral hold.
            if self.hold_pose is None or math.dist(pose[:2],self.hold_pose[0][:2])>.012 or abs(wrap(pose[2]-self.hold_pose[0][2]))>.045:
                self.hold_pose=pose,now
                self.hold_frames.clear()
            if not self.hold_frames or self.hold_frames[-1]!=self.live_frame:
                self.hold_frames.append(self.live_frame)
            reached=(self.confirm>=3 and len(self.hold_frames)>=3 and now-self.hold_pose[1]>=.32)
            reason='TARGET_ALREADY_CLOSE' if self.gap+self.error<.10 else 'TARGET_AT_STANDOFF'
            return (0,0,0),'GOAL_RANGE_HOLD',reason if reached else None
        self.hold_pose=None
        if self.gap-self.error<=.085:
            return (0,0,0),'GOAL_RANGE_HOLD',None
        if not allow_drive or scene.deck_contacts or route.back_origin is not None or route.blind_face:
            return None
        # Target position informs steering. Never use the target's mere
        # presence as evidence of clear ground under either wheel.
        center=self.center()
        x,y=rotate(center[0]-pose[0],center[1]-pose[1],-pose[2])
        error=math.atan2(y,x)
        if abs(error)>.26:
            side=1 if error>0 else -1
            if route.pivot_room(scene,side,pose,min(.24,abs(error))):
                return (0,0,side*240),'GOAL_ALIGN',None
            return None
        if not route.short_clear(scene,pose,min(.095,distance))[0]:
            return None
        speed=round(min(65,max(38,200*(self.gap-.14))))
        return (speed,0,0),'GOAL_APPROACH',None


def foot_width(hsv,hue,u,v):
    """Measure the coloured leg shaft above the contact, separately from its reflection."""
    h,s,b=hsv.transpose(2,0,1)
    x=int(round(u))
    values=[]
    for offset in (3,5,7,9):
        row=max(0,int(v)-offset)
        on=(np.abs((h[row].astype(np.int16)-hue+128)%256-128)<18)&(s[row]>=82)&(b[row]>=32)
        pairs=np.flatnonzero(np.diff(np.r_[False,on,False])).reshape(-1,2)
        for left,right in pairs:
            if left-1<=x<right+1 and 2<=right-left<=40 and left>0 and right<160:
                values.append(int(right-left))
                break
    return median(values) if len(values)>=2 else None


def range_from_leg(samples, pose, col, width, half_w, half_l):
    if len(samples)<5:
        return None
    origin=camera_xy(pose)
    estimates=[]
    for past,w0 in samples:
        dx,dy=rotate(origin[0]-camera_xy(past)[0],origin[1]-camera_xy(past)[1],-pose[2])
        if (not .12<=dx<=.48 or abs(dy)>.075 or abs(wrap(pose[2]-past[2]))>.17
                or width<1.30*w0 or width-w0<3):
            continue
        z=dx*w0/(width-w0)
        estimates.append(z)
    if len(estimates)<4:
        return None
    z=median(estimates)
    if not .075<z<.90:
        return None
    spread=max(.03,median(abs(d-z) for d in estimates)*1.5+.012)
    if spread>.065:
        return None
    gap=math.hypot(max(0.,z+CAMERA_FORWARD-half_l),max(0.,abs((80-col)*z/FOCAL)-half_w))
    # Width is the observed side-to-side span; the unseen front depth is
    # deliberately not subtracted from this independent upper estimate.
    return gap,spread
