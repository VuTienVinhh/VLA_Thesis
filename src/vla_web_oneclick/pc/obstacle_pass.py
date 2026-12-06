"""Face and drive around a tracked obstacle in the entry odometry frame."""
from collections import deque
import json
import math
from pathlib import Path

from .floor_camera import ground, load_camera
from .velocity_geometry import rotate, wrap
from .passage_geometry import (CAMERA_FORWARD, FOCAL,
                               ApproachTrail, TravelTrail, front_strip, path_gap, rect_gap, turn_gap, visible_tracks)

ZERO = (0, 0, 0)
# The value covers projection/odometry error beyond the estimated physical body.
MARGIN = .05


def footprint(load_floor=True):
    # Use the user's measured axle and track, not their average turning arm.
    # Wheel centres exclude tyre width, bumper, camera and wiring.
    data = json.loads((Path(__file__).resolve().parents[1]/'robot_geometry.json').read_text('utf-8-sig'))
    track, wheelbase = (data[k] for k in ('track_width_mm', 'wheelbase_mm'))
    if any(type(v) not in (float, int) or not 80 <= v <= 500 for v in (track, wheelbase)):
        raise ValueError('INVALID_CHASSIS_DIMENSIONS')
    def exterior(key, axle, default_overhang):
        value = data.get(key, axle+2*default_overhang)
        if type(value) not in (float,int) or not axle <= value <= 1000:
            raise ValueError('INVALID_BODY_DIMENSION,'+key)
        return value/2000 + MARGIN
    rails,tail=exterior('body_width_mm',track,45),exterior('body_length_mm',wheelbase,55)
    if load_floor:
        load_camera(Path(__file__).resolve().parents[1],tail-MARGIN)
    return rails,tail


def observations(scene):
    return project_boxes(scene.supports, scene.ground_supports)


def project_boxes(intervals, compact=()):
    boxes = []
    for left, right, bottom in intervals:
        # Floor intersection, not an assumed bottle diameter; clipped boxes
        # still veto a side even though their centre is incomplete.
        z = ground.depth(bottom)
        front = z + CAMERA_FORWARD
        yl, yr = (80-left)*z/FOCAL, (80-right)*z/FOCAL
        boxes.append((front, (yl+yr)/2, max(.032 if (left,right,bottom) in compact else .055, (yl-yr)/2), left <= 2 or right >= 158))
    return boxes


def face_supported(scene, box):
    left,right,base=box
    return right-left >= 32 and any(abs(b-base)<=4 and min(h,right)-max(l,left)>=.7*(right-left)
                                    for l,h,b in scene.faces)


def face_disks(x,y,r,angle):
    # A grounded broad front face extends sideways and away from the camera.
    # Cover the entire unknown back half of the old disk with overlapping cells.
    front_pad=.065
    nx=max(1,math.ceil((r+front_pad)/.10))
    ny=max(1,math.ceil(2*r/.10))
    dx,dy=(r+front_pad)/nx,2*r/ny
    cover=.5*math.hypot(dx,dy)
    result=[]
    for i in range(nx):
        for j in range(ny):
            a,b=rotate(-front_pad+(i+.5)*dx,-r+(j+.5)*dy,angle)
            result.append((x+a,y+b,cover))
    return result


def threat(scene, half_width, ahead=1.18, ignore=None, owned=()):
    close = [o for o in observations(scene)
             if o != ignore and o not in owned and o[0]-o[2] <= ahead and abs(o[1])-o[2] <= half_width]
    return min(close, key=lambda o: o[0], default=None)


class ObstaclePass:
    def __init__(self, rails, tail):
        self.rails, self.tail = rails, tail
        self.sweep = math.hypot(rails, tail)
        self.trail = TravelTrail()
        self.approach = ApproachTrail()
        self.floor_map = None
        self.recent_disks = []
        self.view_at = None
        self.ground_tracks = []
        self.strip_scene = self.strip_open = None
        self.finish()

    def finish(self):
        self.stage = self.waypoint = None
        self.entry = self.entry_target = self.center = self.seen_at = None
        self.last_match_pose = None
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
        self.probe_goal = None
        self.probed = set()
        self.secondary = []
        self.last_clear_seq_at = None
        self.creep_end = None
        self.back_origin = None
        self.back_limit = 0.
        self.back_curvature = 0.
        self.aligning = False
        self.back_used = False
        self.peek_heading = None
        self.peeked = set()
        self.check_reason = 'NO_VIEW'
        self.blind_face = False
        self.clear_face_views = 0
        self.micro_goal = None
        self.face_heading = None
        self.wall_look = None
        self.check_phase = None
        self.flank_heading = None
        self.check_heading = None
        self.check_frame_at = None
        self.last_check_pose = None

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
        self.creep_end = self.last_clear_seq_at = None
        self.votes = self.forward_views = self.removed_views = self.creep_views = 0
        self.side_views = [0, 0, 0]
        self.look_views = {-1: 0, 1: 0}

    def deck_disks(self, scene, goal_contacts=()):
        disks=[]
        for lo,hi in scene.deck_contacts:
            if (lo,hi) in goal_contacts:
                continue
            # Cover the wedge between bumper and last visible ground in this
            # sector; missing pixels below the deck cannot prove clearance.
            upper_z=ground.depth(82)
            start=max(.025,self.tail-MARGIN-CAMERA_FORWARD)
            count=max(1,math.ceil((upper_z-start)/.05))
            for j in range(count+1):
                z=start+(upper_z-start)*j/count
                left,right=(80-lo)*z/FOCAL,(80-hi)*z/FOCAL
                n=max(1,math.ceil(abs(left-right)/.055))
                for k in range(n):
                    disks.append((z+CAMERA_FORWARD,left+(right-left)*(k+.5)/n,
                                  math.hypot(.03,abs(left-right)/(2*n))+.012))
        return disks

    def body_disks(self,scene,pose,goal_contacts=()):
        disks=self.deck_disks(scene,goal_contacts)
        for box,(x,y,r,_) in zip(scene.supports,observations(scene)):
            disks.extend(face_disks(x,y,r,0.) if face_supported(scene,box) else [(x,y,r)])
        if self.stage and self.center is not None and pose is not None:
            x,y = self.body_obstacle(pose)
            if self.face_heading is None:
                disks.append((x,y,self.radius))
            else:
                disks.extend(face_disks(x,y,self.radius,self.face_heading-pose[2]))
            px,py = self.relative(pose)
            for sx,sy,r,_ in self.secondary:
                disks.append((*rotate(sx-px,sy-py,self.entry[2]-pose[2]),r))
        disks.extend(self.nearby_history(pose))
        return disks

    def remember_ground(self, scene, pose, now):
        # Compact objects intermittently lose their bottom edge. Carry the
        # last positive base across those frames, including during a new route.
        items=[o for o in self.ground_tracks if 0<=now-o[3]<=2.]
        for i,(x,y,r,_) in enumerate(observations(scene)):
            if not (scene.supports[i] in scene.ground_supports and x<1.30):
                continue
            dx,dy=rotate(x,y,pose[2])
            gx,gy=pose[0]+dx,pose[1]+dy
            items=[o for o in items if math.hypot(gx-o[0],gy-o[1])>.12]
            items.append((gx,gy,r+.022,now))
        self.ground_tracks=items[-12:]

    def floor_under_rails(self, scene):
        if self.strip_scene is not scene:
            self.strip_scene = scene
            self.strip_open = front_strip(scene,self.rails-.025)
        return self.strip_open

    def primary_behind(self, pose):
        if not self.stage or self.center is None:
            return False
        x,_ = self.relative(pose)
        # Support of the *rotated* rectangle on the approach axis, including
        # the back corner. A disappeared blob alone never completes a pass.
        a = pose[2]-self.entry[2]
        rear = self.tail*abs(math.cos(a))+self.rails*abs(math.sin(a))
        if self.face_heading is not None:
            cells=face_disks(*self.center,self.radius,self.face_heading-self.entry[2])
            far_edge=max(cx+r for cx,_,r in cells)
        else:
            far_edge=self.center[0]+self.radius
        return x-rear>far_edge+.035

    def stash_disks(self, pose, now):
        # Retain occupied places in world coordinates across a handover. Store
        # the depth of a broad face as well as the tracked compact objects.
        x,y=self.center
        main=([(x,y,self.radius)] if self.face_heading is None else
              face_disks(x,y,self.radius,self.face_heading-self.entry[2]))
        for a,b,r in main + [o[:3] for o in self.secondary]:
            u,v=rotate(a,b,self.entry[2])
            gx,gy=u+self.entry[0],v+self.entry[1]
            self.recent_disks=[o for o in self.recent_disks if math.hypot(o[0]-gx,o[1]-gy)>.035]
            self.recent_disks.append((gx,gy,r,now))
        self.recent_disks=self.recent_disks[-64:]

    def nearby_history(self, pose):
        if pose is None or self.view_at is None:
            return []
        return [(*rotate(x-pose[0],y-pose[1],-pose[2]),r) for x,y,r,t in self.recent_disks+self.ground_tracks
                if 0<=self.view_at-t<=14. and math.hypot(x-pose[0],y-pose[1])<1.5+r]

    def pivot_room(self, scene, direction, pose=None, angle=.30):
        lane = 0 if direction > 0 else 1
        if scene.near_intrusion:
            self.check_reason = "GROUND_JUST_OCCLUDED"
            return False
        tiles = scene.pivot_floor
        broad = tiles[lane] >= .74 and tiles[1-lane] >= .58
        local = (min(tiles) >= .48 and visible_tracks(scene,self.rails-.025))
        mapped = (not broad and not local and pose is not None and self.floor_map is not None
                  and max(tiles)>=.65 and len(scene.floor_points)>=16 and
                  self.floor_map.covers_motion(pose,self.rails,self.tail,0.,direction*abs(angle)))
        retrace = (pose is not None and self.floor_map is not None and not scene.deck_contacts
                   and max(tiles)>=.62 and self.floor_map.retraces_turn(pose,direction*abs(angle)))
        short = (abs(angle)<=.32 and not scene.deck_contacts and max(tiles)>=.76
                 and self.floor_under_rails(scene) and pose is not None and self.floor_map is not None and self.floor_map.now is not None
                 and self.approach.retreat(pose,self.floor_map.now) is not None)
        if not (broad or local or mapped or retrace or short):
            self.check_reason = 'TURN_FLOOR_UNKNOWN'
            return False
        if any(turn_gap(x,y,r,self.rails,self.tail,direction*abs(angle)) <= .012
               for x,y,r in self.body_disks(scene,pose)):
            self.check_reason = 'OBJECT_IN_TURN'
            return False
        self.check_reason = ('RETRACE_MEASURED_TURN' if retrace and not (broad or local) else
                             'CLEAR_MAPPED_CORNERS' if mapped else 'CLEAR_APPROACH_CORNERS' if short else 'CLEAR_TURN')
        return True

    def sweep_obstructed(self, scene, direction=0, pose=None):
        return scene.near_intrusion or any(
            turn_gap(x,y,r,self.rails,self.tail,direction*.32) <= .012
            for x,y,r in self.body_disks(scene,pose))

    def observe(self, scene, pose, now, last_target, scanning=False, goal_box=None, owned=()):
        hit = threat(scene,self.rails,ignore=goal_box,owned=owned)
        for lane in (0, 2):
            self.side_views[lane] = (min(3, self.side_views[lane]+1)
                                    if scene.near_floor[lane] >= .72 else 0)
            side = 1 if lane == 0 else -1
            self.look_views[side] = min(2,self.look_views[side]+1) if self.pivot_room(scene,side,pose) else 0
        # This grants only a short segment along the CURRENT camera axis.
        # The next image can revoke it immediately.
        clear = not scene.near_intrusion and scene.short_path_open() and threat(scene, self.rails, self.tail+.32) is None
        self.forward_views = min(3, self.forward_views+1) if clear else 0
        checked, _ = self.short_clear(scene, pose, .17)
        self.creep_views = min(3,self.creep_views+1) if checked else 0
        if self.creep_views >= 2:
            # Renew from the pose of this fresh observation. Control ticks and
            # duplicated frames cannot extend a travel grant.
            self.creep_end = pose[:2]
            self.last_clear_seq_at = now
        elif not checked:
            self.creep_end = None
        if self.stage == 'near_face':
            if hit is not None:
                backed = self.back_used
                self.finish()
                self.back_used = backed
                self.votes = 1
                self.candidate = hit
            else:
                self.clear_face_views = self.clear_face_views+1 if not scene.near_intrusion and checked else 0
                return
        if self.stage is None and hit is None and scene.near_intrusion:
            self.entry,self.entry_target = pose,last_target
            self.stage,self.blind_face = 'near_face',True
            self.seen_at = now
            return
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
            # A visible component can be narrower than its physical base.
            # Pad the compact and broad image estimates before tracking.
            compact = any(abs(f-hit[0]) < .03 and abs(y-hit[1]) < .035
                          for f,y,_,_ in project_boxes(scene.ground_supports))
            self.radius = max(.065 if compact else .095, hit[2]+.04)
            self.seen_at, self.stage = now, 'choose'
            self.last_match_pose = pose
            if any(face_supported(scene,b) and o == hit for b,o in zip(scene.supports,observations(scene))):
                self.face_heading = pose[2]
        if self.primary_behind(pose) and hit is not None and not hit[3]:
            # A second grounded obstruction on the new forward corridor must
            # receive its own route. Keep the first object's world footprint.
            if math.dist(self.as_local(hit,pose),self.center)>.35 and hit[0]-hit[2]<.85:
                self.stash_disks(pose,now)
                self.finish()
                self.candidate,self.votes=hit,1
                return
        candidates = [(math.dist(self.as_local(o, pose), self.center), o)
                      for o in observations(scene) if not o[3]]
        # Keep the other visible objects in the entry frame while turning.
        # An obstacle just outside the lens can still lie in the wheel path.
        self.secondary = [o for o in self.secondary if now-o[3] < 14.
                          and not (now-o[3] > .5 and self.observed_free(scene,pose,o[:2],o[2]))]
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
                self.last_match_pose = pose
                # Settle the estimate at entry. While turning, a clipped
                # label must not move the world-frame target with the camera.
                if self.stage == 'choose':
                    mx, my = self.as_local(obs, pose)
                    self.center = (.8*self.center[0]+.2*mx, .8*self.center[1]+.2*my)
                    self.radius = max(self.radius, obs[2]+.04)
        # Cancel a bypass only if the tracked base itself is visible as bare
        # floor again on several fresh images. An off-screen jug is retained.
        self.removed_views = self.removed_views+1 if (
            not matched and self.base_now_floor(scene, pose)) else 0

    def base_now_floor(self, scene, pose):
        if (self.last_match_pose is None or math.dist(pose[:2],self.last_match_pose[:2]) > .10
                or abs(wrap(pose[2]-self.last_match_pose[2])) > .14):
            return False
        return self.observed_free(scene, pose, self.center, self.radius)

    def observed_free(self, scene, pose, center, radius):
        px,py = self.relative(pose)
        x,y = rotate(center[0]-px,center[1]-py,self.entry[2]-pose[2])
        z = x-CAMERA_FORWARD
        if z <= .20:
            return False
        col, row = 80-FOCAL*y/z, ground.row(z)
        half = min(14., FOCAL*radius/z)
        if not (10+half < col < 150-half and 67 < row < 83):
            return False
        # Probe above the old base where the body used to occlude the tile.
        return all(any(abs(c-t) <= 3 and abs(r-(row-3)) <= 2 for c,r in scene.floor_points)
                   for t in (col-half*.55, col, col+half*.55))

    def matches_stop_frame(self, scene, pose, now):
        if not self.stage or self.center is None or pose is None or self.seen_at is None or now-self.seen_at >= 1.1:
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

    def check_target_lane(self, scene, pose, now, plan_at):
        """Look back from a measured flank, then recover it if the target ray is blocked."""
        if self.stage not in ('flank','along') or self.back_origin or self.probe_goal or self.entry_target is None:
            return None
        if self.check_phase is None:
            x,y=self.body_obstacle(pose)
            if (not self.has_driven or x>.32 or abs(y)<self.rails+self.radius+.055
                    or abs(y)<.87*max(.12,x-CAMERA_FORWARD) or
                    self.last_check_pose and math.dist(self.last_check_pose,pose[:2])<.15):
                return None
            error=wrap(self.entry_target-pose[2])
            if abs(error)<.17:
                return None
            side=1 if error>0 else -1
            if not self.pivot_room(scene,side,pose,min(.20,abs(error))):
                return None
            self.flank_heading=pose[2]
            self.check_heading=pose[2]+max(-.52,min(.52,error))
            self.last_check_pose=pose[:2]
            self.check_phase='look'
            self.check_frame_at=None
        if self.check_phase=='advance':
            if math.dist(self.last_check_pose,pose[:2])>=.15:
                self.check_phase=None
                return None
            delta=wrap(self.flank_heading-pose[2])
            if (abs(delta)<.12 and self.creep_views>=2 and self.short_clear(scene,pose,.14)[0]
                    and path_gap(self.body_disks(scene,pose),self.rails,self.tail,.14,0.,0.)>.025):
                return (60,0,0),'PASS_EXTEND'
            self.check_phase=None
            return None
        returning=self.check_phase=='return'
        aim=self.flank_heading if returning else self.check_heading
        error=wrap(aim-pose[2])
        side=1 if error>0 else -1
        if abs(error)>.085:
            if self.pivot_room(scene,side,pose,min(.24,abs(error))):
                return (0,0,side*235),'PASS_LOOK_LEFT' if side>0 else 'PASS_LOOK_RIGHT'
            self.check_phase=None if returning else 'return'
            return ZERO,'PASS_REPLAN'
        if returning:
            self.check_phase='advance'
        elif self.check_frame_at is None:
            self.check_frame_at=now
        elif plan_at>self.check_frame_at or now-self.check_frame_at>=1.7:
            # The caller has already tried the fresh model waypoint. If it
            # failed, recover the last flank and let new images check both objects.
            self.check_phase='return'
        return ZERO,'PASS_VERIFY_VIEW'

    def set_waypoint(self, pose, side):
        x, y = self.relative(pose)
        dx, dy = self.center[0]-x, self.center[1]-y
        distance = math.hypot(dx, dy)
        envelope = self.rails+self.radius+.035
        if dx<self.tail+.04 and abs(dy)>envelope:
            # Once alongside, the tangent of the old obstacle can point behind
            # the vehicle. Continue on the flank already occupied by the chassis.
            if side*dy>=0:
                return False
            self.side,self.stage=side,'along'
            self.waypoint=max(x+.18,self.center[0]+self.tail+self.radius+.16),y
            self.probe_goal=self.peek_heading=None
            self.aligning=False
            self.blocked_at=None
            return True
        if distance <= envelope:
            return False
        extra_angle = .26 if side in self.wider else .08
        heading = math.atan2(dy, dx)+side*(math.asin(envelope/distance)+extra_angle)
        lateral = side*math.sin(heading)
        if lateral < .10 or math.cos(heading)<=.10:
            return False
        length = max(distance*math.cos(heading-math.atan2(dy, dx))+.12,
                     (envelope+.09+side*dy)/lateral)
        self.waypoint = x+length*math.cos(heading), y+length*math.sin(heading)
        self.probe_goal = None
        self.check_phase=None
        self.side, self.stage = side, 'flank'
        self.aligning = False
        self.forward_views = 0
        self.peek_heading = None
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
                return ZERO, mode
        if now-self.blocked_at >= 1.2 and at_entry and self.side and not self.tried:
            self.tried.add(self.side)
            self.side, self.stage, self.waypoint = 0, 'choose', None
            self.blocked_at = None
        return ZERO, mode

    def short_clear(self, scene, pose, length, finishing=False):
        # The nearest visible strip is evidence only for a short move. Also
        # veto any projected occupied volume, including objects now off camera.
        if scene.near_intrusion:
            return False, "GROUND_JUST_OCCLUDED"
        tiled = (min(scene.step_floor)>=.82 or visible_tracks(scene,self.rails-.025,finishing)
                 or (length<=.18 and self.floor_under_rails(scene)))
        mapped = (not tiled and self.floor_map is not None and max(scene.step_floor)>=.75
                  and len(scene.floor_points)>=16 and
                  self.floor_map.covers_motion(pose,self.rails,self.tail,length,0.))
        if not (tiled or mapped):
            return False, "NEAR_TILE_UNKNOWN"
        if any(rect_gap(x,y,r,self.rails,self.tail,length)<=.025
               for x,y,r in self.body_disks(scene,pose)):
            return False, "OBJECT_IN_SWEPT_STEP"
        return True, "CLEAR_MAPPED_STEP" if mapped else "CLEAR_SHORT_FOOTPRINT"

    def try_probe(self, scene, pose):
        x,y = self.relative(pose)
        dx,dy = self.body_obstacle(pose)
        # Select a short visible heading by the clearance of all tracked objects.
        # A 0.45-rad turn can still point a front wheel through a close second
        # object. Look further to either side when that particular sweep fails.
        disks=self.body_disks(scene,pose)
        options=[]
        for size in (.34,.55,.78,1.02,1.24):
            for side in (-1,1):
                angle=side*size
                a=wrap(pose[2]-self.entry[2]+angle)
                key=round(x/.12),round(y/.12),round(a/.26)
                if key in self.probed or not self.pivot_room(scene,side,pose,size):
                    continue
                gap=min((rect_gap(*rotate(u,v,-angle),r,self.rails,self.tail,.23)
                         for u,v,r in disks),default=math.inf)
                if gap<=.035:
                    continue
                # Prefer the open side already taken, then small course changes.
                preference=(min(gap,.20)+.10*math.cos(a)-.11*size
                            +.10*(side*dy<0)+.035*(side==self.side))
                options.append((preference,key,a,side))
        if not options:
            return False
        _,key,heading,side=max(options)
        self.probed.add(key)
        self.probe_goal=(x+.23*math.cos(heading),y+.23*math.sin(heading))
        self.forward_views=self.creep_views=0
        self.creep_end=None
        self.blocked_at=None
        self.aligning=True
        return True

    def reverse_safe(self, scene, pose, distance):
        # A blocker directly in front can be close to the bumper. Moving
        # straight backwards increases that clearance; side/rear disks still veto.
        for x,y,r in self.body_disks(scene,pose,scene.deck_contacts):
            # Deck wedges have no measured depth behind the front bumper.
            # A straight retrace increases their separation. Fully localized
            # side/rear objects and the required travelled trail still veto.
            if x-r > self.tail-.025:
                continue
            if rect_gap(x,y,r,self.rails,self.tail,-distance) <= .015:
                return False
        return True

    def reverse_step(self, scene, pose, now):
        ox,oy,yaw = self.back_origin
        dx,dy = rotate(pose[0]-ox,pose[1]-oy,-yaw)
        left = self.back_limit+dx
        if self.back_curvature:
            a=wrap(pose[2]-yaw)
            if (abs(a-self.back_curvature*max(0.,-dx))>.085 or scene.near_intrusion or scene.deck_contacts or
                path_gap(self.body_disks(scene,pose),self.rails,self.tail,-max(0.,left),0.,
                         self.back_curvature*max(0.,left))<=.018):
                left=0.
        if (left <= .012 or abs(dy) > .03 or abs(wrap(pose[2]-yaw)) > (.25 if self.back_curvature else .12)
                or now-self.back_at > 2.7 or not self.reverse_safe(scene,pose,max(0.,left))):
            self.back_origin = None
            self.stage,self.waypoint,self.probe_goal = 'near_face' if self.blind_face else 'choose',None,None
            self.reset_views()
            self.blocked_at = None
            return ZERO,'PASS_REPLAN'
        if self.back_curvature:
            return (-52,0,round(52*self.back_curvature)),'PASS_RETRACE'
        return (-52,0,0),'PASS_BACKTRACK'

    def short_look(self, scene, pose, preferred):
        if not self.floor_map or scene.near_intrusion:
            return None
        if self.micro_goal is not None:
            error=wrap(self.micro_goal-pose[2])
            if abs(error)<=.035:
                self.micro_goal=None
                self.reset_views()
                return ZERO,'PASS_REPLAN'
            side=1 if error>0 else -1
            if self.pivot_room(scene,side,pose,min(.14,abs(error))):
                return (0,0,side*235),'PASS_LOOK_LEFT' if side>0 else 'PASS_LOOK_RIGHT'
            self.micro_goal=None
        for side in (preferred,-preferred):
            key=('short',side)
            if key not in self.peeked and self.pivot_room(scene,side,pose,.14):
                self.peeked.add(key)
                self.micro_goal=pose[2]+side*.14
                return (0,0,side*235),'PASS_LOOK_LEFT' if side>0 else 'PASS_LOOK_RIGHT'
        return None

    def start_retreat(self, scene, pose, now):
        if self.back_used:
            return False
        curved=self.approach.retreat(pose,now)
        if curved and not (scene.near_intrusion or scene.deck_contacts):
            distance,curve=curved
            if path_gap(self.body_disks(scene,pose),self.rails,self.tail,-distance,0.,curve*distance)>.018:
                self.back_origin,self.back_at,self.back_limit=pose,now,distance
                self.back_curvature=curve if abs(curve)>.18 else 0.
                self.back_used=True
                return True
        available = self.trail.available(pose,now)
        if available >= .055 and self.reverse_safe(scene,pose,available):
            self.back_origin,self.back_limit,self.back_at = pose,available,now
            self.back_used = True
            self.back_curvature=0.
            return True
        return False

    def make_room(self, scene, pose, now, reason):
        if self.start_retreat(scene,pose,now):
            return self.reverse_step(scene,pose,now)
        if reason == 'NO_SIDE_CLEAR':
            qx,qy = self.body_obstacle(pose)
            if (self.creep_views >= 2 and self.peeked and abs(qy) > .08
                    and abs(wrap(pose[2]-self.entry[2])) > .26
                    and self.short_clear(scene,pose,.16)[0]):
                px,py = self.relative(pose)
                a = pose[2]-self.entry[2]
                self.side = 1 if a > 0 else -1
                self.stage = 'offset'
                self.waypoint = px+.15*math.cos(a),py+.15*math.sin(a)
                self.peek_heading = None
                return ZERO,'PASS_REPLAN'
            # Look into the side with measured clearance; a signed incremental
            # sweep also covers the rear corners of the rectangular body.
            if self.peek_heading is None:
                dy = self.body_obstacle(pose)[1]
                order = (1,-1) if dy <= 0 else (-1,1)
                for sign in order:
                    if sign not in self.peeked and self.pivot_room(scene,sign,pose,.38):
                        self.peeked.add(sign)
                        self.peek_heading = pose[2]+sign*.38
                        break
            if self.peek_heading is not None:
                err = wrap(self.peek_heading-pose[2])
                sign = 1 if err > 0 else -1
                if abs(err) > .07 and self.pivot_room(scene,sign,pose,min(.30,abs(err))):
                    return (0,0,sign*230), 'PASS_LOOK_LEFT' if sign > 0 else 'PASS_LOOK_RIGHT'
                self.peek_heading = None
        if self.center is not None:
            left=self.body_obstacle(pose)[1]
            action=self.short_look(scene,pose,-1 if left>0 else 1)
            if action:
                return action
        return self.wait_or_look_other_side(pose,now,reason)

    def command(self, scene, pose, now):
        if self.stage is None:
            return (ZERO, 'BYPASS_CHECK') if self.votes else None
        if self.micro_goal is not None:
            return self.short_look(scene,pose,1) or (ZERO,'PASS_LOOK_BLOCKED')
        if self.stage == 'near_face':
            if self.clear_face_views >= 3:
                self.finish()
                return ZERO,'OBSTACLE_REMOVED'
            if self.back_origin is not None:
                return self.reverse_step(scene,pose,now)
            if self.start_retreat(scene,pose,now):
                return self.reverse_step(scene,pose,now)
            # After an observed retreat or a change in view, a small yaw can
            # expose the goal. Never rotate into a still-unlocalized close face.
            if not (scene.near_intrusion or scene.deck_contacts) and self.entry_target is not None and self.floor_map:
                error=wrap(self.entry_target-pose[2])
                side=1 if error>=0 else -1
                if self.wall_look is None:
                    self.wall_look=pose[2]
                swept=abs(wrap(pose[2]-self.wall_look))
                if (abs(error)>.12 and swept<.28 and
                    self.floor_map.covers_motion(pose,self.rails,self.tail,0.,side*.16)
                    and self.pivot_room(scene,side,pose,.16)):
                    return (0,0,side*235),'PASS_LOOK_LEFT' if side>0 else 'PASS_LOOK_RIGHT'
            return ZERO,'NEAR_VIEW_BLOCKED' 
        if self.removed_views >= 4 and now-self.seen_at >= .8:
            self.finish()
            return ZERO, 'OBSTACLE_REMOVED'
        x, y = self.relative(pose)
        cx, cy = self.center
        if self.back_origin is not None:
            return self.reverse_step(scene, pose, now)
        if self.stage == 'choose':
            if self.peek_heading is not None:
                return self.make_room(scene,pose,now,'NO_SIDE_CLEAR')
            options = [(scene.near_floor[lane] + .25*scene.floor_coverage[lane]
                        + .10*(self.side_views[lane] >= 2) - side*cy,
                        side) for side, lane in ((1,0),(-1,2))
                       if self.look_views[side] >= 2 and side not in self.tried]
            if not any(self.set_waypoint(pose, side) for _,side in sorted(options, reverse=True)):
                return self.make_room(scene,pose,now,'NO_SIDE_CLEAR')
        wx, wy = self.probe_goal or self.waypoint
        remaining = math.hypot(wx-x, wy-y)
        if remaining <= .055:
            if self.stage == 'offset':
                self.stage,self.waypoint = 'choose',None
                self.reset_views()
                return ZERO,'PASS_REPLAN'
            if self.probe_goal:
                self.probe_goal = None
                self.blocked_at = None
                return ZERO, 'PASS_CORNER'
            if self.stage == 'flank':
                self.waypoint = max(x+.12, cx+self.sweep+self.radius+.13), wy
                self.stage = 'along'
                self.probed.clear()
                self.forward_views = 0
                return ZERO, 'PASS_CORNER'
            self.finish()
            return ZERO, 'PASS_COMPLETE'
        heading = math.atan2(wy-y, wx-x)
        error = wrap(self.entry[2]+heading-pose[2])
        dx, dy = self.body_obstacle(pose)
        # A small odometry wobble previously flipped creep to pivot and back.
        # Use a separate enter/exit angle. The swept command below still vets yaw.
        if abs(error) > (.095 if self.aligning else .20):
            self.aligning=True
            direction = 1 if error > 0 else -1
            if not self.pivot_room(scene,direction,pose,min(abs(error),.30)):
                if self.blocked_at is not None and now-self.blocked_at >= .5:
                    return self.make_room(scene,pose,now,'PASS_LOOK_BLOCKED')
                return self.wait_or_look_other_side(pose, now, 'PASS_LOOK_BLOCKED')
            self.blocked_at = None
            yaw = max(.235, min(.32, abs(error)*1.3))
            return (0, 0, round(direction*yaw*1000)), 'PASS_LOOK_LEFT' if direction>0 else 'PASS_LOOK_RIGHT'
        self.aligning=False
        # The forward ray and the forecast body motion must miss the tracked
        # obstacle even if it has moved outside the lens. Check live objects
        # separately so a newly introduced obstacle revokes translation.
        lookahead = min(.30, remaining)
        disks = self.body_disks(scene,pose)
        full = (self.forward_views >= 2 and
                all(rect_gap(u,v,r,self.rails,self.tail,lookahead) > .025 for u,v,r in disks))
        short = (self.creep_views >= 2 and self.creep_end is not None and
                 now-self.last_clear_seq_at <= .45 and math.dist(pose[:2],self.creep_end) <= .10
                 and all(rect_gap(u,v,r,self.rails,self.tail,min(.15,remaining)) > .025 for u,v,r in disks))
        if not (full or short):
            self.check_reason = self.short_clear(scene,pose,min(.17,remaining))[1]
            if (self.blocked_at is not None and now-self.blocked_at >= 1.1 and
                    self.try_probe(scene,pose)):
                return ZERO, 'PASS_REPLAN'
            return self.wait_or_look_other_side(pose, now, 'PASS_WAIT_CLEAR')
        self.blocked_at = None
        self.has_driven = True
        self.check_reason = 'CLEAR_FULL_STEP' if full else 'CLEAR_SHORT_STEP'
        speed=min(85,max(60,round(remaining*450))) if full else 55
        steering=round(max(-76,min(76,error*475)))
        distance=min(.15,remaining)
        if path_gap(disks,self.rails,self.tail,distance,0.,distance*steering/speed)<=.018:
            if path_gap(disks,self.rails,self.tail,distance,0.,0.)<=.018:
                return self.wait_or_look_other_side(pose,now,'PASS_WAIT_CLEAR')
            steering=0
        mode=('PASS_FORWARD' if self.stage=='flank' else 'PASS_ALONG') if full else 'PASS_CREEP'
        return (speed,0,steering),mode

class SeenFloor:
    """Recent floor on the chosen side, retained while it moves out of view."""
    def __init__(self):
        self.cells = {}
        self.now = None
        self.body_trail = []
        self.turn_trail = deque(maxlen=96)
        self.projected_patches = {}
        self.camera_signature = None

    @staticmethod
    def cell(x, y):
        return round(x/.05), round(y/.05)

    def observe(self, pose, scene, now, rails=None, tail=None):
        if self.now is not None and not 0<now-self.now<=.5:
            self.turn_trail.clear()
        self.now = now
        if scene.near_intrusion or scene.deck_contacts:
            self.turn_trail.clear()
        else:
            self.turn_trail.append((pose,now))
        signature=(ground.horizon,ground.scale,ground.bias)
        if signature!=self.camera_signature:
            self.projected_patches.clear()
            self.camera_signature=signature
        self.body_trail=[p for p in self.body_trail if 0<=now-p[1]<=5.]
        if (rails and tail and not scene.near_intrusion and
             (not self.body_trail or math.dist(self.body_trail[-1][0][:2],pose[:2])>.024
              or abs(wrap(self.body_trail[-1][0][2]-pose[2]))>.08)):
            self.body_trail.append((pose,now,rails-MARGIN,tail-MARGIN))
        self.cells = {k:v for k,v in self.cells.items() if 0<=now-v<9}
        cosine, sine = math.cos(pose[2]), math.sin(pose[2])
        for col, row in scene.floor_points:
            # A logged centre represents a verified 5x5 tile patch.
            key=(col,row)
            patch=self.projected_patches.get(key)
            if patch is None:
                patch=[]
                for v in (row-1.5,row,row+1.5):
                    z=ground.depth(v)
                    for u in (col-1.5,col,col+1.5):
                        patch.append((z+CAMERA_FORWARD,(80-u)*z/FOCAL))
                self.projected_patches[key]=patch
            for x,y in patch:
                dx,dy=x*cosine-y*sine,x*sine+y*cosine
                self.cells[self.cell(pose[0]+dx,pose[1]+dy)]=now

        for z, left, radius, _ in observations(scene):
            cx = pose[0] + z*cosine-left*sine
            cy = pose[1] + z*sine+left*cosine
            key_x, key_y = self.cell(cx, cy)
            limit = min(8, math.ceil((radius+.04)/.05))
            for dx in range(-limit, limit+1):
                for dy in range(-limit, limit+1):
                    if dx*dx+dy*dy <= limit*limit:
                        self.cells.pop((key_x+dx, key_y+dy), None)

    def retraces_turn(self, pose, signed_angle):
        # The encoder recorded every intervening yaw at this same location.
        # It is usable in reverse only; one recorded sweep cannot grant more
        # angle past its endpoint or a turn after the chassis translated.
        if not self.turn_trail or self.now is None or abs(signed_angle)>.40:
            return False
        sign=1 if signed_angle>0 else -1
        arc=0.
        for p,t in reversed(self.turn_trail):
            if self.now-t>7 or math.dist(pose[:2],p[:2])>.023:
                break
            a=sign*wrap(p[2]-pose[2])
            if a<arc-.035 or a>arc+.10:
                break
            arc=max(arc,a)
            if arc>=abs(signed_angle)+.016:
                return True
        return False

    def covers_motion(self, pose, rails, tail, distance, angle, lateral=0.):
        # Sample the new area entered by the padded four-sided footprint.
        # Only ground positively observed on a recent view grants a new path.
        if self.now is None or distance<0 or math.hypot(distance,lateral)>.22 or abs(angle)>.49:
            return False
        from .passage_geometry import swept_poses
        span=lambda edge: [edge*(2*i/math.ceil(2*edge/.035)-1)
                           for i in range(math.ceil(2*edge/.035)+1)]
        rim=[(x,y) for y in (-rails,rails) for x in span(tail)]
        rim.extend((x,y) for x in (-tail,tail) for y in span(rails))
        checked=False
        for dx,dy,a in list(swept_poses(distance,lateral,angle))[1:]:
            for x,y in rim:
                fx,fy=rotate(x,y,a)
                fx+=dx
                fy+=dy
                if abs(fx)<=tail+.001 and abs(fy)<=rails+.001:
                    continue
                wx,wy=rotate(fx,fy,pose[2])
                key=self.cell(pose[0]+wx,pose[1]+wy)
                if self.now-self.cells.get(key,-1e20)>4.:
                    gx,gy=pose[0]+wx,pose[1]+wy
                    for past,_,w,l in self.body_trail:
                        px,py=rotate(gx-past[0],gy-past[1],-past[2])
                        if abs(px)<=l-.01 and abs(py)<=w-.01:
                            break
                    else:
                        return False
                checked=True
        return checked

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
