"""Face and drive around a tracked obstacle in the entry odometry frame."""
import json
import math
from pathlib import Path

from .velocity_geometry import rotate, wrap
from .passage_geometry import (CAMERA_FORWARD, FOCAL, GROUND_SCALE, HORIZON,
                               TravelTrail, rect_gap, turn_gap, visible_tracks)

ZERO = (0, 0, 0)
# The value covers projection/odometry error beyond the estimated physical body.
MARGIN = .05


def footprint():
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
    return exterior('body_width_mm',track,45), exterior('body_length_mm',wheelbase,55)


def observations(scene):
    return project_boxes(scene.supports, scene.ground_supports)


def project_boxes(intervals, compact=()):
    boxes = []
    for left, right, bottom in intervals:
        # Floor intersection, not an assumed bottle diameter; clipped boxes
        # still veto a side even though their centre is incomplete.
        z = max(.23, min(2.2, GROUND_SCALE/max(5, bottom-HORIZON)))
        front = z + CAMERA_FORWARD
        yl, yr = (80-left)*z/FOCAL, (80-right)*z/FOCAL
        boxes.append((front, (yl+yr)/2, max(.032 if (left,right,bottom) in compact else .055, (yl-yr)/2), left <= 2 or right >= 158))
    return boxes


def threat(scene, half_width, ahead=1.18, ignore=None):
    close = [o for o in observations(scene)
             if o != ignore and o[0]-o[2] <= ahead and abs(o[1])-o[2] <= half_width]
    return min(close, key=lambda o: o[0], default=None)


class ObstaclePass:
    def __init__(self, rails, tail):
        self.rails, self.tail = rails, tail
        self.sweep = math.hypot(rails, tail)
        self.trail = TravelTrail()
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
        self.back_used = False
        self.peek_heading = None
        self.peeked = set()
        self.check_reason = 'NO_VIEW'
        self.blind_face = False
        self.clear_face_views = 0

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

    def body_disks(self, scene, pose):
        disks = [(x,y,r) for x,y,r,_ in observations(scene)]
        if self.stage and self.center is not None and pose is not None:
            disks.append((*self.body_obstacle(pose),self.radius))
            x,y = self.relative(pose)
            for sx,sy,r,_ in self.secondary:
                disks.append((*rotate(sx-x,sy-y,self.entry[2]-pose[2]),r))
        return disks

    def pivot_room(self, scene, direction, pose=None, angle=.30):
        lane = 0 if direction > 0 else 1
        if scene.near_intrusion:
            self.check_reason = "GROUND_JUST_OCCLUDED"
            return False
        tiles = scene.pivot_floor
        broad = tiles[lane] >= .74 and tiles[1-lane] >= .58
        local = (min(tiles) >= .48 and visible_tracks(scene,self.rails-.025))
        if not (broad or local):
            self.check_reason = 'TURN_FLOOR_UNKNOWN'
            return False
        if any(turn_gap(x,y,r,self.rails,self.tail,direction*abs(angle)) <= .012
               for x,y,r in self.body_disks(scene,pose)):
            self.check_reason = 'OBJECT_IN_TURN'
            return False
        self.check_reason = 'CLEAR_TURN'
        return True

    def sweep_obstructed(self, scene, direction=0):
        return scene.near_intrusion or any(
            turn_gap(x,y,r,self.rails,self.tail,direction*.32) <= .012
            for x,y,r,_ in observations(scene))

    def observe(self, scene, pose, now, last_target, scanning=False, goal_box=None):
        hit = threat(scene,self.rails,ignore=goal_box)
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
        col, row = 80-FOCAL*y/z, HORIZON+GROUND_SCALE/z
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

    def set_waypoint(self, pose, side):
        x, y = self.relative(pose)
        dx, dy = self.center[0]-x, self.center[1]-y
        distance = math.hypot(dx, dy)
        envelope = self.rails+self.radius+.035
        if distance <= envelope:
            return False
        extra_angle = .26 if side in self.wider else .08
        heading = math.atan2(dy, dx)+side*(math.asin(envelope/distance)+extra_angle)
        lateral = side*math.sin(heading)
        if lateral < .10:
            return False
        length = max(distance*math.cos(heading-math.atan2(dy, dx))+.12,
                     (envelope+.09+side*dy)/lateral)
        self.waypoint = x+length*math.cos(heading), y+length*math.sin(heading)
        self.probe_goal = None
        self.side, self.stage = side, 'flank'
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
        if min(scene.step_floor) < .82 and not visible_tracks(scene,self.rails-.025,finishing):
            return False, "NEAR_TILE_UNKNOWN"
        if any(rect_gap(x,y,r,self.rails,self.tail,length) <= .025
               for x,y,r,_ in observations(scene)):
            return False, "LIVE_OBJECT_IN_STEP"
        if scene.near_intrusion:
            return False, "GROUND_JUST_OCCLUDED"
        if self.stage and self.center is not None:
            if rect_gap(*self.body_obstacle(pose),self.radius,self.rails,self.tail,length) <= .025:
                return False, "TRACKED_OBJECT_IN_STEP"
            if self.other_in_path(pose, 0., length):
                return False, "SECOND_OBJECT_IN_STEP"
        return True, "CLEAR_SHORT_FOOTPRINT"

    def other_in_path(self, pose, turn, length):
        x, y = self.relative(pose)
        for sx,sy,r,_ in self.secondary:
            dx,dy = rotate(sx-x,sy-y,self.entry[2]-pose[2]-turn)
            if rect_gap(dx,dy,r,self.rails,self.tail,length) <= .025:
                return True
        return False

    def try_probe(self, scene, pose):
        x,y = self.relative(pose)
        dx,dy = self.body_obstacle(pose)
        left_first = scene.near_floor[0] + scene.floor_coverage[0] >= scene.near_floor[2] + scene.floor_coverage[2]
        for side in ((1,-1) if left_first else (-1,1)):
            if side in self.probed or not self.pivot_room(scene,side,pose):
                continue
            angle = side*.45
            u,v = rotate(dx,dy,-angle)
            gap = rect_gap(u,v,self.radius,self.rails,self.tail,.20)
            if gap < .018 or self.other_in_path(pose,angle,.18):
                continue
            self.probed.add(side)
            a = pose[2]-self.entry[2]+angle
            self.probe_goal = (x+.20*math.cos(a),y+.20*math.sin(a))
            self.forward_views = self.creep_views = 0
            self.blocked_at = None
            return True
        return False

    def reverse_safe(self, scene, pose, distance):
        # A blocker directly in front can be close to the bumper. Moving
        # straight backwards increases that clearance; side/rear disks still veto.
        for x,y,r in self.body_disks(scene,pose):
            if x-r > self.tail-.025:
                continue
            if rect_gap(x,y,r,self.rails,self.tail,-distance) <= .015:
                return False
        return True

    def reverse_step(self, scene, pose, now):
        ox,oy,yaw = self.back_origin
        dx,dy = rotate(pose[0]-ox,pose[1]-oy,-yaw)
        left = self.back_limit+dx
        if (left <= .012 or abs(dy) > .03 or abs(wrap(pose[2]-yaw)) > .12
                or now-self.back_at > 2.7 or not self.reverse_safe(scene,pose,max(0.,left))):
            self.back_origin = None
            self.stage,self.waypoint,self.probe_goal = 'near_face' if self.blind_face else 'choose',None,None
            self.reset_views()
            self.blocked_at = None
            return ZERO,'PASS_REPLAN'
        return (-52,0,0),'PASS_BACKTRACK'

    def make_room(self, scene, pose, now, reason):
        available = self.trail.available(pose,now)
        if not self.back_used and available >= .055 and self.reverse_safe(scene,pose,available):
            self.back_origin,self.back_limit,self.back_at = pose,available,now
            self.back_used = True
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
        return self.wait_or_look_other_side(pose,now,reason)

    def command(self, scene, pose, now):
        if self.stage is None:
            return (ZERO, 'BYPASS_CHECK') if self.votes else None
        if self.stage == 'near_face':
            if self.clear_face_views >= 3:
                self.finish()
                return ZERO,'OBSTACLE_REMOVED'
            if self.back_origin is not None:
                return self.reverse_step(scene,pose,now)
            if not self.back_used:
                available = self.trail.available(pose,now)
                if available >= .055 and self.reverse_safe(scene,pose,available):
                    self.back_origin,self.back_limit,self.back_at = pose,available,now
                    self.back_used = True
                    return self.reverse_step(scene,pose,now)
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
        if abs(error) > .12:
            direction = 1 if error > 0 else -1
            if not self.pivot_room(scene,direction,pose,min(abs(error),.30)):
                if self.blocked_at is not None and now-self.blocked_at >= .5:
                    return self.make_room(scene,pose,now,'PASS_LOOK_BLOCKED')
                return self.wait_or_look_other_side(pose, now, 'PASS_LOOK_BLOCKED')
            self.blocked_at = None
            yaw = max(.235, min(.32, abs(error)*1.3))
            return (0, 0, round(direction*yaw*1000)), 'PASS_LOOK_LEFT' if direction>0 else 'PASS_LOOK_RIGHT'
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
                    self.has_driven and self.try_probe(scene,pose)):
                return ZERO, 'PASS_REPLAN'
            return self.wait_or_look_other_side(pose, now, 'PASS_WAIT_CLEAR')
        self.blocked_at = None
        self.has_driven = True
        self.check_reason = 'CLEAR_FULL_STEP' if full else 'CLEAR_SHORT_STEP'
        if not full:
            return (55, 0, round(error*420)), 'PASS_CREEP'
        speed = min(85, max(60, round(remaining*450)))
        return (speed, 0, round(error*550)), 'PASS_FORWARD' if self.stage=='flank' else 'PASS_ALONG'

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
