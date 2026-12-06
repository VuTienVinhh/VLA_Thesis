"""Keep loaded mecanum turns stable between new LightNav observations."""
import math

from .chair_vision import EnteringObjects, point
from .target_history import TargetHistory
from .goal_memory import GoalMemory, GoalSupport, target_ray
from .velocity_geometry import TPR, rotate, velocity, wrap
from .obstacle_pass import ObstaclePass, SeenFloor, observations, threat
from .passage_geometry import path_gap, rect_gap, turn_gap

ZERO = (0, 0, 0)
TURN_RATE = 320  # mrad/s, or about 19 wheel RPM with a 185 mm turning arm.
TARGET_CHECK_TURN_RATE = 245
SEARCH_TRANSLATE = 65  # mm/s
SCAN_BEFORE_ADVANCE = math.radians(105)
OPEN_VIEWS = 2


def turn_hint(prediction):
    affordance = prediction.get("apos")
    if affordance in (1297, 1298):
        return 1 if affordance == 1297 else -1
    x, y, yaw = prediction["waypoint"]
    free_point = point(affordance)
    side = free_point and abs(free_point[0] - .5) >= .32
    if abs(yaw) >= .14 and (math.hypot(x, y) <= .085 or side):
        return 1 if yaw > 0 else -1
    return 0


def limit(axes, translation, yaw):
    x, y, w = axes
    scale = max(1, math.hypot(x, y) / translation, abs(w) / yaw)
    return tuple(round(v / scale) for v in axes)


class CommandRamp:
    """Limit changes to the commands sent at successive PC control ticks."""
    DRIVE_ACCEL = 240  # mm/s², as a vector in the robot's body frame
    YAW_ACCEL = 760  # mrad/s²

    def __init__(self):
        self.axes = ZERO
        self.at = None

    def update(self, axes, now, run):
        dt = min(.12, max(0, now - self.at)) if self.at is not None else .08
        self.at = now
        if not run:
            self.axes = ZERO
            return ZERO

        x, y, yaw = self.axes
        dx, dy, dw = (target - old for target, old in zip(axes, self.axes))
        if dt:
            scale = max(1, math.hypot(dx, dy) / (self.DRIVE_ACCEL * dt))
            dyaw = self.YAW_ACCEL * dt
            self.axes = (x + dx/scale, y + dy/scale, yaw + min(dyaw, max(-dyaw, dw)))
        return tuple(round(value) for value in self.axes)

    def restrict(self, mode, target=None):
        x, y, yaw = self.axes
        if mode in ("TARGET_RECALL", "REACQUIRE", "PASS_LOOK_LEFT", "PASS_LOOK_RIGHT", "SEARCH_TURN", "TARGET_CHECK", "GOAL_ALIGN"):
            self.axes = (0, 0, yaw)
        elif mode in ("PASS_FORWARD", "PASS_ALONG", "PASS_CREEP","PASS_EXTEND"):
            self.axes = (min(55, max(0, x)) if mode == "PASS_CREEP" else max(0,x),
                         0, max(-80, min(80, yaw)))
            if target and target[0]>0:
                # All accelerations stay within the signed curvature just approved.
                x=self.axes[0]
                allowed=target[2]*x/target[0]
                self.axes=x,0,max(min(allowed,0),min(max(allowed,0),self.axes[2]))
            if mode=='PASS_EXTEND':
                self.axes=min(60,self.axes[0]),0,0
        elif mode in ('PASS_RETRACE','PASS_LIGHTNAV') and target:
            # Blend only along the checked twist. A new opposite yaw or lateral
            # command first sheds the old torque; it cannot survive a sign flip.
            fraction=max(0.,min([1.]+[actual/requested for actual,requested in
                                    zip(self.axes,target) if requested]))
            self.axes=tuple(value*fraction for value in target)
        elif mode == "PASS_BACKTRACK":
            self.axes = (min(0,max(-52,x)),0,0)
        elif mode in ("EXIT_LEFT", "EXIT_RIGHT"):
            side = 1 if mode == "EXIT_LEFT" else -1
            self.axes = (0, side*max(0, side*y), 0)
        elif mode == "GOAL_APPROACH":
            self.axes = (min(65,max(0,x)),0,0)
        elif mode in ("TERRAIN_EXIT", "SEARCH_ADVANCE"):
            self.axes = (max(0, x), 0, 0)
        return tuple(round(value) for value in self.axes)


def travelled(origin, pose):
    return math.hypot(pose[0] - origin[0], pose[1] - origin[1])


class MotionPolicy:
    def __init__(self, rails=.24, tail=.25):
        self.mode = "WAIT"
        self.search_direction = 0
        self.search_yaw = None
        self.advance_origin = None
        self.advance_at = None
        self.advance_votes = 0
        self.last_seen = None
        self.confirmations = 0
        self.terrain = False
        self.scene_seq = None
        self.entering = EnteringObjects()
        self.live_scene = None
        self.scene_at = None
        self.open_views = [0, 0, 0]
        self.pass_route = ObstaclePass(rails, tail)
        self.rejoin_heading = None
        self.pass_done_at = None
        self.memory = GoalMemory()
        self.goal_support = GoalSupport()
        self.pass_sighting = None
        self.native_check = 'NO_ACTIVE_PASS' 
        self.first_view_at = self.last_plan_at = None
        self.recalled_frame = None
        self.candidate_ray = None
        self.alternative = None
        self.look_only_loss = False
        self.follow_bind_at = None
        self.escape_ticks = None
        self.escape_progress = 0.
        self.escape_each = 0.
        self.escape_remaining = .105
        self.current_pose = None
        self.target_bearing = None
        self.look_offsets = []
        self.look_since = None
        self.short_reason = None
        self.last_candidate = None
        self.target_frame_at = None
        self.stop_vote = None
        self.floor = SeenFloor()
        self.pass_route.floor_map = self.floor
        self.edge_back = None
        self.edge_back_used = False
        self.edge_seen_at = None
        self.goal_history = TargetHistory(rails,tail)
        self.escape_side = None
        self.escape_at_pose = None
        self.escape_grant = None
        self.escape_forward_views = 0
        self.bind_direction = 0
        self.rolling_origin = None
        self.rolling_at = None

    def reset_scan(self, pose):
        self.search_yaw = pose[2]
        self.advance_origin = None
        self.advance_votes = 0

    def terrain_event(self, blocked, pose, now):
        if blocked and self.mode == 'FOLLOW':
            self.follow_bind_at = now
        self.escape_ticks = None
        self.escape_progress = self.escape_each = 0.
        self.escape_remaining = .105
        if blocked:
            self.bind_direction = (self.search_direction if self.mode in ("SEARCH_TURN", "TARGET_CHECK")
                                   and not self.pass_route.stage else 0)
            self.rolling_origin = None
        elif self.bind_direction:
            self.rolling_origin = pose
            self.rolling_at = now
        if blocked:
            self.floor.turn_trail.clear()
        self.terrain = blocked
        self.escape_side = None
        self.escape_at_pose = None
        self.escape_grant = None
        self.escape_forward_views = 0
        self.open_views = [0, 0, 0]
        self.reset_scan(pose)
        self.pass_route.reset_views()

    def relieve_search_turn(self, line, pose, now, scene):
        if (self.mode != 'SEARCH_TURN' or not self.search_direction or self.terrain
                or self.pass_route.stage or self.rolling_origin is not None
                or self.escape_forward_views < 2 or not self.pass_route.pivot_room(scene, self.search_direction)
                or (self.rolling_at is not None and now-self.rolling_at < 4.0)):
            return False
        wheels = line.split(',')[2:]
        if len(wheels) != 4:
            return False
        directed = []
        try:
            for field, name in zip(wheels, ('FL','FR','RL','RR')):
                label, values = field.split(':')
                target, speed, pwm = map(float, values.split('/'))
                if label != name or not 12 <= abs(target) <= 30 or not math.isfinite(speed):
                    return False
                directed.append((math.copysign(1, target)*speed, abs(pwm)))
        except ValueError:
            return False
        # Only unload a lagging rear wheel during an otherwise advancing
        # rotation. Opposite encoder motion and a whole-vehicle stall remain
        # with the Hub. A second report cannot retrigger the same maneuver.
        if (min(v for v,_ in directed) <= -2 or sum(v >= 5 for v,_ in directed) < 2
                or not any(-2 < v < 2 and pwm >= 30 for v,pwm in directed[2:])):
            return False
        self.rolling_origin, self.rolling_at = pose, now
        self.bind_direction = self.search_direction
        return True

    def latch_axis(self, axis, ticks):
        # The Hub latches only after receiving a neutral sequence. Its event
        # fixes our reference; only TERRAIN_CLEAR from the Hub ends the hold.
        if self.terrain and ticks is not None:
            self.escape_side = axis
            self.escape_ticks = tuple(ticks)

    def wheel_progress(self, ticks, circumference):
        if not self.terrain or self.escape_ticks is None:
            return
        axis = self.escape_side
        signs = (1,1,1,1) if axis == 0 else (-axis,axis,axis,-axis)
        distances = [(v-o)*circumference*sgn/(1000*tpr) for v,o,sgn,tpr in
                     zip(ticks,self.escape_ticks,signs,TPR)]
        self.escape_progress,self.escape_each = sum(distances)/4,min(distances)
        self.escape_remaining = max(.015,.09-self.escape_progress+.015,.035-self.escape_each+.015)

    def observe_scene(self, seq, scene, pose, at):
        if seq == self.scene_seq:
            return self.live_scene
        self.live_scene = scene = self.entering.update(scene, pose, at)
        if self.first_view_at is None:
            self.first_view_at = at
        if self.scene_at is None or at-self.scene_at > .45:
            self.open_views = [0, 0, 0]
            self.escape_forward_views = 0
            self.pass_route.reset_views()
        self.scene_at, self.scene_seq = at, seq
        self.goal_history.inspect_live(seq,scene,pose,at)
        self.pass_route.view_at = at
        self.pass_route.remember_ground(scene,pose,at)
        self.pass_route.approach.observe(pose,at)
        self.floor.observe(pose, scene, at,self.pass_route.rails,self.pass_route.tail)
        self.open_views = [min(OPEN_VIEWS, n+1) if scene.lane_open(i) else 0
                           for i, n in enumerate(self.open_views)]
        route = self.pass_route
        length = self.escape_remaining if self.terrain and self.escape_ticks is not None else .12
        finishing = (self.terrain and self.escape_side == 0 and self.escape_ticks is not None
                     and self.escape_progress >= .065 and length <= .04)
        short_clear, self.short_reason = route.short_clear(scene, pose, length, finishing)
        self.escape_forward_views = min(2, self.escape_forward_views+1) if short_clear else 0
        route.trail.observe(pose,at,short_clear)
        if not self.terrain or route.stage:
            scanning = self.search_direction if self.mode in ("SEARCH_TURN", "TARGET_CHECK") else 0
            linked = self.goal_support.matching(scene,pose)
            # While the first paired model views are in flight, hold a new
            # central solid at zero velocity until its semantic role is known.
            resolving = (self.last_plan_at is None or self.goal_support.candidate is not None)
            if not (not route.stage and not self.memory.last and linked is None and resolving
                    and at-self.first_view_at < 2.5 and not scene.near_intrusion and threat(scene,route.rails)):
                route.observe(scene,pose,at,self.memory.direction(pose),scanning,linked,self.goal_feet(scene))
        return scene

    def goal_feet(self, scene):
        # Apply live foot identity only to the exact image on which it was tracked.
        # All obstacle disks remain active for physical clearance and stopping.
        if scene is not self.live_scene or not self.goal_history.current:
            return ()
        return tuple(o for b,o in zip(scene.supports,observations(scene))
                     if b not in scene.entered and self.goal_history.owns_support(scene,b))

    def scene_threat(self, scene, pose):
        return threat(scene,self.pass_route.rails,ignore=self.goal_support.matching(scene,pose),
                      owned=self.goal_feet(scene))

    def stop_evidence(self, pred, scene, live, pose):
        # A goal STOP refers to the target at capture time. Establish a recent
        # track before the first vote and require a distinct camera frame.
        location = point(pred.get('opos'))
        support = self.goal_support.vote(pred,scene,pose,self.memory,bool(self.pass_route.stage))
        live_pose = self.current_pose or pose
        if (scene is None or live is None or pose is None or not location
                or pred['visible'] is not True or (scene.target_on_obstacle and support is None)
                or self.terrain or self.pass_route.stage or self.pass_route.votes
                or self.rejoin_heading is not None
                or self.scene_threat(scene,pose) or self.scene_threat(live,live_pose)):
            self.stop_vote = None
            return False, 'OBSTACLE_OR_TARGET_UNVERIFIED'
        bearing = target_ray(pose, location)
        previous = self.stop_vote
        if previous and (0 < pred['at']-previous[0] <= 1.65 and pred['frame']>previous[1]
                         and abs(wrap(bearing-previous[2])) < .23):
            self.stop_vote = None
            return True, 'TWO_TARGET_STOPS'
        if (self.mode == 'FOLLOW' and self.confirmations >= 2 and self.target_frame_at is not None
                and 0 <= pred['at']-self.target_frame_at <= 1.65 and self.target_bearing is not None
                and abs(wrap(bearing-self.target_bearing)) < .38):
            self.stop_vote = (pred['at'], pred['frame'], bearing)
            return False, 'WAIT_SECOND_TARGET_STOP'
        self.stop_vote = None
        return False, 'NO_RECENT_TARGET_TRACK'

    def set_plan(self, plan, scene, pose, now, capture_pose=None):
        self.stop_vote = None
        self.last_plan_at = plan['at']
        if self.rejoin_heading is not None and plan['at'] <= self.pass_done_at:
            # A late result captured during the pass cannot confirm reacquisition.
            return True
        hint = turn_hint(plan)
        visible = plan["visible"]
        suspect = False
        target_seen = visible is True or (visible is None and scene is None)
        where = point(plan.get('opos'))
        capture = capture_pose or pose
        self.goal_history.observe_model(plan,scene,capture)
        observed_bearing = target_ray(capture, where) if where else None
        history=self.goal_history
        if (history.landmarks and history.semantic_at==plan['at'] and history.fit_at is not None
                and 0<=plan['at']-history.fit_at<=3. and observed_bearing is not None):
            self.memory.update(plan['frame'],plan['at'],capture,observed_bearing)
            self.memory.position=history.center()
            if self.pass_route.stage:
                self.pass_route.entry_target=self.memory.direction(pose)
        linked = self.goal_support.vote(plan,scene,capture,self.memory,bool(self.pass_route.stage))
        suspect = bool(scene and scene.target_on_obstacle and linked is None)
        occluded = bool(self.pass_route.stage or self.pass_route.votes or
                        (scene and self.scene_threat(scene,capture)))
        if self.pass_route.stage or self.pass_route.votes:
            paired = history.semantic_at == plan['at']
            clear_identity = scene and (not suspect or paired)
            if clear_identity and visible is True and observed_bearing is not None:
                prev = self.pass_sighting
                count = 1
                if (prev and plan['frame']>prev[0] and 0<plan['at']-prev[1]<=1.8
                        and abs(wrap(observed_bearing-prev[2]))<.23):
                    count = min(3,prev[3]+1)
                self.pass_sighting=plan['frame'],plan['at'],observed_bearing,count
                if count>=2:
                    self.memory.update(plan['frame'],plan['at'],capture,observed_bearing)
                    if history.landmarks and history.fit_at is not None and 0<=plan['at']-history.fit_at<3.:
                        self.memory.position=history.center()
                    self.pass_route.entry_target=self.memory.direction(pose)
            else:
                self.pass_sighting=None
        else:
            self.pass_sighting=None
        self.candidate_ray = observed_bearing if target_seen and not suspect and not occluded else None
        if self.rejoin_heading is not None and observed_bearing is not None:
            expected = self.memory.direction(capture)
            if expected is not None and abs(wrap(observed_bearing-expected)) > math.radians(65):
                # An old bearing can refer to a false first detection or can
                # drift with odometry. Distinct consistent new views can displace
                # it, even if the robot has yet to finish the remembered sweep.
                prev = self.alternative
                count = 1
                if (prev and 0 < plan['at']-prev[0] <= 1.6 and plan['frame']>prev[1]
                        and abs(wrap(observed_bearing-prev[2])) < .19):
                    count = prev[3]+1
                if visible is True and scene and not suspect and not occluded and not self.terrain:
                    self.alternative = plan['at'],plan['frame'],observed_bearing,count
                else:
                    self.alternative = None
                if (self.alternative and count >= 3 and self.memory.position is None
                        and self.goal_support.anchor is None and plan['at']-self.memory.last[1]>3.):
                    self.memory = GoalMemory()
                    self.rejoin_heading = self.alternative = None
                    self.look_only_loss = False
                    self.confirmations = 0
                else:
                    suspect = True
        if not target_seen or occluded:
            self.alternative = None
        if target_seen and not suspect and not occluded:
            if observed_bearing is not None:
                previous = self.last_candidate
                if previous and (plan['at']-previous[0] > 1.8 or
                                 abs(wrap(observed_bearing-previous[1])) > .36):
                    self.confirmations = 0
                self.last_candidate = plan['at'], observed_bearing
            self.confirmations += 1
            if (self.search_direction or self.rejoin_heading is not None) and self.confirmations < 2:
                self.mode = "TARGET_CHECK"
                return True
            self.last_seen = now
            self.rolling_origin = None
            if self.confirmations >= 2 and observed_bearing is not None:
                self.target_frame_at = plan['at']
                self.target_bearing = observed_bearing
                self.memory.update(plan['frame'], plan['at'], capture, observed_bearing)
                if linked is not None and .3 < linked[0] < 1.6:
                    self.memory.position = self.goal_support.anchor
            if self.confirmations >= 2 and self.rejoin_heading is not None:
                self.rejoin_heading = None
                self.look_only_loss = False
            self.search_direction = 0
            self.reset_scan(pose)
            self.mode = "FOLLOW"
            return True

        self.confirmations = 0
        self.last_candidate = None
        if occluded and self.pass_route.stage:
            # The current waypoint is still evaluated against local pass geometry.
            return True
        if (self.mode == "FOLLOW" and not suspect and self.last_seen is not None
                and now-self.last_seen < .95):
            x, y, yaw = plan["waypoint"]
            return not hint and x >= .045 and abs(y) <= .045 and abs(yaw) <= .12
        # After a real sighting use the shortest signed angle to that target.
        # A search started without a sighting still follows the model.
        if (self.memory.last and self.rejoin_heading is None and not self.pass_route.stage
                and not self.terrain and self.recalled_frame != self.memory.last[0]
                and 0 <= now-self.memory.last[1] <= 10.):
            self.recalled_frame = self.memory.last[0]
            self.rejoin_heading = self.memory.direction(pose)
            err = wrap(self.rejoin_heading-pose[2])
            first = (1 if err >= 0 else -1) if abs(err)>.10 else (self.search_direction or 1)
            self.look_offsets = [first*.36,-first*.36]
            self.pass_done_at = plan['at']-.001
            self.look_since = None
            self.look_only_loss = True
        if self.search_yaw is None:
            self.search_yaw = pose[2]
        if hint:
            self.advance_votes = 0
            self.search_direction = self.search_direction or hint
        else:
            free_point = point(plan.get("apos"))
            x, y, yaw = plan["waypoint"]
            advance = (x >= .055 and abs(yaw) < .12 and abs(y) <= .05 and free_point
                       and (scene is None or scene.clear_floor(free_point[0])))
            self.advance_votes = self.advance_votes + 1 if advance else 0
            if self.advance_votes >= 2:
                self.search_direction = 0
        self.mode = "SEARCH_TURN" if self.search_direction else "SEARCH_MODEL"
        return True

    def open(self, lane):
        return self.open_views[lane] >= OPEN_VIEWS

    def choose_side(self, scene, plan):
        available = [sign for sign, lane in ((1, 0), (-1, 2)) if self.open(lane)]
        if not available:
            return 0
        free = point(plan.get("apos"))
        model_side = 1 if free and free[0] < .38 else -1 if free and free[0] > .62 else 0
        return max(available, key=lambda sign: scene.floor_coverage[0 if sign == 1 else 2]
                   + (.06 if sign == model_side else 0))

    def terrain_output(self, live, pose):
        route = self.pass_route
        if not live:
            return ZERO, 'TERRAIN_WAIT_CLEAR', None
        hit = threat(live, route.rails)
        clear_front = self.escape_forward_views >= 2
        if self.escape_side is None:
            if clear_front:
                self.escape_side = 0
            else:
                sides = (route.side,-route.side) if route.side else ((-1, 1) if hit and hit[1] > 0 else (1, -1))
                for side in sides:
                    if (self.open(0 if side == 1 else 2) and not (hit and side*hit[1] > .04)
                            and self.floor.allows_side_exit(pose, side, route.rails, route.tail)):
                        self.escape_side = side
                        self.escape_at_pose = pose
                        self.escape_grant = self.scene_at
                        break
        # A near-completed escape still needs a new image, ground patches
        # at both wheels and an unoccupied remaining swept rectangle.
        if self.escape_side == 0 and clear_front:
            return (80, 0, 0), 'TERRAIN_EXIT', None
        side = self.escape_side
        if side and any(rect_gap(y,-x,r,route.tail,route.rails,side*.10)<=.02
                        for x,y,r in route.body_disks(live,pose)):
            return ZERO, 'TERRAIN_WAIT_CLEAR', None
        if side and self.escape_at_pose is not None and self.floor.allows_side_exit(self.escape_at_pose, side, route.rails, route.tail):
            self.escape_grant = self.scene_at
        if (side and self.escape_at_pose is not None and self.escape_grant is not None and self.open(0 if side==1 else 2)
                and travelled(self.escape_at_pose, pose) < .16
                and abs(wrap(pose[2]-self.escape_at_pose[2])) < .18
                and self.scene_at-self.escape_grant <= 2.4
                and not (hit and side*hit[1] > .04)):
            return (0, side*62, 0), ('EXIT_LEFT' if side==1 else 'EXIT_RIGHT'), None
        return ZERO, 'TERRAIN_WAIT_CLEAR', None

    def native_pass(self, plan, goal, live, pose, now):
        """Try the current model waypoint against the sweep of this robot."""
        route=self.pass_route
        self.native_check='NO_ELIGIBLE_PLAN'
        if (route.stage not in ('choose','flank','along','offset') or route.back_origin is not None
                or not plan or plan.get('stop') or not goal or not 0<=now-plan['at']<=1.8
                or live.near_intrusion or live.deck_contacts):
            return None
        vx,vy,w=limit(velocity(pose,goal),95,250)
        if vx<30 or abs(vy)>vx*.42 or abs(w)>2.*vx:
            return None
        sight=self.pass_sighting
        target=(sight is not None and sight[0]==plan['frame'] and sight[3]>=2)
        x,y=route.body_obstacle(pose)
        # A model that cannot see the target may propose a side route. Admit it
        # only if its first waypoint actually increases separation on that side.
        side_motion=(abs(vy)>.12*vx or abs(w)>vx*.65) and y*(vy+.22*w)<0
        if not target and not side_motion:
            return None
        if route.creep_views<2 or route.creep_end is None or route.last_clear_seq_at is None or not (
                0<=now-route.last_clear_seq_at<=.45 and math.dist(pose[:2],route.creep_end)<=.10):
            self.native_check='MODEL_FLOOR_UNCONFIRMED'
            return None
        disks=route.body_disks(live,pose)
        # Test the indicated heading through the next part of the passage as
        # well as the actual twist and a straight sweep (acceleration starts there).
        length=.44
        heading=math.atan2(vy,vx)
        for u,v,r in disks:
            if rect_gap(*rotate(u,v,-heading),r,route.rails,route.tail,length)<=.035:
                self.native_check='MODEL_CORRIDOR_OCCUPIED'
                return None
        dx=.15
        dy=dx*vy/vx
        ang=dx*w/vx
        if (path_gap(disks,route.rails,route.tail,dx,dy,ang)<=.025 or
                path_gap(disks,route.rails,route.tail,dx,0.,0.)<=.025):
            self.native_check='MODEL_SWEEP_OCCUPIED'
            return None
        if (abs(dy)>.012 or abs(ang)>.075) and not route.floor_map.covers_motion(
                pose,route.rails,route.tail,dx,ang,lateral=dy):
            self.native_check='MODEL_SIDE_FLOOR_UNKNOWN'
            return None
        self.native_check='MODEL_WAYPOINT_CLEAR'
        route.has_driven=True
        return (vx,vy,w),'PASS_LIGHTNAV'

    def route_output(self, pose, now, live, plan=None, goal=None):
        route = self.pass_route
        target = route.entry_target
        side = route.side
        old_entry = route.entry
        blocker = None
        if route.center is not None:
            dx,dy = rotate(*route.center,old_entry[2])
            blocker = old_entry[0]+dx,old_entry[1]+dy
        radius = route.radius
        proposal=self.native_pass(plan,goal,live,pose,now)
        if proposal:
            route.check_phase=None
            if (not route.primary_behind(pose) or self.pass_sighting is None
                    or self.pass_sighting[3]<2 or self.pass_sighting[0]!=plan['frame']):
                return proposal
            route.stash_disks(pose,now)
            route.finish()
            self.mode='FOLLOW'
            self.confirmations=2
            self.last_seen=now
            self.rejoin_heading=None
            self.reset_scan(pose)
            return proposal
        sight=self.pass_sighting
        target_in_view=(plan and sight and plan['frame']==sight[0] and sight[3]>=2
                        and 0<=now-sight[1]<=1.8 and abs(wrap(sight[2]-pose[2]))<.38)
        if plan and not plan.get('stop') and (route.check_phase or not target_in_view):
            look=route.check_target_lane(live,pose,now,plan['at'])
            if look:
                return look
        if route.primary_behind(pose) and route.has_driven and (route.stage=='along' or
                route.stage=='flank' and route.entry_target is not None):
            route.stash_disks(pose,now)
            route.finish()
            result=ZERO,'PASS_COMPLETE'
        else:
            result = route.command(live, pose, now)
        if result and result[1] in ('PASS_COMPLETE', 'OBSTACLE_REMOVED'):
            self.look_only_loss = False
            self.pass_done_at = now
            direction = self.memory.direction(pose)
            self.rejoin_heading = (direction if direction is not None else
                                   target if target is not None else old_entry[2])
            # If translation made a bearing-only estimate imprecise, first
            # look back towards the original track, then to its other side.
            first = -(side or 1)
            views = self.memory.viewpoints(pose,blocker,radius)
            if views:
                self.rejoin_heading = views[0]
            self.look_offsets = ([wrap(v-direction) for v in views[1:]] +
                                 [first*.46,-first*.46]) if direction is not None else []
            self.look_since = None
            self.last_candidate = None
            self.confirmations = 0
            self.target_frame_at = None
            self.reset_scan(pose)
        return result

    def can_look_after_stop(self, pred, now):
        return (pred['visible'] is False and self.rejoin_heading is not None
                and self.memory.last is not None and not self.pass_route.stage and not self.terrain
                and self.pass_done_at < pred['at'] <= now and now-self.pass_done_at <= 14.)

    def reacquire(self, plan, pose, now, live, look_only=False):
        if self.rejoin_heading is None:
            return None
        if now-self.pass_done_at > (10. if self.look_only_loss else 18.):
            self.rejoin_heading = self.alternative = None
            self.look_only_loss = False
            self.reset_scan(pose)
            return None
        if plan['at'] <= self.pass_done_at:
            return ZERO, 'WAIT_NEW_VIEW'
        if not look_only and self.mode == 'FOLLOW' and self.confirmations >= 2:
            self.rejoin_heading = None
            self.look_only_loss = False
            return None
        if not look_only and self.mode == 'TARGET_CHECK' and self.candidate_ray is not None:
            # Center a new candidate using the capture-time ray. Do not coast
            # away from the target while the second model result is in flight.
            err = wrap(self.candidate_ray-pose[2])
            sign = 1 if err>0 else -1
            if abs(err) <= .12 or not live or not self.pass_route.pivot_room(live,sign,pose):
                return ZERO,'TARGET_CHECK'
            return (0,0,sign*210),'TARGET_CHECK'
        error = wrap(self.rejoin_heading-pose[2])
        if abs(error) > .12:
            sign = 1 if error > 0 else -1
            if live is None or not self.pass_route.pivot_room(live,sign):
                return ZERO, 'PASS_LOOK_BLOCKED'
            self.look_since = None
            return (0,0,sign*230), 'TARGET_RECALL' if self.look_only_loss else 'REACQUIRE'
        if self.look_since is None:
            self.look_since = now
        if now-self.look_since < 1.25:
            return ZERO, 'WAIT_NEW_VIEW'
        if self.look_offsets:
            base = self.memory.direction(pose)
            self.rejoin_heading = (base if base is not None else self.rejoin_heading) + self.look_offsets.pop(0)
            self.look_since = None
            return ZERO, 'WAIT_NEW_VIEW'
        self.rejoin_heading = None
        self.reset_scan(pose)
        return None

    def output(self, plan, pose, goal, now, live_scene):
        axes,mode,finished=self._output(plan,pose,goal,now,live_scene)
        if not live_scene or not live_scene.deck_contacts:
            self.edge_back=None
            if self.edge_seen_at is None or now-self.edge_seen_at>=1.2:
                self.edge_back_used=False
            return axes,mode,finished
        self.edge_seen_at=now
        if finished or self.terrain or mode in ('PASS_BACKTRACK','PASS_RETRACE','GOAL_RANGE_HOLD'):
            return axes,mode,finished
        route=self.pass_route
        if self.edge_back is not None:
            origin,limit,started=self.edge_back
            progress,lateral=rotate(pose[0]-origin[0],pose[1]-origin[1],-origin[2])
            if (-progress<limit-.012 and abs(lateral)<.025 and abs(wrap(pose[2]-origin[2]))<.11
                    and now-started<2.2 and route.reverse_safe(live_scene,pose,limit+progress)):
                return (-48,0,0),'PASS_BACKTRACK',None
            self.edge_back=None
            return ZERO,'PASS_REPLAN',None
        if axes==ZERO:
            if (route.stage and not route.back_used and mode in ('NO_SIDE_CLEAR','PASS_LOOK_BLOCKED',
                    'PASS_WAIT_CLEAR','NEAR_VIEW_BLOCKED') and route.start_retreat(live_scene,pose,now)):
                back,kind=route.reverse_step(live_scene,pose,now)
                return back,kind,None
            return axes,mode,finished
        # Enforce a fresh uncertain contact on each commanded direction. Do
        # not turn a peripheral object into a persistent semantic STOP veto.
        dx,dy,omega=axes
        turn=.18 if omega>0 else -.18
        for x,y,r in route.deck_disks(live_scene):
            blocked=((dx>0 and rect_gap(x,y,r,route.rails,route.tail,.10)<=.02)
                     or (dy and rect_gap(y,-x,r,route.tail,route.rails,
                                         .09 if dy>0 else -.09)<=.02)
                     or (omega and turn_gap(x,y,r,route.rails,route.tail,turn)<=.02))
            if not blocked:
                continue
            limit=min(.095,route.trail.available(pose,now))
            if (not self.edge_back_used and limit>=.055 and route.reverse_safe(live_scene,pose,limit)):
                self.edge_back=(pose,limit,now)
                self.edge_back_used=True
                return (-48,0,0),'PASS_BACKTRACK',None
            return ZERO,'NEAR_VIEW_BLOCKED',None
        return axes,mode,finished

    def _output(self, plan, pose, goal, now, live_scene):
        self.current_pose = pose
        if self.terrain:
            return self.terrain_output(live_scene, pose)
        if live_scene:
            terminal=self.goal_history.terminal(live_scene,self.pass_route,pose,now,allow_drive=True)
            if terminal:
                return terminal
            result = self.route_output(pose, now, live_scene, plan, goal)
            if result:
                return result[0], result[1], None
            # The model can reacquire the chair on the same tick an old
            # search pivot yields to forward motion. Check that frame before
            # the next camera vote can open a bypass.
            if self.mode in ("FOLLOW", "SEARCH_MODEL") and self.scene_threat(live_scene,pose):
                return ZERO, "BYPASS_CHECK", None
        reorient = self.reacquire(plan, pose, now, live_scene)
        if reorient:
            return reorient[0], reorient[1], None

        mode = self.mode
        if (mode in ("SEARCH_TURN", "TARGET_CHECK", "SEARCH_MODEL") and live_scene
                and self.pass_route.sweep_obstructed(live_scene,self.search_direction,pose)):
            return ZERO, "PASS_LOOK_BLOCKED", None
        if mode == "TARGET_CHECK":
            err = wrap(self.candidate_ray-pose[2]) if self.candidate_ray is not None else 0.
            side = 1 if err>0 else -1
            if abs(err)<=.12 or not live_scene or not self.pass_route.pivot_room(live_scene,side,pose):
                return ZERO,mode,None
            return (0,0,side*TARGET_CHECK_TURN_RATE),mode,None
        if mode == "FOLLOW":
            linked = self.goal_support.matching(live_scene,pose)
            if linked and linked[0]-linked[2] <= self.pass_route.tail+.14:
                return ZERO,"TARGET_NEAR",None
            axes = limit(velocity(pose, goal),120,430)
            if (self.follow_bind_at is not None and now-self.follow_bind_at < 5.
                    and plan['waypoint'][0] > .015 and 0<=axes[0]<=60 and abs(axes[2])>165
                    and self.escape_forward_views>=2 and live_scene
                    and self.pass_route.pivot_room(live_scene,1 if axes[2]>0 else -1,pose)
                    and self.pass_route.short_clear(live_scene,pose,.16)[0]):
                return (62,0,185 if axes[2]>0 else -185),"FOLLOW_ROLL",None
            old=self.pass_route.nearby_history(pose)
            if old and path_gap(old,self.pass_route.rails,self.pass_route.tail,
                                axes[0]*.0012,axes[1]*.0012,axes[2]*.0012)<=.025:
                return ZERO,'PASS_WAIT_CLEAR',None
            return axes,mode,None
        if mode not in ("SEARCH_TURN", "SEARCH_MODEL"):
            return ZERO, "WAIT", None

        ahead_open = (self.open(1) and live_scene and live_scene.short_path_open()
                      and threat(live_scene, self.pass_route.rails) is None)
        if self.advance_origin is not None:
            if (not ahead_open or travelled(self.advance_origin, pose) >= .18
                    or now-self.advance_at > 4):
                self.reset_scan(pose)
            else:
                return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if (ahead_open and self.search_yaw is not None
                and abs(pose[2] - self.search_yaw) >= SCAN_BEFORE_ADVANCE):
            self.advance_origin, self.advance_at = pose[:2], now
            return (SEARCH_TRANSLATE, 0, 0), "SEARCH_ADVANCE", None
        if mode == "SEARCH_TURN":
            if self.rolling_origin is not None:
                if (self.escape_forward_views < 2 and live_scene and live_scene.short_path_open()
                        and 0 <= now-self.rolling_at <= .45):
                    return ZERO, "WAIT_NEW_VIEW", None
                if (self.bind_direction == self.search_direction and self.escape_forward_views >= 2
                        and live_scene and self.pass_route.pivot_room(live_scene, self.bind_direction)
                        and now-self.rolling_at < 1.8
                        and travelled(self.rolling_origin, pose) < .12
                        and abs(pose[2]-self.rolling_origin[2]) < .38):
                    return (80, 0, self.bind_direction*205), "SEARCH_ROLL", None
                self.rolling_origin = None
            return (0, 0, self.search_direction * TURN_RATE), mode, None
        axes = velocity(pose, goal)
        if live_scene and not self.open(1):
            side = self.choose_side(live_scene, plan)
            if side:
                self.search_direction = side
                self.mode = "SEARCH_TURN"
                return (0, 0, side*TURN_RATE), self.mode, None
            if self.search_direction:
                side = self.search_direction
            else:
                side = 1 if live_scene.near_floor[0] >= live_scene.near_floor[2] else -1
            if self.pass_route.pivot_room(live_scene, side):
                self.search_direction, self.mode = side, "SEARCH_TURN"
                return (0, 0, side*TURN_RATE), self.mode, None
            return ZERO, "SEARCH_WAIT_CLEAR", None
        axes = limit((max(0, axes[0]), axes[1], axes[2]), SEARCH_TRANSLATE, 220)
        return (ZERO if abs(axes[0]) < 15 else axes), mode, None
