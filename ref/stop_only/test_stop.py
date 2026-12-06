"""Offline ControlLoop.run integration: synthetic state/clock, no hardware or network."""
import io, json, unittest, tempfile
from pathlib import Path
from contextlib import redirect_stdout
from collections import deque
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import patch
from pc import velocity_stream as s
from pc.velocity_geometry import Geometry
from pc.motion_policy import ZERO
from pc.chair_vision import Scene

IDENTITY = ('session', 1, 'Go to the target and stop.')

def state(now, at, job='stop', visible=True, opos=316, stop=True, stale=False, generation=1):
    r = dict(status='ok', stale=stale, discarded_from_live=False, session=IDENTITY[0], generation=generation,
             instruction=IDENTITY[2], observed_frame_seqs=[100], frame_seq=100, job_id=job,
             frame_received_mono=at, decoder_stop=stop,
             signals=dict(stop=stop, visible=visible, apos_id=1299 if stop else 500, opos_id=opos),
             convention=s.CONVENTION, waypoints=[[.10,0,0]])
    return dict(session=IDENTITY[0], generation=1, instruction=IDENTITY[2], running=True,
                camera_age_s=.02, worker=dict(age_s=.01,state='READY'), state_mono=now, result=r)

class FakeLoop:
    def __init__(self, sequence, stage='', terrain=False, with_vision=False):
        self.now=100.; self.sequence=sequence; self.index=0; self.wire=io.BytesIO(); self.log=io.StringIO()
        self.scene=Scene((),False,(1.,1.,1.)); self.vision=SimpleNamespace(live=None,examined=None,requested=None) if with_vision else None
        self.ai=SimpleNamespace(newest=None)
        self.loop=s.ControlLoop(SimpleNamespace(stdin=self.wire),SimpleQueue(),self.ai,Geometry(188,185),IDENTITY,self.log,self.halt,self.vision)
        self.loop.wait_ready=lambda:None
        self.loop.receive=self.receive
        self.loop.hold_for_feedback=lambda now:False
        self.loop.motion.pass_route.stage=stage
        if stage:self.loop.motion.pass_route.entry=(0.,0.,0.);self.loop.motion.pass_route.center=(.5,.2)
        self.loop.motion.terrain=terrain
        self.loop.plan={'at':99.5,'job':'old','frame':90};self.loop.goal=(.3,0,0)
        self.loop.ramp.axes=(100,0,100)
        self.loop.reported_mode='PASS_CREEP' if stage else 'FOLLOW'
        self.accepted=[]
        if with_vision:
            self.loop.motion.observe_scene=lambda *a:self.scene
            self.loop.accept_plan=self.accept
            self.loop.motion.output=lambda *a:((50,0,0),'FOLLOW',None)
    def accept(self,prediction,capture,pose,scene,now):
        self.accepted.append(prediction['job']); self.loop.plan=prediction;self.loop.goal=(.3,0,0);return True
    def halt(self):
        if self.index>=len(self.sequence):raise KeyboardInterrupt
    def receive(self):
        self.now+=.1
        self.loop.odom.add(self.now-.001,(0,0,0,0))
        self.loop.odom.history.appendleft((99.,(0.,0.,0.))) if len(self.loop.odom.history)==1 else None
        st=self.sequence[self.index](self.now); self.index+=1
        self.ai.newest=self.now,st
        if self.vision:
            self.vision.live=(self.now-.01,100,self.scene)
            self.vision.examined=(st['result']['job_id'], self.scene)
    def run(self):
        with patch.object(s.time,'monotonic',lambda:self.now), patch.object(s.time,'sleep',lambda _:None):
            try:return self.loop.run()
            except KeyboardInterrupt:return 'TEST_END'
    def axes(self):return [tuple(map(int,l.split(',')[2:])) for l in self.wire.getvalue().decode().splitlines()]
    def events(self):return [json.loads(l) for l in self.log.getvalue().splitlines()]

class StopTests(unittest.TestCase):
    def test_visible_stop_in_follow(self):
        f=FakeLoop([lambda t:state(t,t-.5)]);self.assertEqual(f.run(),'AI_STOP');self.assertEqual(f.axes(),[ZERO]);self.assertIsNone(f.loop.plan)
    def test_visible_stop_in_bypass(self):
        f=FakeLoop([lambda t:state(t,t-.5)],stage='along');self.assertEqual(f.run(),'AI_STOP');self.assertEqual(f.axes(),[ZERO])
    def test_visible_stop_in_terrain(self):
        f=FakeLoop([lambda t:state(t,t-.5)],terrain=True);self.assertEqual(f.run(),'AI_STOP');self.assertEqual(f.axes(),[ZERO])
    def test_ambiguous_stop_no_movement(self):
        f=FakeLoop([lambda t:state(t,t-.5,visible=False)]*5,stage='along');self.assertEqual(f.run(),'TEST_END');self.assertTrue(f.axes());self.assertTrue(all(a==ZERO for a in f.axes()))
    def test_invalid_target_point_no_finish(self):
        f=FakeLoop([lambda t:state(t,t-.5,opos=0)]*3);self.assertEqual(f.run(),'TEST_END');self.assertTrue(all(a==ZERO for a in f.axes()))
    def test_stale_stop_not_accepted(self):
        self.assertIsNone(s.model_result(state(100,99.8,stale=True)))
    def test_wrong_generation_not_accepted(self):
        self.assertIsNone(s.model_result(state(100,99.8,generation=2)))
    def test_old_frame_not_accepted(self):
        self.assertIsNone(s.model_result(state(100,97.0)))
    def test_no_resume_from_pre_stop_frame(self):
        f=FakeLoop([lambda t:state(t,t-.5,visible=False),lambda t:state(t,100.05,job='oldmove',stop=False)],with_vision=True)
        self.assertEqual(f.run(),'TEST_END');self.assertEqual(f.accepted,[]);self.assertTrue(all(a==ZERO for a in f.axes()))
    def test_resume_from_new_post_stop_frame(self):
        f=FakeLoop([lambda t:state(t,t-.5,visible=False),lambda t:state(t,100.15,job='newmove',stop=False)],with_vision=True)
        self.assertEqual(f.run(),'TEST_END');self.assertEqual(f.accepted,['newmove']);self.assertTrue(any(a!=ZERO for a in f.axes()))
    def test_normal_prediction_unchanged(self):
        f=FakeLoop([lambda t:state(t,t-.05,job='move',stop=False)],with_vision=True);self.assertEqual(f.run(),'TEST_END');self.assertEqual(f.accepted,['move']);self.assertTrue(any(a!=ZERO for a in f.axes()))

class ShutdownTests(unittest.TestCase):
    def check_shutdown(self, confirmed):
        wire=[]; output=io.StringIO()
        class Pipe:
            def write(self,b):wire.append(b)
            def close(self):pass
        class Process:
            stdin=Pipe();stdout=Pipe()
            def poll(self):return None
            def wait(self,timeout):return 0
        class Thread:
            def __init__(self,target,args,daemon):self.inbox=args[1]
            def start(self):
                if confirmed:self.inbox.put((100.,'STOPPED,QUIT'))
            def join(self,timeout):pass
        class Reader:
            def close(self):pass
        class Control:
            def __init__(self,process,inbox,ai,geometry,identity,log,halt,vision):
                self.vision=vision;self.motion=SimpleNamespace(pass_route=SimpleNamespace(rails=.2025,tail=.1825))
            def event(self,*a,**k):pass
            def run(self):return 'AI_STOP'
        with tempfile.TemporaryDirectory() as tmp, patch.object(s,'__file__',str(Path(tmp)/'velocity_stream.py')), patch.object(s.subprocess,'Popen',lambda *a,**k:Process()), patch.object(s,'Thread',Thread), patch.object(s,'AIReader',Reader),patch.object(s,'VisionReader',Reader),patch.object(s,'ControlLoop',Control),redirect_stdout(output):
            if confirmed:s.start_stream(lambda _:[],Geometry(188,185),IDENTITY,lambda:None)
            else:
                with self.assertRaisesRegex(RuntimeError,'VELOCITY_STOP_UNCONFIRMED'):s.start_stream(lambda _:[],Geometry(188,185),IDENTITY,lambda:None)
        self.assertIn(b'STOP\n',wire)
        self.assertEqual('FINISHED,AI_STOP' in output.getvalue(),confirmed)
    def test_finish_requires_hub_confirmation(self):self.check_shutdown(True)
    def test_missing_hub_confirmation_no_finish(self):self.check_shutdown(False)

if __name__=='__main__':unittest.main()
