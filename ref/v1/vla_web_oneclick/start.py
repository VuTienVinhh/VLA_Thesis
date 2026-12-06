"""Start observation or one bounded LightNav velocity session."""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pc.velocity_geometry import load_geometry
from pc.velocity_stream import start_stream
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=Path.home()/'Downloads/LightNav_Local_PC_v1'
KEY=Path.home()/'.ssh/vla_robot_ed25519'
LOGIN='admin123@192.168.1.45'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
STOP_FILE=None
def halt():
    if STOP_FILE is not None and STOP_FILE.exists():
        raise KeyboardInterrupt('WEB_STOP')
def fetch(url,body=None,headers=None):
    data=None if body is None else json.dumps(body).encode()
    with OPENER.open(urllib.request.Request(url,data=data,headers=headers or {}),timeout=3) as f:return f.read()
def state():return json.loads(fetch('http://127.0.0.1:8785/api/state'))
def ssh(command):return ['ssh','-T','-i',str(KEY),'-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2',LOGIN,command]
def setup():
    KEY.parent.mkdir(exist_ok=True)
    if not KEY.exists():subprocess.run(['ssh-keygen','-t','ed25519','-f',str(KEY),'-N','','-C','vla-robot-start'],check=True)
    pub=Path(str(KEY)+'.pub').read_text().strip()
    code="from pathlib import Path; import sys,os; p=Path.home()/'.ssh'; p.mkdir(mode=0o700,exist_ok=True); p.chmod(0o700); f=p/'authorized_keys'; key=sys.stdin.read().strip(); old=f.read_text() if f.exists() else ''; f.write_text(old if key in old.splitlines() else old.rstrip()+'\\n'+key+'\\n'); f.chmod(0o600); print('SSH_KEY_READY')"
    subprocess.run(['ssh',LOGIN,'python3 -c '+shlex.quote(code)],input=pub,text=True,check=True)
    subprocess.run(ssh("python3 -c \"print('PASSWORDLESS_OK')\""),check=True)
    print('SETUP_OK: subsequent startup needs no SSH password. Keep this Windows account/key private.')
def diag():
    dest=ROOT/'startup_logs';dest.mkdir(exist_ok=True)
    try:
        p=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=5)
        (dest/'gpu_status.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
    except (OSError,subprocess.TimeoutExpired) as e:(dest/'gpu_status.txt').write_text(str(e))
def start_ai(instruction, history=8):
    page=fetch('http://127.0.0.1:8785/').decode()
    match=re.search(r'name="ui-token" content="([^"]+)"',page)
    if not match:raise RuntimeError('UI token missing: this launcher expects the installed LightNav Only UI.')
    fetch('http://127.0.0.1:8785/api/start',{'instruction':instruction,'history':history},{'Content-Type':'application/json','X-UI-Token':match.group(1)})
def preflight(instruction):
    print('Checking AI: waiting for a fresh result. No motion yet.',flush=True)
    seen=set();end=time.monotonic()+90
    while time.monotonic()<end:
        halt()
        s=state();r=s.get('result') or {};job=r.get('job_id')
        if job and job not in seen:
            seen.add(job)
            predict,age=r.get('predict_ms'),r.get('age_s')
            camera_age=s.get('camera_age_s')
            good=(s.get('running') is True and not any(s.get(k) for k in ('camera_error','record_error','last_result_error'))
                  and (s.get('worker') or {}).get('state')=='READY' and r.get('status')=='ok'
                  and r.get('stale') is False and r.get('discarded_from_live') is False
                  and r.get('session') == s.get('session') and r.get('generation') == s.get('generation')
                  and r.get('instruction') == s.get('instruction') == instruction
                  and isinstance(age,(int,float)) and 0 <= age <= 2
                  and isinstance(camera_age,(int,float)) and 0 <= camera_age <= .5)
            print(f'AI_RESULT,predict_ms={predict},age_s={age},pass={good}',flush=True)
            if good:
                print('AI_READY_CHECK_OK',flush=True)
                return s["session"], s["generation"], s["instruction"]
        time.sleep(.15)
    diag()
    raise RuntimeError('NO_FRESH_LIGHTNAV_RESULT. No MOVE sent. See startup_logs/gpu_status.txt.')
def ensure_services(children):
    try:fetch('http://192.168.1.45:8080/frame.jpg')
    except Exception:
        camera=subprocess.Popen(ssh('python3 /home/admin123/camera_live/camera_web_mjpeg.py --host 192.168.1.45 --fps 15 --width 640 --height 480'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL)
        children.append(camera)
    try:state()
    except Exception:
        entry=PROJECT/'LightNav_Only/run_lightnav.py'
        if not entry.exists():raise RuntimeError('Missing '+str(entry))
        python = PROJECT / '.ai_venv/Scripts/python.exe'
        if not python.exists():
            raise RuntimeError('Missing ' + str(python))
        logs = ROOT / 'startup_logs'
        logs.mkdir(exist_ok=True)
        log_path = logs / ('lightnav_' + time.strftime('%Y%m%d_%H%M%S') + '.log')
        print('LIGHTNAV_START_LOG,' + str(log_path), flush=True)
        with log_path.open('w', encoding='utf-8') as log:
            web_process = subprocess.Popen(
                [str(python), '-X', 'utf8', '-u', str(entry)], cwd=str(entry.parent),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        end=time.monotonic()+90
        while True:
            halt()
            try:state();break
            except Exception:
                if web_process.poll() is not None:
                    detail = log_path.read_text(encoding='utf-8', errors='replace')[-5000:]
                    print(detail, flush=True)
                    raise RuntimeError('LIGHTNAV_START_FAILED. See ' + str(log_path))
                if time.monotonic()>end:raise RuntimeError('WEB_START_TIMEOUT. See ' + str(log_path))
                time.sleep(.5)
    end=time.monotonic()+12
    while True:
        halt()
        try:fetch('http://192.168.1.45:8080/frame.jpg');break
        except Exception:
            if time.monotonic()>end:raise RuntimeError('CAMERA_START_TIMEOUT')
            time.sleep(.3)
    print('SERVICES_READY,NO_MOTION',flush=True)

def main(instruction='Go to the chair and stop.', stop_file=None, services_only=False, history=8, *, observe_only=False):
    global STOP_FILE
    STOP_FILE=Path(stop_file) if stop_file else None
    if not instruction.strip() or len(instruction)>240: raise ValueError('Instruction must contain 1-240 characters')
    halt()
    geometry = None if services_only or observe_only else load_geometry(ROOT/'robot_geometry.json')
    if not KEY.exists():raise RuntimeError('Run 00_CAI_SSH_MOT_LAN.cmd once first.')
    subprocess.run(ssh("python3 -c \"print('SSH_OK')\""),check=True)
    print('Starting camera / web / AI. Closing this window requests STOP.',flush=True)
    children=[]
    try:
        print('PHASE,CAMERA',flush=True)
        ensure_services(children)
        if services_only:
            children.clear()  # leave the camera SSH process running after this launcher exits
            return
        halt(); print('PHASE,AI_PREFLIGHT',flush=True)
        print(f'AI_SETTINGS,history={history},controller=velocity_stream', flush=True)
        start_ai(instruction, history)
        identity=preflight(instruction.strip())
        if observe_only:
            children.clear()  # Keep the camera available after observation startup exits.
            print('OBSERVATION_READY,NO_MOTION',flush=True)
            return
        # Do not stop an existing motion owner automatically.
        check="import socket,sys,errno; s=socket.socket(); s.settimeout(2); code=s.connect_ex(('127.0.0.1',8790)); s.close(); print('PORT_CHECK',code); sys.exit(0 if code == errno.ECONNREFUSED else 10 if code == 0 else 20)"
        p=subprocess.run(ssh('python3 -c '+shlex.quote(check)),capture_output=True,text=True,timeout=8)
        if p.returncode == 10:
            raise RuntimeError('OLD_MOTION_SERVER_RUNNING: Pi port 8790 has a listening server. Close its terminal with Ctrl+C before retrying.')
        if p.returncode:
            raise RuntimeError('PI_PORT_CHECK_FAILED: ' + (p.stdout + p.stderr)[-1200:])
        halt()
        start_stream(ssh, geometry, identity, halt)
    finally:
        for p in reversed(children):
            if p.poll() is None:p.terminate()
        print('STARTER_ENDED. Camera/web that were already open remain open.',flush=True)
if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser()
        parser.add_argument('--setup',action='store_true')
        parser.add_argument('--instruction',default='Go to the chair and stop.')
        parser.add_argument('--stop-file')
        parser.add_argument('--services-only',action='store_true')
        parser.add_argument('--observe-only',action='store_true')
        parser.add_argument('--history', type=int, choices=(4, 8), default=8)
        args=parser.parse_args()
        if args.setup:setup()
        else:main(args.instruction, args.stop_file, args.services_only, args.history, observe_only=args.observe_only)
    except KeyboardInterrupt:print('USER_STOP',flush=True)
    except Exception as e:print('ERROR:',e,flush=True);sys.exit(1)
