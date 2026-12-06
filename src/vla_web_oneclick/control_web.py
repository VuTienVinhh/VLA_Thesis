"""Loopback-only control page for one supervised, bounded VLA run."""
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
PY = Path.home() / 'Downloads/LightNav_Local_PC_v1/.ai_venv/Scripts/python.exe'
KEY = Path.home() / '.ssh/vla_robot_ed25519'
LOGS = ROOT / 'web_logs'
LOGS.mkdir(exist_ok=True)
HOST = '127.0.0.1'
PORT = 8877
MAX_ARCHIVE_FILE = 150 * 1024 * 1024
MAX_ARCHIVE_TOTAL = 250 * 1024 * 1024

WHEEL_NAMES = {'FL': 'trước trái', 'FR': 'trước phải',
               'RL': 'sau trái', 'RR': 'sau phải'}


def run_error(line, previous):
    prefix = 'PI: STOPPED,START_FAILED_'
    if line.startswith(prefix):
        wheel = WHEEL_NAMES.get(line.removeprefix(prefix))
        if wheel:
            return f"{line.removeprefix('PI: STOPPED,')} — Bánh {wheel} không đạt điều kiện khởi động."
    if previous and previous.startswith('START_FAILED_'):
        return previous
    if line.startswith(('ERROR:', 'ABORT,')):
        return line[:1200]
    return previous


def lightnav_post(path):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = 'http://127.0.0.1:8785'
    try:
        with opener.open(base + '/', timeout=3) as response:
            page = response.read().decode('utf-8')
        token = re.search(r'name="ui-token" content="([^"]+)"', page)
        if not token:
            raise ValueError('Không nhận ra giao diện LightNav trên cổng 8785.')
        request = urllib.request.Request(
            base + path, data=b'{}',
            headers={'Content-Type': 'application/json', 'X-UI-Token': token[1]})
        with opener.open(request, timeout=120 if path == '/api/reset-run' else 3) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404 and path == '/api/reset-run':
            raise ValueError('Cần khởi động lại LightNav để nạp chức năng Reset.') from error
        raise ValueError('LightNav báo lỗi khi thực hiện yêu cầu.') from error
    except OSError as error:
        raise ValueError('Không kết nối được LightNav trên cổng 8785.') from error


class Controller:
    def __init__(self):
        self.lock = threading.RLock()
        self.run = None
        self.proc = None
        self.reader = None
        self.motion_run = None
        self.phase = 'READY'
        self.last = []
        self.error = None
        self.finished = None
        self.export = None
        self.export_state = 'NONE'
        self.stream_plan = None

    def status(self):
        with self.lock:
            proc = self.proc
            out = {'phase': self.phase, 'active': proc is not None and proc.poll() is None,
                   'last': self.last[-75:], 'error': self.error, 'finished': self.finished,
                   'stream_plan': self.stream_plan, 'export_state': self.export_state,
                   'export_ready': self.export is not None and self.export.exists(),
                   'ssh_ready': KEY.exists(), 'python_ready': PY.exists()}
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open('http://127.0.0.1:8785/api/state', timeout=.6) as f:
                s = json.load(f)
            r = s.get('result') or {}
            out['ai'] = {'running': s.get('running'), 'camera_age_s':s.get('camera_age_s'),
                         'predict_ms':r.get('predict_ms'), 'result_age_s':r.get('age_s'),
                         'visible': (r.get('signals') or {}).get('visible'),
                         'instruction':s.get('instruction'), 'error':s.get('camera_error') or s.get('last_result_error')}
        except Exception:
            out['ai'] = None
        return out

    def start(self, instruction, history=8, *, observe_only=False):
        if not isinstance(instruction,str) or not instruction.strip() or len(instruction)>240:
            raise ValueError('Cần nhập câu lệnh dài 1–240 ký tự.')
        if type(history) is not int or history not in (4, 8):
            raise ValueError('Chọn 4 hoặc 8 ảnh.')
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise ValueError('Một lượt đang chạy. Bấm Dừng trước khi bắt đầu lượt khác.')
            if not PY.exists(): raise ValueError('Chưa có LightNav .ai_venv trong Downloads.')
            if not KEY.exists(): raise ValueError('Chưa thiết lập SSH một lần. Xem HUONG_DAN_VI.md.')
            prefix = 'services_' if observe_only else 'run_'
            run = LOGS / (time.strftime(prefix+'%Y%m%d_%H%M%S')+'_'+secrets.token_hex(3))
            run.mkdir()
            stop_file=run/'STOP_REQUESTED'
            log=run/'console.txt'
            command=[str(PY),'-u',str(ROOT/'start.py'),'--instruction',instruction.strip(),'--stop-file',str(stop_file),'--history',str(history)]
            if observe_only:
                command.append('--observe-only')
            creation = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            # Keep the log handle open in the reader thread until the child exits.
            proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
                                  bufsize=1,creationflags=creation)
            self.proc,self.run=proc,run
            if not observe_only:
                self.motion_run = run
            self.phase='STARTING_CAMERA_AI' if observe_only else 'STARTING'
            self.error=self.finished=None
            self.last=[];self.stream_plan=None
            self.reader = threading.Thread(target=self._read,args=(proc,log),daemon=True)
            self.reader.start()
            return {'started':True, 'message': 'Đang bật camera và AI để quan sát.' if observe_only else ''}

    def _read(self,proc,log):
        with log.open('w',encoding='utf-8',buffering=1) as f:
            for raw in proc.stdout:
                line=raw.rstrip('\r\n')
                if line.startswith('TOKEN,') or 'Authorization: Bearer' in line:
                    line='[secret redacted]'
                f.write(line+'\n')
                with self.lock:
                    self.last.append(line)
                    self.last=self.last[-150:]
                    if line.startswith('PHASE,'):self.phase=line.partition(',')[2]
                    if line.startswith('FINISHED,'): self.finished=line
                    self.error = run_error(line, self.error)
                    if line.startswith('STREAM_PLAN,'):
                        self.stream_plan = line.partition(',')[2]
            proc.wait()
            with self.lock:
                if self.proc is proc:
                    self.phase='STOPPED' if (self.run/'STOP_REQUESTED').exists() else ('DONE' if proc.returncode==0 else 'ERROR')
                    if proc.returncode and not self.error:self.error='Chương trình kết thúc với mã '+str(proc.returncode)

    def stop(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None: return {'requested':False}
            (self.run/'STOP_REQUESTED').touch()
            self.phase='STOPPING'
            return {'requested':True,'message':'Đã yêu cầu STOP. Nếu xe chưa dừng, ngắt nguồn động cơ.'}

    def pause_ai(self):
        with self.lock:
            stopped = self.stop()['requested']
            lightnav_post('/api/pause')
            message = 'Đã tạm dừng AI. Camera vẫn hiển thị.'
            if stopped:
                message += ' Đã gửi yêu cầu dừng xe.'
            return {'message': message}

    def reset_run(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None or (
                    self.reader is not None and self.reader.is_alive()):
                raise ValueError('Bấm Dừng xe và chờ lượt chạy kết thúc trước khi reset.')
            if self.export_state == 'WORKING':
                raise ValueError('Chờ Xuất log hoàn tất trước khi reset.')
            result = lightnav_post('/api/reset-run')
            paths = {run for run in (self.run, self.motion_run) if run is not None}
            failures = [result['cleanup_error']] if result.get('cleanup_error') else []
            for run in paths:
                try:
                    self.remove_run_logs(run)
                except OSError:
                    failures.append(str(run))
            self.run = self.motion_run = self.proc = self.reader = None
            self.last = []
            self.error = self.finished = self.stream_plan = None
            self.phase = 'READY'
            message = 'Đã reset. Bấm Bật Camera/AI để bắt đầu lượt mới.'
            if failures:
                message = 'Đã reset nhưng còn dữ liệu chưa xóa được: ' + ', '.join(failures)
            return {'message': message}

    def remove_run_logs(self, run):
        console = run / 'console.txt'
        if console.is_file():
            for line in console.read_text(encoding='utf-8').splitlines():
                match = re.fullmatch(r'VELOCITY_LOG,(.+[\\/])?(velocity_[0-9_]+[.]jsonl)', line)
                if match:
                    (ROOT / 'pc' / 'logs' / match[2]).unlink(missing_ok=True)
        shutil.rmtree(run)

    def export_logs(self):
        with self.lock:
            if self.export_state=='WORKING':return {'started':False}
            self.export_state='WORKING';self.export=None
        threading.Thread(target=self._export,daemon=True).start()
        return {'started':True}

    def _export(self):
        try:
            out=LOGS/('VLA_DEBUG_'+time.strftime('%Y%m%d_%H%M%S')+'_'+secrets.token_hex(3)+'.zip')
            with self.lock: run=self.run
            temp=LOGS/('pi_collection_'+str(int(time.time()*1000)))
            temp.mkdir()
            try:
                if KEY.exists():
                    # BatchMode makes export noninteractive. Failure is recorded in the archive.
                    cp=subprocess.run(['scp','-B','-i',str(KEY),'-o','BatchMode=yes',
                        '-o','ConnectTimeout=5','-r','admin123@192.168.1.45:/home/admin123/mecanum_robot/tests/logs_long_pilot',str(temp)],
                        capture_output=True,text=True,timeout=25)
                    if cp.returncode: (temp/'PI_COLLECTION_ERROR.txt').write_text(cp.stderr[-2000:],encoding='utf-8')
                else:(temp/'PI_COLLECTION_ERROR.txt').write_text('SSH key missing',encoding='utf-8')
            except Exception as e:(temp/'PI_COLLECTION_ERROR.txt').write_text(repr(e),encoding='utf-8')
            candidates=[]; session_folder=None
            if run:candidates.append((run,'web_run'))
            candidates.append((ROOT/'pc/logs','pc_logs'))
            candidates.append((temp,'pi_logs'))
            try:
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open('http://127.0.0.1:8785/api/state',timeout=2) as f:s=json.load(f)
                folder=Path(s['run_folder'])
                if folder.is_dir() and folder.name.startswith('session_'):
                    session_folder=folder
            except Exception:pass
            with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
                archive.writestr('README.txt','Contains current PC, Pi, web and selected LightNav jobs/images. Each file limited to 150 MiB; total input limited to 250 MiB. Review images before sharing.\n')
                used=0; skipped=0; added=set()
                def add(path,label,base):
                    nonlocal used,skipped
                    arc=label+'/'+path.relative_to(base).as_posix()
                    if arc in added:return
                    if path.is_symlink() or not path.is_file():return
                    size=path.stat().st_size
                    if size>MAX_ARCHIVE_FILE or used+size>MAX_ARCHIVE_TOTAL:
                        skipped+=1;return
                    archive.write(path,arcname=arc)
                    added.add(arc);used+=size
                for folder,label in candidates:
                    if not folder.exists():continue
                    for path in folder.rglob('*'):
                        add(path,label,folder)
                if session_folder:
                    for name in ('session.json','events.jsonl','frames.jsonl'):
                        add(session_folder/name,'lightnav_session',session_folder)
                    recent=[p for p in (session_folder/'jobs').glob('*.json') if not run or p.stat().st_mtime>=run.stat().st_mtime-5]
                    if not recent:recent=sorted((session_folder/'jobs').glob('*.json'),key=lambda p:p.stat().st_mtime)[-100:]
                    for job in sorted(recent,key=lambda p:p.stat().st_mtime)[-250:]:
                        add(job,'lightnav_session',session_folder)
                        result=session_folder/'results'/job.name
                        add(result,'lightnav_session',session_folder)
                        try:
                            for frame in json.loads(job.read_text(encoding='utf-8')).get('frames',[]):
                                rel=frame.get('path','')
                                if isinstance(rel,str) and rel.startswith('frames/') and '/' not in rel[7:]:
                                    add(session_folder/rel,'lightnav_session',session_folder)
                        except (ValueError,OSError,TypeError):pass
                archive.writestr('EXPORT_NOTE.txt',f'Selected {used} uncompressed bytes; {skipped} files skipped by size limit. LightNav images are limited to input frames referenced by recent inference jobs.\n')
            shutil.rmtree(temp,ignore_errors=True)
            with self.lock:self.export,self.export_state=out,'READY'
        except Exception as e:
            with self.lock:self.export_state='ERROR: '+repr(e)


CONTROL=Controller()
CSRF=secrets.token_urlsafe(32)
PAGE='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LightNav · Điều khiển</title>
<style>body{font:14px system-ui;background:#071b29;color:#e8f3ff;margin:0}header{position:sticky;top:0;z-index:2;background:#102c3e;border-bottom:1px solid #345469;padding:8px 16px}button{background:#61b7ef;border:0;border-radius:6px;padding:8px 12px;font-weight:bold;cursor:pointer;margin:2px}button.stop{background:#ff766f}input{width:min(38vw,480px);padding:8px;border-radius:5px;background:#061722;color:white;border:1px solid #557}iframe{width:100%;height:calc(100vh - 120px);border:0;display:block}#events{display:none;max-height:120px;overflow:auto}#events.show{display:block}.danger{color:#ffc4ac}a{color:#8dd4ff}</style>
<header><strong>LightNav Velocity</strong> · <button id="services">Bật Camera/AI (quan sát)</button><input id="task" placeholder="Nhập câu lệnh cho LightNav" aria-label="Câu lệnh AI" maxlength="240"><label>Ảnh cho AI <select id="driveHistory"><option value="8">8 ảnh</option><option value="4">4 ảnh (nhanh)</option></select></label> <button id="start">Bắt đầu xe</button><button id="stop" class="stop">Dừng xe</button><button id="pauseAI" disabled>Tạm dừng AI</button><button id="resetRun" disabled>Reset lượt</button><button id="export">Xuất log</button><span id="exportStatus" role="status"></span><a id="download" href="/api/download" hidden>Tải ZIP</a><button id="toggle">Chi tiết</button><span id="phase"></span><span class="danger" id="msg"></span><div id="ai"></div><pre id="events"></pre></header>
<iframe id="lightnav" title="Giao diện LightNav cũ: camera và bản đồ điều hướng" src="about:blank"></iframe>
<script>const csrf='__CSRF__';let loaded=false;
function taskSettings() {
    return {instruction: document.querySelector('#task').value,
            history: Number(document.querySelector('#driveHistory').value)};
}
async function post(path,data={}){let r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-VLA-CSRF':csrf},body:JSON.stringify(data)});let x=await r.json();if(!r.ok)throw Error(x.error||r.status);return x}function message(x){document.querySelector('#msg').textContent=x}document.querySelector('#services').onclick=async()=>{try{message((await post('/api/services',taskSettings())).message)}catch(e){message(e.message)}};document.querySelector('#start').onclick=async()=>{try{message('');await post('/api/start',taskSettings())}catch(e){message(e.message)}};document.querySelector('#stop').onclick=async()=>{try{message((await post('/api/stop')).message||'Không có lượt đang chạy')}catch(e){message(e.message)}};document.querySelector('#export').onclick=async()=>{try{await post('/api/export')}catch(e){message(e.message)}};document.querySelector('#toggle').onclick=()=>document.querySelector('#events').classList.toggle('show');document.querySelector('#pauseAI').onclick=async()=>{try{message((await post('/api/pause-ai')).message)}catch(e){message(e.message)}};
let resetting=false;
document.querySelector('#resetRun').onclick=async()=>{
    if(resetting||!confirm('Xóa ảnh, kết quả AI và log tạm của lượt hiện tại? Hãy tải ZIP trước nếu cần giữ.'))return;
    resetting=true;
    document.querySelector('#resetRun').disabled=true;
    message('Đang reset…');
    try{
        let result=await post('/api/reset-run');
        document.querySelector('#lightnav').src='about:blank';loaded=false;
        message(result.message);
    }catch(e){message(e.message)}
    finally{resetting=false}
};
async function poll(){try{let r=await fetch('/api/status',{cache:'no-store'});let s=await r.json();document.querySelector('#pauseAI').disabled=resetting||!s.ai||!s.ai.running;document.querySelector('#resetRun').disabled=resetting||!s.ai||s.active||s.export_state==='WORKING';document.querySelector('#phase').textContent=' · '+s.phase+(s.finished?' · '+s.finished:'');document.querySelector('#events').textContent=s.last.join(String.fromCharCode(10));document.querySelector('#ai').textContent=s.ai?(s.ai.running?'':'AI tạm dừng · ')+'Camera '+Number(s.ai.camera_age_s||0).toFixed(2)+' s · AI '+Math.round(s.ai.predict_ms||0)+' ms'+(s.stream_plan?' · '+s.stream_plan:'')+(s.ai.error?' · Lỗi: '+s.ai.error:''):'Camera/LightNav chưa bật. Bấm Bật Camera/AI để xem dự đoán.';document.querySelector('#download').hidden=!s.export_ready;document.querySelector('#export').disabled=s.export_state==='WORKING';document.querySelector('#exportStatus').textContent=s.export_state==='WORKING'?' Đang gom log… ':s.export_state==='READY'?' Đã gom log xong. ':s.export_state.startsWith('ERROR')?' Xuất log lỗi. ':'';if(s.ai&&!loaded){document.querySelector('#lightnav').src='http://127.0.0.1:8785/?view=embedded';loaded=true}if(!s.ai&&loaded){document.querySelector('#lightnav').src='about:blank';loaded=false}if(s.export_state.startsWith('ERROR'))message(s.export_state);if(s.error)message(s.error)}catch(e){message(e.message)}}setInterval(poll,600);poll();</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,code,obj):
        data=json.dumps(obj,ensure_ascii=False).encode('utf-8')
        self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path=='/':
            data=PAGE.replace('__CSRF__',CSRF).encode()
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        elif self.path=='/api/status':self.send(200,CONTROL.status())
        elif self.path=='/api/download':
            with CONTROL.lock: path=CONTROL.export
            if path is None or not path.exists():return self.send(404,{'error':'Chưa có ZIP'})
            self.send_response(200);self.send_header('Content-Type','application/zip')
            self.send_header('Content-Disposition','attachment; filename="'+path.name+'"')
            self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
            with path.open('rb') as f:shutil.copyfileobj(f,self.wfile)
        else:self.send(404,{'error':'Not found'})
    def do_POST(self):
        if self.headers.get('X-VLA-CSRF') != CSRF or self.headers.get('Origin') not in (None,'http://127.0.0.1:8877'):
            return self.send(403,{'error':'Invalid control request'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<1024:raise ValueError('Invalid request size')
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):raise ValueError('Invalid JSON')
            if self.path=='/api/start':result=CONTROL.start(body.get('instruction'), body.get('history', 8))
            elif self.path=='/api/services':
                result=CONTROL.start(body.get('instruction'), body.get('history', 8), observe_only=True)
            elif self.path=='/api/stop':result=CONTROL.stop()
            elif self.path=='/api/pause-ai':result=CONTROL.pause_ai()
            elif self.path=='/api/reset-run':result=CONTROL.reset_run()
            elif self.path=='/api/export':result=CONTROL.export_logs()
            else:return self.send(404,{'error':'Not found'})
            self.send(200,result)
        except (ValueError,TypeError) as e:self.send(409,{'error':str(e)})


def main():
    server=ThreadingHTTPServer((HOST,PORT),Handler)
    print('VLA_WEB,http://127.0.0.1:'+str(PORT),flush=True)
    webbrowser.open('http://127.0.0.1:'+str(PORT))
    try:server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:CONTROL.stop()
    finally:server.server_close()


if __name__=='__main__':main()
