"""Install R22 in an existing LightNav PC controller, or restore its PC backup."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = ('jug_vision.py', 'chair_vision.py', 'obstacle_pass.py', 'motion_policy.py', 'velocity_stream.py')
FILES = BASE + ('floor_objects.py', 'goal_memory.py', 'passage_geometry.py',
                'target_history.py','floor_camera.py','calibrate_floor.py')
BACKUP_PREFIX = 'backup_truoc_r22_'
MANIFEST = 'manifest.json'
PROBE = """
from pathlib import Path
from pc import velocity_stream as stream
from pc.chair_vision import Scene
from pc.motion_policy import MotionPolicy
from pc.obstacle_pass import footprint
if Path(stream.__file__).resolve() != (Path.cwd()/'pc'/'velocity_stream.py').resolve():
    raise RuntimeError('Sai thu muc web')
if stream.PC_BUILD != 'R22_LIGHTNAV_PASS' or stream.HUB_BUILD != 'R17_DIRECTIONAL_EXIT':
    raise RuntimeError('Sai phien ban bo dieu khien')
policy = MotionPolicy(*footprint())
empty = Scene((), False, (0.,0.,0.))
if policy.pass_route.short_clear(empty,(0,0,0),.12)[0] or policy.memory.last or policy.goal_history.landmarks:
    raise RuntimeError('Kiem tra trang thai khoi dong that bai')
print('PC_CHECK',stream.PC_BUILD,stream.HUB_BUILD)
"""


def hashes(folder):
    return {name: hashlib.sha256((folder/name).read_bytes()).hexdigest()
            if (folder/name).is_file() else None for name in FILES}


def set_file(src, dest, name, scratch):
    target = dest/name
    if not (src/name).is_file():
        target.unlink(missing_ok=True)
        return
    staged = scratch/name
    shutil.copy2(src/name, staged)
    os.replace(staged, target)


def install(web, restore):
    pc = web/'pc'
    package = Path(__file__).resolve().parent/'pc'
    source = restore.resolve() if restore else package
    for f in (web/'01_MO_WEB_DIEU_KHIEN.cmd', web/'robot_geometry.json', pc/'velocity_geometry.py'):
        if not f.is_file():
            raise FileNotFoundError(f)
    for name in BASE:
        if not (pc/name).is_file():
            raise FileNotFoundError(f'Can thu muc web dang chay R21. Thieu {pc/name}')
    if restore and (source.parent != web or not source.name.startswith(BACKUP_PREFIX)):
        raise ValueError('Chon thu muc backup_truoc_r22_... ngay trong thu muc web.')
    with socket.socket() as port:
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            port.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        try:
            port.bind(('127.0.0.1',8877))
        except OSError as exc:
            raise RuntimeError('Cong 8877 dang ban. Dung xe va dong terminal web roi chay lai.') from exc
        target = hashes(source)
        current = hashes(pc)
        if restore:
            recorded = json.loads((source/MANIFEST).read_text('utf-8'))
            if target != recorded or any(not target[n] for n in BASE):
                raise ValueError('Ban sao luu thieu tep hoac sai ma SHA-256.')
        elif any(h is None for h in target.values()):
            raise FileNotFoundError('Goi R22 thieu module. Giai nen lai file ZIP.')
        for name,value in target.items():
            if value:
                compile((source/name).read_bytes(), str(source/name), 'exec')
        changed = [n for n in FILES if target[n] != current[n]]
        with TemporaryDirectory(dir=web,prefix='r22_stage_') as temp:
            scratch = Path(temp)
            if changed:
                backup = web/(BACKUP_PREFIX + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
                backup.mkdir()
                for name, value in current.items():
                    if value:
                        shutil.copy2(pc/name,backup/name)
                if hashes(backup) != current:
                    raise RuntimeError('Khong xac minh duoc ban sao luu.')
                (backup/MANIFEST).write_text(json.dumps(current,indent=2),'utf-8')
                print('PC_BACKUP', backup, flush=True)
            done = []
            try:
                for name in changed:
                    set_file(source,pc,name,scratch)
                    done.append(name)
                if hashes(pc) != target:
                    raise RuntimeError('Kiem tra tep vua cai that bai.')
                if not restore:
                    subprocess.run([sys.executable,'-X','utf8','-X','pycache_prefix='+str(scratch/'cache'),
                                    '-c',PROBE], cwd=web,check=True)
            except BaseException:
                for name in reversed(done):
                    set_file(backup,pc,name,scratch)
                raise
    print('PC_RESTORED' if restore else 'VLA_R22_PC_INSTALLED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('web',type=Path)
    parser.add_argument('--restore',type=Path)
    args = parser.parse_args()
    try:
        install(args.web.resolve(), args.restore)
    except (OSError,RuntimeError,ValueError,subprocess.CalledProcessError) as exc:
        print('INSTALL_ERROR', exc, file=sys.stderr)
        sys.exit(1)
