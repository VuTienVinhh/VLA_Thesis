"""Install/rollback one STOP-only R22 module; never start the robot."""
import argparse,hashlib,json,os,shutil,socket,subprocess,sys,tempfile
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAME='velocity_stream.py'
MAN=json.loads((ROOT/'manifest.json').read_text('utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def install(web,archive,rollback=False):
    pc=web/'pc'; target=pc/NAME
    for name,wanted in MAN['original'].items():
        actual=sha(pc/name)
        allowed=(wanted,MAN['patched']) if name==NAME else (wanted,)
        if actual not in allowed:
            raise RuntimeError(f'SOURCE_MISMATCH {name}: {actual}; expected {allowed}. Restore exact R22 first.')
    for p in (web/'01_MO_WEB_DIEU_KHIEN.cmd',web/'robot_geometry.json',pc/'velocity_geometry.py'):
        if not p.is_file():raise FileNotFoundError(p)
    src=ROOT/('original' if rollback else 'patch')/NAME
    expected=MAN['original'][NAME] if rollback else MAN['patched']
    if sha(src)!=expected:raise RuntimeError('PACKAGE_HASH_MISMATCH')
    compile(src.read_bytes(),str(src),'exec')
    with socket.socket() as port:
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):port.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        port.bind(('127.0.0.1',8877))
        backup=archive/('stop_only_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        backup.mkdir(parents=True)
        shutil.copy2(target,backup/NAME)
        before=sha(target)
        if sha(backup/NAME)!=before:raise RuntimeError('BACKUP_HASH_MISMATCH')
        print('PC_BACKUP',backup,flush=True)
        with tempfile.TemporaryDirectory(dir=pc,prefix='stop_only_stage_') as tmp:
            staged=Path(tmp)/NAME
            try:
                shutil.copy2(src,staged);os.replace(staged,target)
                if sha(target)!=expected:raise RuntimeError('INSTALLED_HASH_MISMATCH')
                build='R22_LIGHTNAV_PASS' if rollback else 'R22_LIGHTNAV_STOP_ONLY'
                probe=f"from pathlib import Path; from pc import velocity_stream as s; assert Path(s.__file__).resolve()==(Path.cwd()/'pc'/'velocity_stream.py').resolve(); assert s.PC_BUILD=={build!r} and s.HUB_BUILD=='R17_DIRECTIONAL_EXIT'; print('PC_CHECK',s.PC_BUILD,s.HUB_BUILD)"
                env=dict(os.environ,PYTHONPATH=str(web))
                subprocess.run([sys.executable,'-X','utf8','-X','pycache_prefix='+str(Path(tmp)/'cache'),'-c',probe],cwd=web,env=env,check=True)
                if not rollback:
                    subprocess.run([sys.executable,'-X','utf8','-X','pycache_prefix='+str(Path(tmp)/'cache'),str(ROOT/'test_stop.py')],cwd=web,env=env,check=True)
                for name,wanted in MAN['original'].items():
                    if sha(pc/name)!=(expected if name==NAME else wanted):raise RuntimeError('POST_INSTALL_HASH_MISMATCH '+name)
            except BaseException:
                shutil.copy2(backup/NAME,staged);os.replace(staged,target)
                if sha(target)!=before:raise RuntimeError('ROLLBACK_HASH_MISMATCH')
                print('AUTOMATIC_ROLLBACK_OK',flush=True)
                raise
    print('R22_ORIGINAL_RESTORED' if rollback else 'VLA_R22_STOP_ONLY_INSTALLED',flush=True)
    print('No motor started. PENDING_REAL_ROBOT_TEST',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('web',type=Path);p.add_argument('archive',type=Path);p.add_argument('--rollback',action='store_true');a=p.parse_args()
    try:install(a.web.resolve(),a.archive.resolve(),a.rollback)
    except Exception as e:print('INSTALL_ERROR',e,file=sys.stderr);sys.exit(1)
