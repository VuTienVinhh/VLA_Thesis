"""Restore the exact supplied R22 PC patch; archive later updates, never delete them."""
import argparse, hashlib, json, os, re, shutil, socket, subprocess, sys, zipfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAN = json.loads((HERE/'manifest.json').read_text('utf-8'))
ORIGINAL = HERE/'VLA_R22_LIGHTNAV_NE_HAI_VAT.zip'
LATER = r'(?:R22[A-H](?:_|$)|R2[345](?:_|$)|R22_(?:HELMET_MAP|OBSTACLE_CORRIDOR|GOAL_OBSTACLE_FIX|NAVIGATION_PRIORITY|FINISH_PRIORITY|BASELINE_MAP_AUDIT|ORIGINAL_CAM_MAP|CLEAN_ONLY)(?:_|$))'
PKG = re.compile(r'^VLA_(?:'+LATER+r'|R18_RECOVERY_KIT(?:_|$)|SOURCE_COMPARE(?:_|$))', re.I)
TOOLS = re.compile(r'^(?:cai_r(?:22[a-h]|2[345])\.py|CAI_(?:VA_MO_)?R(?:22[a-h]|2[345])(?:_SHADOW)?\.(?:cmd|ps1)|kiem_tra_r22[a-h]\.py|XAC_NHAN_VUNG_XOAY_R22D\.cmd|02_DO_SAN_R25\.cmd|03_KHOI_PHUC_R2[34]\.cmd|04_XEM_LOG_R25\.cmd|02_VUNG_XOAY\.cmd|CAI_R22_(?:GOC|HELMET|OBSTACLE|FIX|NAV|FINISH)\.ps1|ROLLBACK_R22_(?:NAV|FINISH)\.ps1|KHOI_PHUC_R22\.ps1|DON_SACH_R22\.ps1)$',re.I)
CONFIG = ['navigation_geometry_r22b.json','floor_grid_r22b.json','navigation_geometry_r23.json','camera_ground_r23.json','start_area_once_r24.json','turn_start_once_r22d.json','camera_floor_grid_r25.json','floor_grid_r25_active.json','navigation_geometry_r22b.example.json','navigation_geometry_r23.example.json','VLA_CLEARANCE_VIEW.html']

def sha(b): return hashlib.sha256(b).hexdigest()
def present(p): return p.exists() or p.is_symlink()
def linked(p):
    return p.is_symlink() or (present(p) and bool(getattr(p.lstat(),'st_file_attributes',0)&1024))
def version(path):
    if not path.is_file() or linked(path): return 'UNKNOWN'
    m=re.search(r'^PC_BUILD\s*=\s*[\"\']([^\"\']+)',path.read_text('utf-8-sig'),re.M)
    return m.group(1) if m else 'UNKNOWN'

def load():
    if sha(ORIGINAL.read_bytes())!=MAN['original_zip_sha256']: raise RuntimeError('Original ZIP checksum mismatch')
    with zipfile.ZipFile(ORIGINAL) as z: data={n:z.read(n) for n in MAN['files']}
    for n,b in data.items():
        if sha(b)!=MAN['files'][n]: raise RuntimeError('Original source mismatch: '+n)
        compile(b,n,'exec')
    return data

def collect(web,dl):
    pc=web/'pc'; out={pc/n for n in MAN['extra_pc']}
    out.update(web/n for n in CONFIG)
    out.add(pc/'__pycache__')
    for p in pc.iterdir():
        if p.suffix.lower()=='.pyc': out.add(p)
    for p in web.iterdir():
        name=p.name
        if (re.match(r'^backup_(?:truoc_)?r(?:22(?:[a-h])?|2[345])_',name,re.I)
            or re.match(r'^r22f_shadow_',name,re.I)
            or re.match(r'^floor_grid_backup_\d.*\.json$',name,re.I)
            or PKG.match(re.sub(r'\s*\(\d+\)$','',re.sub(r'\.zip$','',name,flags=re.I))) or TOOLS.match(name)):
            out.add(p)
    for p in dl.iterdir():
        name=re.sub(r'\s*\(\d+\)$','',re.sub(r'\.zip$','',p.name,flags=re.I))
        if PKG.match(name): out.add(p)
    return sorted((p for p in out if present(p)),key=str)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--web',type=Path,required=True);ap.add_argument('--downloads',type=Path,required=True);ap.add_argument('--archive-root',type=Path,required=True);ap.add_argument('--apply',action='store_true');a=ap.parse_args()
    web,dl,ar=[p.absolute() for p in (a.web,a.downloads,a.archive_root)];pc=web/'pc'
    for p in (web,dl,pc):
        if not p.is_dir() or linked(p): raise RuntimeError('Invalid directory: '+str(p))
    for p in (web/'01_MO_WEB_DIEU_KHIEN.cmd',web/'robot_geometry.json',pc/'velocity_geometry.py',pc/'velocity_stream.py'):
        if not p.is_file() or linked(p): raise RuntimeError('Missing/link required file: '+str(p))
    if ar==web or web in ar.parents or ar==dl or dl in ar.parents or (present(ar) and (not ar.is_dir() or linked(ar))): raise RuntimeError('Archive must be outside web and Downloads')
    data=load(); targets={web/n:b for n,b in data.items()}; removals=collect(web,dl)
    if any(linked(p) for p in [*targets,*removals]): raise RuntimeError('Link/junction found; inspect manually. No changes made.')
    if any(p.is_dir() for p in targets): raise RuntimeError('Unexpected directory in source targets')
    if any(p==HERE or p in HERE.parents for p in removals): raise RuntimeError('Extract package in its own VLA_R22_EXACT_ROLLBACK directory')
    print('CURRENT_BUILD',version(pc/'velocity_stream.py'))
    print('ORIGINAL_ZIP_SHA256',MAN['original_zip_sha256'])
    print('RESTORE',len(targets),'original modules')
    for p in removals: print('ARCHIVE',p)
    print('ARCHIVE_COUNT',len(removals))
    if not a.apply: print('PREVIEW_ONLY. Nothing changed.');return
    with socket.socket() as port:
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'): port.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        try: port.bind(('127.0.0.1',8877))
        except OSError as e: raise RuntimeError('Port 8877 busy: stop robot and close web first') from e
        ar.mkdir(parents=True,exist_ok=True)
        backup=ar/('before_R22_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));backup.mkdir()
        journal=[];installed=[]
        def save_journal(status):
            (backup/'transaction.json').write_text(json.dumps({'status':status,'moves':journal,'installed':installed},indent=2),'utf-8')
        def archive(p):
            relative=p.relative_to(web) if web in p.parents else p.relative_to(dl)
            dest=backup/('workspace' if web in p.parents else 'downloads')/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            entry={'source':str(p),'archive':str(dest),'moved':False}
            journal.append(entry);save_journal('IN_PROGRESS')
            shutil.move(str(p),str(dest));entry['moved']=True;save_journal('IN_PROGRESS')
        try:
            # Reference copies only: original R22 does not distribute these prerequisites.
            for p in (web/'robot_geometry.json',web/'floor_camera_r21.json',pc/'velocity_geometry.py'):
                if present(p):
                    if linked(p) or not p.is_file(): raise RuntimeError('Unsafe prerequisite '+str(p))
                    dest=backup/'preserved_reference'/p.relative_to(web);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            for p in [*removals,*targets]:
                if present(p): archive(p)
            for p,b in targets.items():
                installed.append(str(p));save_journal('IN_PROGRESS');p.write_bytes(b)
            if any(p.read_bytes()!=b for p,b in targets.items()): raise RuntimeError('Installed byte verification failed')
            # Exact original startup probe, no connection to hardware.
            with zipfile.ZipFile(ORIGINAL) as z:
                import ast
                tree=ast.parse(z.read('cai_r22.py'))
                probe=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROBE' for t in n.targets))
            subprocess.run([sys.executable,'-B','-X','utf8','-c',probe],cwd=web,check=True)
            if collect(web,dl): raise RuntimeError('Known later files remain')
            if any(p.read_bytes()!=b for p,b in targets.items()): raise RuntimeError('Final source verification failed')
            save_journal('COMMITTED')
        except BaseException:
            for s in reversed(installed): Path(s).unlink(missing_ok=True)
            for entry in reversed(journal):
                if entry['moved']: shutil.move(entry['archive'],entry['source'])
            save_journal('ROLLED_BACK'); print('ROLLBACK_OK',backup,flush=True);raise
    print('PC_BACKUP',backup)
    print('R22_EXACT_RESTORED')
    print('11/11 original PC modules verified; known later files archived, not deleted.')
    print('Preserved geometry, R21 calibration, LightNav model and Pi/Hub firmware; no motor started.')
    print('PENDING_REAL_ROBOT_TEST')
if __name__=='__main__':
    try: main()
    except Exception as exc: print('RESTORE_ERROR',exc,file=sys.stderr);sys.exit(1)
