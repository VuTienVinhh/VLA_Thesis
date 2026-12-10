"""Control page for supervised, bounded VLA runs with PC + LAN Phone voice input."""
import argparse
import datetime
import html
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from .voice_normalizer import normalize_voice_command
except ImportError:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from voice_normalizer import normalize_voice_command

ROOT = Path(__file__).resolve().parent
PY = Path.home() / 'Downloads/LightNav_Local_PC_v1/.ai_venv/Scripts/python.exe'
KEY = Path.home() / '.ssh/vla_robot_ed25519'
LOGS = ROOT / 'web_logs'
LOGS.mkdir(exist_ok=True)
CERTS_DIR = ROOT / '.certs'
HOST = '0.0.0.0'
PORT = 8877
MAX_ARCHIVE_FILE = 150 * 1024 * 1024
MAX_ARCHIVE_TOTAL = 250 * 1024 * 1024
MAX_AUDIO_UPLOAD = 10 * 1024 * 1024

WHEEL_NAMES = {'FL': 'trước trái', 'FR': 'trước phải',
               'RL': 'sau trái', 'RR': 'sau phải'}


def _detect_lan_ip() -> str:
    """Return this PC's active LAN IPv4 address, or '127.0.0.1' if offline."""
    for target in (('8.8.8.8', 80), ('192.168.1.1', 80), ('10.255.255.255', 1)):
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            sock.connect(target)
            ip = sock.getsockname()[0]
            if ip and not ip.startswith('127.') and not ip.startswith('0.'):
                return ip
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith('127.') and not ip.startswith('0.'):
            return ip
    except OSError:
        pass
    return '127.0.0.1'


def _find_openssl_cli() -> str | None:
    found = shutil.which('openssl')
    if found:
        return found
    for candidate in (
        Path(r'C:\Program Files\Git\usr\bin\openssl.exe'),
        Path(r'C:\Program Files\Git\mingw64\bin\openssl.exe'),
        Path(r'C:\Program Files (x86)\Git\usr\bin\openssl.exe'),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _ensure_self_signed_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path] | None:
    """Ensure a self-signed TLS cert/key covering localhost, 127.0.0.1, and lan_ip.

    Uses Python `cryptography` if available, else falls back to `openssl` CLI.
    Returns `(cert_path, key_path)` or `None` if neither tool is available.
    """
    cert_dir = Path(cert_dir)
    cert_path = cert_dir / 'server.crt'
    key_path = cert_dir / 'server.key'
    meta_path = cert_dir / 'cert_meta.json'

    try:
        cert_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    if cert_path.is_file() and key_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if meta.get('lan_ip') == lan_ip:
                return cert_path, key_path
        except (ValueError, OSError):
            pass

    # Method 1: Python `cryptography` (optional)
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'LightNav Local Web')])
        san_entries: list[x509.GeneralName] = [
            x509.DNSName('localhost'),
            x509.IPAddress(ipaddress.ip_address('127.0.0.1')),
        ]
        try:
            parsed_ip = ipaddress.ip_address(lan_ip)
            if str(parsed_ip) != '127.0.0.1':
                san_entries.append(x509.IPAddress(parsed_ip))
        except ValueError:
            pass

        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(private_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .sign(private_key, hashes.SHA256())
        )
        key_path.write_bytes(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        meta_path.write_text(json.dumps({'lan_ip': lan_ip, 'method': 'cryptography'}), encoding='utf-8')
        return cert_path, key_path
    except Exception:
        pass

    # Method 2: `openssl` CLI (optional, e.g. Git for Windows)
    openssl_bin = _find_openssl_cli()
    if openssl_bin:
        san_parts = ['DNS:localhost', 'IP:127.0.0.1']
        try:
            parsed_ip = ipaddress.ip_address(lan_ip)
            if str(parsed_ip) != '127.0.0.1':
                san_parts.append(f'IP:{parsed_ip}')
        except ValueError:
            pass
        san_value = ','.join(san_parts)
        cmd = [
            openssl_bin, 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
            '-keyout', str(key_path), '-out', str(cert_path),
            '-days', '365', '-subj', '/CN=LightNav Local Web',
            '-addext', f'subjectAltName={san_value}',
        ]
        try:
            creation = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            cp = subprocess.run(
                cmd, capture_output=True, text=True, timeout=20, creationflags=creation
            )
            if cp.returncode == 0 and cert_path.is_file() and key_path.is_file():
                meta_path.write_text(json.dumps({'lan_ip': lan_ip, 'method': 'openssl'}), encoding='utf-8')
                return cert_path, key_path
        except Exception:
            pass

    return None


# --- Minimal ISO/IEC 18004 QR Code (Byte mode, EC Level L, Versions 1..6) ---
_QR_SPECS = (
    # (version, size, total_data_cw, ec_per_block, num_blocks, align_coords)
    (1, 21, 19, 7, 1, ()),
    (2, 25, 34, 10, 1, (6, 18)),
    (3, 29, 55, 15, 1, (6, 22)),
    (4, 33, 80, 20, 1, (6, 26)),
    (5, 37, 108, 26, 1, (6, 30)),
    (6, 41, 136, 18, 2, (6, 34)),
)


def _gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11D
        b >>= 1
    return res


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = [1]
    root = 1
    for _ in range(ec_len):
        nxt = [0] * (len(gen) + 1)
        for i, c in enumerate(gen):
            nxt[i] ^= c
            nxt[i + 1] ^= _gf_mul(c, root)
        gen = nxt
        root = _gf_mul(root, 2)
    rem = [0] * ec_len
    for byte in data:
        factor = byte ^ rem[0]
        rem = rem[1:] + [0]
        if factor:
            for i in range(ec_len):
                rem[i] ^= _gf_mul(gen[i + 1], factor)
    return rem


def _qr_encode_matrix(text: str) -> list[list[bool]]:
    payload = text.encode('utf-8')
    chosen = None
    for spec in _QR_SPECS:
        if len(payload) + 2 <= spec[2]:
            chosen = spec
            break
    if chosen is None:
        chosen = _QR_SPECS[-1]
        payload = payload[: chosen[2] - 2]

    version, size, total_data_cw, ec_len, num_blocks, align_coords = chosen

    # Build bit stream (Byte mode 0100, 8-bit length for v1..v6)
    bits: list[int] = [0, 1, 0, 0]
    for shift in range(7, -1, -1):
        bits.append((len(payload) >> shift) & 1)
    for b in payload:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)
    cap_bits = total_data_cw * 8
    for _ in range(min(4, cap_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)
    data_cw: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        data_cw.append(val)
    pad_toggle = 0
    while len(data_cw) < total_data_cw:
        data_cw.append(0xEC if pad_toggle == 0 else 0x11)
        pad_toggle ^= 1

    # RS blocks and interleaving
    block_size = total_data_cw // num_blocks
    data_blocks = [data_cw[i * block_size:(i + 1) * block_size] for i in range(num_blocks)]
    ec_blocks = [_rs_remainder(blk, ec_len) for blk in data_blocks]
    codewords: list[int] = []
    for i in range(block_size):
        for blk in data_blocks:
            codewords.append(blk[i])
    for i in range(ec_len):
        for blk in ec_blocks:
            codewords.append(blk[i])

    # Place function patterns
    grid: list[list[bool]] = [[False] * size for _ in range(size)]
    reserved: list[list[bool]] = [[False] * size for _ in range(size)]

    def set_fn(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val
            reserved[r][c] = True

    # Finder patterns + separators
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_center = 2 <= dr <= 4 and 2 <= dc <= 4
                    set_fn(r, c, in_outer and (on_border or in_center))

    # Timing patterns
    for i in range(8, size - 8):
        set_fn(6, i, i % 2 == 0)
        set_fn(i, 6, i % 2 == 0)

    # Alignment patterns
    for ar in align_coords:
        for ac in align_coords:
            if reserved[ar][ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = max(abs(dr), abs(dc)) != 1
                    set_fn(ar + dr, ac + dc, val)

    # Dark module & format info reservation
    set_fn(4 * version + 9, 8, True)
    for i in range(9):
        reserved[8][i] = True
        reserved[i][8] = True
    for i in range(size - 8, size):
        reserved[8][i] = True
        reserved[i][8] = True

    # Place data bits
    all_bits = [(cw >> shift) & 1 for cw in codewords for shift in range(7, -1, -1)]
    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    grid[r][c] = bool(all_bits[bit_idx]) if bit_idx < len(all_bits) else False
                    bit_idx += 1
        upward = not upward
        col -= 2

    # Apply mask 0 ((r + c) % 2 == 0) and write BCH(15,5) format bits for EC=L (01), mask=0
    mask = 0
    for r in range(size):
        for c in range(size):
            if not reserved[r][c] and (r + c) % 2 == 0:
                grid[r][c] = not grid[r][c]

    d = (0b01 << 3) | mask
    rem = d << 10
    for i in range(4, -1, -1):
        if rem & (1 << (i + 10)):
            rem ^= 0x537 << i
    fmt = ((d << 10) | rem) ^ 0x5412

    fmt_coords_1 = (
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    )
    fmt_coords_2 = (
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    )
    for idx in range(15):
        bit = bool((fmt >> (14 - idx)) & 1)
        r1, c1 = fmt_coords_1[idx]
        r2, c2 = fmt_coords_2[idx]
        grid[r1][c1] = bit
        grid[r2][c2] = bit

    return grid


def _generate_qr_svg(data: str, box_size: int = 160) -> str:
    """Generate a self-contained inline SVG QR code without external dependencies."""
    matrix = _qr_encode_matrix(data or 'https://127.0.0.1:8877')
    n = len(matrix)
    quiet = 4
    total = n + quiet * 2
    path_parts: list[str] = []
    for r, row in enumerate(matrix):
        for c, dark in enumerate(row):
            if dark:
                path_parts.append(f'M{c + quiet},{r + quiet}h1v1h-1z')
    path_d = ''.join(path_parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'width="{box_size}" height="{box_size}" role="img" aria-label="QR kết nối điện thoại">'
        f'<rect width="{total}" height="{total}" fill="#ffffff"/>'
        f'<path d="{path_d}" fill="#000000"/>'
        f'</svg>'
    )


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
        self.voice_seq = 0
        self.voice_state = {
            'voice_seq': 0,
            'raw_transcript': '',
            'normalized_prompt': '',
            'action': 'empty',
            'source': '',
            'lang': 'vi-VN',
            'timestamp': 0.0,
        }

    def get_voice_state(self):
        with self.lock:
            return dict(self.voice_state)

    def handle_voice_command(self, transcript, lang='vi-VN', auto_start=False, source='pc', history=8):
        if not isinstance(transcript, str):
            raise ValueError('Thiếu nội dung giọng nói (transcript).')
        lang_clean = lang if isinstance(lang, str) and lang.strip() else 'vi-VN'
        source_clean = source if source in ('pc', 'phone') else 'pc'
        auto_flag = bool(auto_start)
        norm = normalize_voice_command(transcript, lang=lang_clean)
        action = norm['action']
        normalized = norm['normalized']
        raw = norm['raw']

        with self.lock:
            self.voice_seq += 1
            seq = self.voice_seq
            self.voice_state = {
                'voice_seq': seq,
                'raw_transcript': raw,
                'normalized_prompt': normalized,
                'action': action,
                'source': source_clean,
                'lang': norm['lang'],
                'timestamp': time.time(),
            }

        started = False
        stopped = False
        message = ''

        if action == 'stop':
            res = self.stop()
            stopped = bool(res.get('requested'))
            message = res.get('message') or 'Đã nhận lệnh dừng khẩn cấp.'
        elif action == 'navigate':
            if auto_flag:
                try:
                    start_res = self.start(normalized, history=history)
                    started = bool(start_res.get('started'))
                    message = 'Đã nhận lệnh giọng nói và tự động bắt đầu xe.'
                except ValueError as err:
                    message = f'Đã điền prompt nhưng chưa chạy được: {err}'
            else:
                message = 'Đã chuẩn hóa và điền prompt.'
        else:
            message = 'Không nghe rõ câu lệnh.'

        return {
            'ok': True,
            'voice_seq': seq,
            'raw': raw,
            'normalized': normalized,
            'action': action,
            'source': source_clean,
            'started': started,
            'stopped': stopped,
            'message': message,
        }

    def status(self):
        with self.lock:
            proc = self.proc
            out = {'phase': self.phase, 'active': proc is not None and proc.poll() is None,
                   'last': self.last[-75:], 'error': self.error, 'finished': self.finished,
                   'stream_plan': self.stream_plan, 'export_state': self.export_state,
                   'export_ready': self.export is not None and self.export.exists(),
                   'ssh_ready': KEY.exists(), 'python_ready': PY.exists(),
                   'voice': dict(self.voice_state)}
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open('http://127.0.0.1:8785/api/state', timeout=.6) as f:
                s = json.load(f)
            r = s.get('result') or {}
            out['ai'] = {'running': s.get('running'), 'camera_age_s': s.get('camera_age_s'),
                         'predict_ms': r.get('predict_ms'), 'result_age_s': r.get('age_s'),
                         'visible': (r.get('signals') or {}).get('visible'),
                         'instruction': s.get('instruction'), 'error': s.get('camera_error') or s.get('last_result_error')}
        except Exception:
            out['ai'] = None
        return out

    def start(self, instruction, history=8, *, observe_only=False):
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 240:
            raise ValueError('Cần nhập câu lệnh dài 1–240 ký tự.')
        if type(history) is not int or history not in (4, 8):
            raise ValueError('Chọn 4 hoặc 8 ảnh.')
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise ValueError('Một lượt đang chạy. Bấm Dừng trước khi bắt đầu lượt khác.')
            if not PY.exists():
                raise ValueError('Chưa có LightNav .ai_venv trong Downloads.')
            if not KEY.exists():
                raise ValueError('Chưa thiết lập SSH một lần. Xem HUONG_DAN_VI.md.')
            prefix = 'services_' if observe_only else 'run_'
            run = LOGS / (time.strftime(prefix + '%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3))
            run.mkdir()
            stop_file = run / 'STOP_REQUESTED'
            log = run / 'console.txt'
            command = [str(PY), '-u', str(ROOT / 'start.py'), '--instruction', instruction.strip(),
                       '--stop-file', str(stop_file), '--history', str(history)]
            if observe_only:
                command.append('--observe-only')
            creation = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            # Keep the log handle open in the reader thread until the child exits.
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                    bufsize=1, creationflags=creation)
            self.proc, self.run = proc, run
            if not observe_only:
                self.motion_run = run
            self.phase = 'STARTING_CAMERA_AI' if observe_only else 'STARTING'
            self.error = self.finished = None
            self.last = []
            self.stream_plan = None
            self.reader = threading.Thread(target=self._read, args=(proc, log), daemon=True)
            self.reader.start()
            return {'started': True, 'message': 'Đang bật camera và AI để quan sát.' if observe_only else ''}

    def _read(self, proc, log):
        with log.open('w', encoding='utf-8', buffering=1) as f:
            for raw in proc.stdout:
                line = raw.rstrip('\r\n')
                if line.startswith('TOKEN,') or 'Authorization: Bearer' in line:
                    line = '[secret redacted]'
                f.write(line + '\n')
                with self.lock:
                    self.last.append(line)
                    self.last = self.last[-150:]
                    if line.startswith('PHASE,'):
                        self.phase = line.partition(',')[2]
                    if line.startswith('FINISHED,'):
                        self.finished = line
                    self.error = run_error(line, self.error)
                    if line.startswith('STREAM_PLAN,'):
                        self.stream_plan = line.partition(',')[2]
            proc.wait()
            with self.lock:
                if self.proc is proc:
                    self.phase = 'STOPPED' if (self.run / 'STOP_REQUESTED').exists() else ('DONE' if proc.returncode == 0 else 'ERROR')
                    if proc.returncode and not self.error:
                        self.error = 'Chương trình kết thúc với mã ' + str(proc.returncode)

    def stop(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {'requested': False}
            (self.run / 'STOP_REQUESTED').touch()
            self.phase = 'STOPPING'
            return {'requested': True, 'message': 'Đã yêu cầu STOP. Nếu xe chưa dừng, ngắt nguồn động cơ.'}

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
            if self.export_state == 'WORKING':
                return {'started': False}
            self.export_state = 'WORKING'
            self.export = None
        threading.Thread(target=self._export, daemon=True).start()
        return {'started': True}

    def _export(self):
        try:
            out = LOGS / ('VLA_DEBUG_' + time.strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(3) + '.zip')
            with self.lock:
                run = self.run
            temp = LOGS / ('pi_collection_' + str(int(time.time() * 1000)))
            temp.mkdir()
            try:
                if KEY.exists():
                    # BatchMode makes export noninteractive. Failure is recorded in the archive.
                    cp = subprocess.run(['scp', '-B', '-i', str(KEY), '-o', 'BatchMode=yes',
                        '-o', 'ConnectTimeout=5', '-r', 'admin123@192.168.1.45:/home/admin123/mecanum_robot/tests/logs_long_pilot', str(temp)],
                        capture_output=True, text=True, timeout=25)
                    if cp.returncode:
                        (temp / 'PI_COLLECTION_ERROR.txt').write_text(cp.stderr[-2000:], encoding='utf-8')
                else:
                    (temp / 'PI_COLLECTION_ERROR.txt').write_text('SSH key missing', encoding='utf-8')
            except Exception as e:
                (temp / 'PI_COLLECTION_ERROR.txt').write_text(repr(e), encoding='utf-8')
            candidates = []
            session_folder = None
            if run:
                candidates.append((run, 'web_run'))
            candidates.append((ROOT / 'pc/logs', 'pc_logs'))
            candidates.append((temp, 'pi_logs'))
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open('http://127.0.0.1:8785/api/state', timeout=2) as f:
                    s = json.load(f)
                folder = Path(s['run_folder'])
                if folder.is_dir() and folder.name.startswith('session_'):
                    session_folder = folder
            except Exception:
                pass
            with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                archive.writestr('README.txt', 'Contains current PC, Pi, web and selected LightNav jobs/images. Each file limited to 150 MiB; total input limited to 250 MiB. Review images before sharing.\n')
                used = 0
                skipped = 0
                added = set()

                def add(path, label, base):
                    nonlocal used, skipped
                    arc = label + '/' + path.relative_to(base).as_posix()
                    if arc in added:
                        return
                    if path.is_symlink() or not path.is_file():
                        return
                    size = path.stat().st_size
                    if size > MAX_ARCHIVE_FILE or used + size > MAX_ARCHIVE_TOTAL:
                        skipped += 1
                        return
                    archive.write(path, arcname=arc)
                    added.add(arc)
                    used += size

                for folder, label in candidates:
                    if not folder.exists():
                        continue
                    for path in folder.rglob('*'):
                        add(path, label, folder)
                if session_folder:
                    for name in ('session.json', 'events.jsonl', 'frames.jsonl'):
                        add(session_folder / name, 'lightnav_session', session_folder)
                    recent = [p for p in (session_folder / 'jobs').glob('*.json') if not run or p.stat().st_mtime >= run.stat().st_mtime - 5]
                    if not recent:
                        recent = sorted((session_folder / 'jobs').glob('*.json'), key=lambda p: p.stat().st_mtime)[-100:]
                    for job in sorted(recent, key=lambda p: p.stat().st_mtime)[-250:]:
                        add(job, 'lightnav_session', session_folder)
                        result = session_folder / 'results' / job.name
                        add(result, 'lightnav_session', session_folder)
                        try:
                            for frame in json.loads(job.read_text(encoding='utf-8')).get('frames', []):
                                rel = frame.get('path', '')
                                if isinstance(rel, str) and rel.startswith('frames/') and '/' not in rel[7:]:
                                    add(session_folder / rel, 'lightnav_session', session_folder)
                        except (ValueError, OSError, TypeError):
                            pass
                archive.writestr('EXPORT_NOTE.txt', f'Selected {used} uncompressed bytes; {skipped} files skipped by size limit. LightNav images are limited to input frames referenced by recent inference jobs.\n')
            shutil.rmtree(temp, ignore_errors=True)
            with self.lock:
                self.export, self.export_state = out, 'READY'
        except Exception as e:
            with self.lock:
                self.export_state = 'ERROR: ' + repr(e)


CONTROL = Controller()
CSRF = secrets.token_urlsafe(32)
SERVER_INFO = {
    'https_enabled': False,
    'lan_ip': '127.0.0.1',
    'port': PORT,
    'local_url': f'http://127.0.0.1:{PORT}',
    'phone_url': f'http://127.0.0.1:{PORT}',
    'qr_svg': _generate_qr_svg(f'http://127.0.0.1:{PORT}'),
}

PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LightNav · Điều khiển</title>
<style>
*{box-sizing:border-box}
body{font:14px system-ui;background:#071b29;color:#e8f3ff;margin:0}
header{position:sticky;top:0;z-index:2;background:#102c3e;border-bottom:1px solid #345469;padding:8px 14px}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:6px}
button{background:#61b7ef;color:#041522;border:0;border-radius:6px;padding:8px 12px;font-weight:bold;cursor:pointer}
button.stop{background:#ff766f;color:#1b0606}
button.mic{background:#34d399;color:#042016}
button.mic.listening{background:#f59e0b;color:#1c1102;animation:pulse 1.1s infinite}
button.secondary{background:#234963;color:#e8f3ff}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.65}}
input[type="text"],#task{flex:1 1 260px;min-width:180px;max-width:520px;padding:8px;border-radius:5px;background:#061722;color:white;border:1px solid #557}
select{padding:7px 8px;border-radius:5px;background:#061722;color:#e8f3ff;border:1px solid #557}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;background:#1a3d54;color:#bce4ff}
.badge.ok{background:#124a38;color:#9ef2cf}
.badge.warn{background:#5a3b0c;color:#fde68a}
.badge.err{background:#5c1d1d;color:#fecaca}
.voice-preview{font-size:12.5px;color:#b8d7eb;background:#0a2232;border:1px solid #26485e;border-radius:6px;padding:6px 10px;margin:4px 0}
.voice-preview div{margin:2px 0;word-break:break-word}
.voice-preview b{color:#e8f3ff}
.phone-box{display:none;align-items:center;gap:12px;flex-wrap:wrap;background:#0a2232;border:1px solid #2d5873;border-radius:8px;padding:10px;margin:6px 0}
.phone-box.show{display:flex}
.phone-qr{background:#fff;padding:4px;border-radius:6px;line-height:0}
.phone-meta{flex:1 1 240px;font-size:12.5px;line-height:1.45}
.phone-url{font-family:ui-monospace,Consolas,monospace;color:#8dd4ff;font-size:13px;word-break:break-all}
.https-warn{color:#fde68a;font-weight:600;margin-top:4px}
iframe{width:100%;height:calc(100vh - 175px);border:0;display:block}
#events{display:none;max-height:120px;overflow:auto}
#events.show{display:block}
.danger{color:#ffc4ac}
a{color:#8dd4ff}
@media (max-width:720px){
  header{padding:8px 10px}
  button{padding:9px 11px;font-size:13.5px}
  #task{flex:1 1 100%;max-width:none}
  iframe{height:48vh}
}
</style>
<header>
  <div class="row">
    <strong>LightNav Velocity</strong>
    <button id="services">Bật Camera/AI (quan sát)</button>
    <input id="task" placeholder="Nhập câu lệnh cho LightNav hoặc bấm Mic" aria-label="Câu lệnh AI" maxlength="240">
    <button id="micBtn" class="mic" type="button">🎙️ Mic</button>
    <span id="micStatus" class="badge">Sẵn sàng</span>
    <select id="voiceLang" aria-label="Ngôn ngữ giọng nói">
      <option value="vi-VN" selected>Tiếng Việt (vi-VN)</option>
      <option value="en-US">English (en-US)</option>
    </select>
    <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer">
      <input id="voiceAutoStart" type="checkbox"> Nói xong tự chạy
    </label>
  </div>
  <div class="row">
    <label>Ảnh cho AI <select id="driveHistory"><option value="8">8 ảnh</option><option value="4">4 ảnh (nhanh)</option></select></label>
    <button id="start">Bắt đầu xe</button>
    <button id="stop" class="stop">Dừng xe</button>
    <button id="pauseAI" disabled>Tạm dừng AI</button>
    <button id="resetRun" disabled>Reset lượt</button>
    <button id="export">Xuất log</button>
    <span id="exportStatus" role="status"></span>
    <a id="download" href="/api/download" hidden>Tải ZIP</a>
    <button id="phoneToggle" class="secondary" type="button">📱 Mic Điện Thoại (LAN)</button>
    <button id="toggle" class="secondary">Chi tiết</button>
    <span id="phase"></span>
    <span class="danger" id="msg"></span>
  </div>
  <div class="voice-preview">
    <div><b>Nghe được (Raw):</b> <span id="voiceRaw">—</span> <span id="voiceSource" class="badge" hidden></span></div>
    <div><b>Prompt LightNav-0 (Normalized):</b> <span id="voiceNorm">—</span></div>
  </div>
  <div id="phoneBox" class="phone-box">
    <div class="phone-qr">__QR_SVG__</div>
    <div class="phone-meta">
      <div><strong>Mic Điện Thoại (LAN)</strong> — Quét QR hoặc mở URL cùng mạng Wi-Fi:</div>
      <div class="phone-url">__PHONE_URL__</div>
      <div>Lần đầu mở trên điện thoại: Chrome bấm <b>Nâng cao → Tiếp tục</b>; Safari bấm <b>Hiển thị chi tiết → Truy cập trang web này</b>.</div>
      __HTTPS_WARN__
    </div>
  </div>
  <div id="ai"></div>
  <pre id="events"></pre>
</header>
<iframe id="lightnav" title="Giao diện LightNav cũ: camera và bản đồ điều hướng" src="about:blank"></iframe>
<script>
const csrf='__CSRF__';
const VOICE_SOURCE=(location.hostname==='127.0.0.1'||location.hostname==='localhost')?'pc':'phone';
let loaded=false;
let lastVoiceSeq=0;
function taskSettings(){
  return {instruction:document.querySelector('#task').value,
          history:Number(document.querySelector('#driveHistory').value)};
}
async function post(path,data={}){
  let r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-VLA-CSRF':csrf},body:JSON.stringify(data)});
  let x=await r.json();
  if(!r.ok)throw Error(x.error||r.status);
  return x;
}
function message(x){document.querySelector('#msg').textContent=x}
function setMicStatus(text,cls){
  const el=document.querySelector('#micStatus');
  el.textContent=text;
  el.className='badge'+(cls?' '+cls:'');
}
function applyVoiceState(vs){
  if(!vs||!vs.voice_seq||vs.voice_seq<=lastVoiceSeq)return;
  lastVoiceSeq=vs.voice_seq;
  document.querySelector('#voiceRaw').textContent=vs.raw_transcript||'—';
  document.querySelector('#voiceNorm').textContent=vs.normalized_prompt||(vs.action==='stop'?'[DỪNG KHẨN CẤP]':'—');
  const srcEl=document.querySelector('#voiceSource');
  if(vs.source){
    srcEl.hidden=false;
    srcEl.textContent=vs.source==='phone'?'Từ Điện thoại':'Từ PC';
    srcEl.className='badge '+(vs.source==='phone'?'ok':'');
  }
  if(vs.action==='navigate'&&vs.normalized_prompt){
    document.querySelector('#task').value=vs.normalized_prompt;
  }
}

document.querySelector('#services').onclick=async()=>{try{message((await post('/api/services',taskSettings())).message)}catch(e){message(e.message)}};
document.querySelector('#start').onclick=async()=>{try{message('');await post('/api/start',taskSettings())}catch(e){message(e.message)}};
document.querySelector('#stop').onclick=async()=>{try{message((await post('/api/stop')).message||'Không có lượt đang chạy')}catch(e){message(e.message)}};
document.querySelector('#export').onclick=async()=>{try{await post('/api/export')}catch(e){message(e.message)}};
document.querySelector('#toggle').onclick=()=>document.querySelector('#events').classList.toggle('show');
document.querySelector('#phoneToggle').onclick=()=>document.querySelector('#phoneBox').classList.toggle('show');
document.querySelector('#pauseAI').onclick=async()=>{try{message((await post('/api/pause-ai')).message)}catch(e){message(e.message)}};
if(VOICE_SOURCE==='pc'){document.querySelector('#phoneBox').classList.add('show');}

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

// Voice recognition (Web Speech API primary + MediaRecorder fallback)
const SpeechRec=window.SpeechRecognition||window.webkitSpeechRecognition;
let recognition=null;
let listening=false;
let mediaRecorder=null;
let audioChunks=[];

async function sendTranscript(transcript){
  try{
    const res=await post('/api/voice_command',{
      transcript,
      lang:document.querySelector('#voiceLang').value,
      auto_start:document.querySelector('#voiceAutoStart').checked,
      source:VOICE_SOURCE,
      history:Number(document.querySelector('#driveHistory').value)
    });
    applyVoiceState({
      voice_seq:res.voice_seq,
      raw_transcript:res.raw,
      normalized_prompt:res.normalized,
      action:res.action,
      source:res.source
    });
    setMicStatus('Đã nhận lệnh','ok');
    message(res.message||'');
  }catch(e){
    setMicStatus('Lỗi','err');
    message(e.message);
  }
}

async function toggleFallbackRecorder(){
  const btn=document.querySelector('#micBtn');
  if(mediaRecorder&&mediaRecorder.state==='recording'){
    mediaRecorder.stop();
    btn.classList.remove('listening');
    setMicStatus('Đang gửi…','warn');
    return;
  }
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    setMicStatus('Lỗi','err');
    message('Trình duyệt không hỗ trợ Mic hoặc cần mở qua HTTPS.');
    return;
  }
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    audioChunks=[];
    mediaRecorder=new MediaRecorder(stream);
    mediaRecorder.ondataavailable=(ev)=>{if(ev.data&&ev.data.size>0)audioChunks.push(ev.data)};
    mediaRecorder.onstop=async()=>{
      stream.getTracks().forEach(t=>t.stop());
      const blob=new Blob(audioChunks,{type:mediaRecorder.mimeType||'audio/webm'});
      try{
        const r=await fetch('/api/voice_audio',{
          method:'POST',
          headers:{'Content-Type':blob.type||'application/octet-stream','X-VLA-CSRF':csrf},
          body:blob
        });
        const x=await r.json();
        if(x.ok&&x.raw){
          applyVoiceState({voice_seq:x.voice_seq,raw_transcript:x.raw,normalized_prompt:x.normalized,action:x.action,source:VOICE_SOURCE});
          setMicStatus('Đã nhận lệnh','ok');
          message(x.message||'');
        }else{
          setMicStatus('Lỗi','err');
          message(x.error||'Trình duyệt không hỗ trợ Web Speech API.');
        }
      }catch(err){
        setMicStatus('Lỗi','err');
        message(err.message);
      }
    };
    mediaRecorder.start();
    btn.classList.add('listening');
    setMicStatus('Đang nghe...','warn');
    message('Đang ghi âm (nhấn Mic lần nữa để dừng)...');
  }catch(e){
    setMicStatus('Lỗi','err');
    message('Không truy cập được Mic: '+e.message);
  }
}

document.querySelector('#micBtn').onclick=()=>{
  const btn=document.querySelector('#micBtn');
  if(!SpeechRec){
    toggleFallbackRecorder();
    return;
  }
  if(listening&&recognition){
    recognition.stop();
    return;
  }
  recognition=new SpeechRec();
  recognition.lang=document.querySelector('#voiceLang').value;
  recognition.interimResults=false;
  recognition.maxAlternatives=1;
  recognition.onstart=()=>{
    listening=true;
    btn.classList.add('listening');
    setMicStatus('Đang nghe...','warn');
    message('');
  };
  recognition.onresult=(ev)=>{
    const transcript=(ev.results&&ev.results[0]&&ev.results[0][0])?ev.results[0][0].transcript:'';
    if(transcript)sendTranscript(transcript);
    else setMicStatus('Sẵn sàng','');
  };
  recognition.onerror=(ev)=>{
    setMicStatus('Lỗi','err');
    message('Lỗi Mic ('+ev.error+'): kiểm tra quyền micro hoặc HTTPS.');
  };
  recognition.onend=()=>{
    listening=false;
    btn.classList.remove('listening');
  };
  try{
    recognition.start();
  }catch(e){
    setMicStatus('Lỗi','err');
    message(e.message);
  }
};

async function poll(){
  try{
    let [r,vr]=await Promise.all([
      fetch('/api/status',{cache:'no-store'}),
      fetch('/api/voice_state',{cache:'no-store'})
    ]);
    let s=await r.json();
    let vs=await vr.json();
    applyVoiceState(vs);
    document.querySelector('#pauseAI').disabled=resetting||!s.ai||!s.ai.running;
    document.querySelector('#resetRun').disabled=resetting||!s.ai||s.active||s.export_state==='WORKING';
    document.querySelector('#phase').textContent=' · '+s.phase+(s.finished?' · '+s.finished:'');
    document.querySelector('#events').textContent=s.last.join(String.fromCharCode(10));
    document.querySelector('#ai').textContent=s.ai?(s.ai.running?'':'AI tạm dừng · ')+'Camera '+Number(s.ai.camera_age_s||0).toFixed(2)+' s · AI '+Math.round(s.ai.predict_ms||0)+' ms'+(s.stream_plan?' · '+s.stream_plan:'')+(s.ai.error?' · Lỗi: '+s.ai.error:''):'Camera/LightNav chưa bật. Bấm Bật Camera/AI để xem dự đoán.';
    document.querySelector('#download').hidden=!s.export_ready;
    document.querySelector('#export').disabled=s.export_state==='WORKING';
    document.querySelector('#exportStatus').textContent=s.export_state==='WORKING'?' Đang gom log… ':s.export_state==='READY'?' Đã gom log xong. ':s.export_state.startsWith('ERROR')?' Xuất log lỗi. ':'';
    if(s.ai&&!loaded&&VOICE_SOURCE==='pc'){document.querySelector('#lightnav').src='http://127.0.0.1:8785/?view=embedded';loaded=true}
    if(!s.ai&&loaded){document.querySelector('#lightnav').src='about:blank';loaded=false}
    if(s.export_state.startsWith('ERROR'))message(s.export_state);
    if(s.error)message(s.error);
  }catch(e){message(e.message)}
}
setInterval(poll,600);poll();
</script></html>'''


def _is_allowed_origin(origin: str | None, host_header: str | None) -> bool:
    if origin is None:
        return True
    port = SERVER_INFO.get('port', PORT)
    lan_ip = SERVER_INFO.get('lan_ip', '127.0.0.1')
    allowed_hosts = {f'127.0.0.1:{port}', f'localhost:{port}', f'{lan_ip}:{port}'}
    if host_header:
        allowed_hosts.add(host_header)
    for host in allowed_hosts:
        if origin in (f'http://{host}', f'https://{host}'):
            return True
    return False


def _render_page() -> bytes:
    https_warn = (
        ''
        if SERVER_INFO.get('https_enabled')
        else '<div class="https-warn">⚠️ Đang chạy HTTP (không có cryptography/openssl). Chrome/Safari điện thoại có thể chặn Mic qua LAN; trên PC localhost vẫn dùng Mic bình thường.</div>'
    )
    rendered = (
        PAGE
        .replace('__CSRF__', CSRF)
        .replace('__QR_SVG__', SERVER_INFO.get('qr_svg', ''))
        .replace('__PHONE_URL__', html.escape(SERVER_INFO.get('phone_url', '')))
        .replace('__HTTPS_WARN__', https_warn)
    )
    return rendered.encode('utf-8')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/':
            data = _render_page()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == '/api/status':
            self.send(200, CONTROL.status())
        elif self.path == '/api/voice_state':
            self.send(200, CONTROL.get_voice_state())
        elif self.path == '/api/download':
            with CONTROL.lock:
                path = CONTROL.export
            if path is None or not path.exists():
                return self.send(404, {'error': 'Chưa có ZIP'})
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Disposition', 'attachment; filename="' + path.name + '"')
            self.send_header('Content-Length', str(path.stat().st_size))
            self.end_headers()
            with path.open('rb') as f:
                shutil.copyfileobj(f, self.wfile)
        else:
            self.send(404, {'error': 'Not found'})

    def do_POST(self):
        if self.headers.get('X-VLA-CSRF') != CSRF or not _is_allowed_origin(
            self.headers.get('Origin'), self.headers.get('Host')
        ):
            return self.send(403, {'error': 'Invalid control request'})

        if self.path == '/api/voice_audio':
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_AUDIO_UPLOAD:
                    raise ValueError('Kích thước âm thanh không hợp lệ.')
                _ = self.rfile.read(size)
                return self.send(200, {
                    'ok': False,
                    'supported': False,
                    'error': 'Máy chưa cài bộ STT offline. Hãy mở trang bằng Chrome/Edge (PC) hoặc Chrome/Safari trên điện thoại qua HTTPS để nhận diện giọng nói trực tiếp.',
                })
            except (ValueError, TypeError) as e:
                return self.send(409, {'error': str(e)})

        try:
            size = int(self.headers.get('Content-Length', '0'))
            max_json = 8192 if self.path == '/api/voice_command' else 1024
            if not 0 < size < max_json:
                raise ValueError('Invalid request size')
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError('Invalid JSON')
            if self.path == '/api/start':
                result = CONTROL.start(body.get('instruction'), body.get('history', 8))
            elif self.path == '/api/services':
                result = CONTROL.start(body.get('instruction'), body.get('history', 8), observe_only=True)
            elif self.path == '/api/stop':
                result = CONTROL.stop()
            elif self.path == '/api/pause-ai':
                result = CONTROL.pause_ai()
            elif self.path == '/api/reset-run':
                result = CONTROL.reset_run()
            elif self.path == '/api/export':
                result = CONTROL.export_logs()
            elif self.path == '/api/voice_command':
                result = CONTROL.handle_voice_command(
                    transcript=body.get('transcript', ''),
                    lang=body.get('lang', 'vi-VN'),
                    auto_start=body.get('auto_start', False),
                    source=body.get('source', 'pc'),
                    history=body.get('history', 8),
                )
            else:
                return self.send(404, {'error': 'Not found'})
            self.send(200, result)
        except (ValueError, TypeError) as e:
            self.send(409, {'error': str(e)})


def main(argv=None):
    parser = argparse.ArgumentParser(description='LightNav local/LAN control web server')
    parser.add_argument('--no-https', action='store_true', help='Disable local self-signed HTTPS')
    parser.add_argument('--port', type=int, default=PORT, help='TCP port to bind')
    args, _ = parser.parse_known_args(argv)

    port = args.port
    lan_ip = _detect_lan_ip()
    no_https = args.no_https or os.environ.get('VLA_NO_HTTPS', '').strip() in ('1', 'true', 'yes')

    https_enabled = False
    cert_pair = None
    if not no_https:
        cert_pair = _ensure_self_signed_cert(CERTS_DIR, lan_ip)

    server = ThreadingHTTPServer((HOST, port), Handler)
    if cert_pair is not None:
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_pair[0]), keyfile=str(cert_pair[1]))
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
            https_enabled = True
        except Exception:
            https_enabled = False

    scheme = 'https' if https_enabled else 'http'
    local_url = f'{scheme}://127.0.0.1:{port}'
    phone_url = f'{scheme}://{lan_ip}:{port}'
    SERVER_INFO.update({
        'https_enabled': https_enabled,
        'lan_ip': lan_ip,
        'port': port,
        'local_url': local_url,
        'phone_url': phone_url,
        'qr_svg': _generate_qr_svg(phone_url),
    })

    print(f'VLA_WEB,{local_url}', flush=True)
    print(f'Local PC URL: {local_url}', flush=True)
    print(f'Phone LAN URL: {phone_url}', flush=True)
    if not https_enabled:
        print('WARNING: HTTPS disabled or unavailable; phone LAN mic may be blocked by mobile browsers.', flush=True)
    webbrowser.open(local_url)
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        CONTROL.stop()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
