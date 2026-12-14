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

WHEEL_NAMES = {'FL': 'front-left', 'FR': 'front-right',
               'RL': 'rear-left', 'RR': 'rear-right'}


def _is_virtual_lan_ip(ip: str) -> bool:
    return ip == '172.16.0.2' or ip.startswith('169.254.')


def _scan_host_lan_ip() -> str | None:
    """Scan local IPv4 addresses via getaddrinfo, preferring 192.168.* and 10.*."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        return None
    candidates: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip = sockaddr[0]
        if not ip or ip.startswith('127.') or ip.startswith('0.') or _is_virtual_lan_ip(ip):
            continue
        if ip not in candidates:
            candidates.append(ip)
    for prefix in ('192.168.', '10.'):
        for ip in candidates:
            if ip.startswith(prefix):
                return ip
    return candidates[0] if candidates else None


def _detect_lan_ip() -> str:
    """Return this PC's active LAN IPv4 address, avoiding WARP/link-local tunnels."""
    fallback_probe_ip = None
    probe_targets = (
        ('192.168.1.45', 80),
        ('192.168.1.1', 80),
        ('192.168.0.1', 80),
        ('10.255.255.255', 1),
        ('8.8.8.8', 80),
    )
    for target in probe_targets:
        sock = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            sock.connect(target)
            ip = sock.getsockname()[0]
            if ip and not ip.startswith('127.') and not ip.startswith('0.'):
                if not _is_virtual_lan_ip(ip):
                    return ip
                if fallback_probe_ip is None:
                    fallback_probe_ip = ip
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    if fallback_probe_ip is not None:
        scanned = _scan_host_lan_ip()
        if scanned:
            return scanned
        return fallback_probe_ip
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
        f'width="{box_size}" height="{box_size}" role="img" aria-label="Phone remote QR code">'
        f'<rect width="{total}" height="{total}" fill="#ffffff"/>'
        f'<path d="{path_d}" fill="#000000"/>'
        f'</svg>'
    )


def run_error(line, previous):
    prefix = 'PI: STOPPED,START_FAILED_'
    if line.startswith(prefix):
        wheel = WHEEL_NAMES.get(line.removeprefix(prefix))
        if wheel:
            return f"{line.removeprefix('PI: STOPPED,')} — Wheel {wheel} failed startup check."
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
            raise ValueError('Unrecognized LightNav interface on port 8785.')
        request = urllib.request.Request(
            base + path, data=b'{}',
            headers={'Content-Type': 'application/json', 'X-UI-Token': token[1]})
        with opener.open(request, timeout=120 if path == '/api/reset-run' else 3) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404 and path == '/api/reset-run':
            raise ValueError('Restart LightNav to load the Reset endpoint.') from error
        raise ValueError('LightNav returned an error for the request.') from error
    except OSError as error:
        raise ValueError('Unable to connect to LightNav on port 8785.') from error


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
            'lang': 'en-US',
            'timestamp': 0.0,
        }
        self.ui_seq = 0
        self.ui_settings = {
            'ui_seq': 0,
            'voice_lang': 'en-US',
            'voice_auto_start': False,
            'drive_history': 8,
            'updated_by': '',
        }

    def get_voice_state(self):
        with self.lock:
            return dict(self.voice_state)

    def get_ui_settings(self):
        with self.lock:
            return dict(self.ui_settings)

    def update_ui_settings(self, voice_lang=None, voice_auto_start=None, drive_history=None, source='pc'):
        if voice_lang is not None and voice_lang not in ('vi-VN', 'en-US'):
            raise ValueError('Invalid language (only vi-VN or en-US supported).')
        if drive_history is not None and (type(drive_history) is not int or drive_history not in (4, 8)):
            raise ValueError('Select 4 or 8 frames.')
        auto_val = bool(voice_auto_start) if voice_auto_start is not None else None
        source_clean = source if source in ('pc', 'phone') else 'pc'

        with self.lock:
            changed = False
            if voice_lang is not None and self.ui_settings['voice_lang'] != voice_lang:
                self.ui_settings['voice_lang'] = voice_lang
                changed = True
            if auto_val is not None and self.ui_settings['voice_auto_start'] != auto_val:
                self.ui_settings['voice_auto_start'] = auto_val
                changed = True
            if drive_history is not None and self.ui_settings['drive_history'] != drive_history:
                self.ui_settings['drive_history'] = drive_history
                changed = True
            if changed:
                self.ui_seq += 1
                self.ui_settings['ui_seq'] = self.ui_seq
                self.ui_settings['updated_by'] = source_clean
            return dict(self.ui_settings)

    def handle_voice_command(self, transcript, lang='vi-VN', auto_start=False, source='pc', history=8):
        if not isinstance(transcript, str):
            raise ValueError('Missing voice transcript.')
        lang_clean = lang if isinstance(lang, str) and lang.strip() else 'vi-VN'
        source_clean = source if source in ('pc', 'phone') else 'pc'
        auto_flag = bool(auto_start)
        norm = normalize_voice_command(transcript, lang=lang_clean)
        action = norm['action']
        normalized = norm['normalized']
        raw = norm['raw']

        sync_lang = norm['lang'] if norm['lang'] in ('vi-VN', 'en-US') else None
        self.update_ui_settings(
            voice_lang=sync_lang,
            voice_auto_start=auto_flag,
            source=source_clean,
        )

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
            message = res.get('message') or 'Emergency stop command received.'
        elif action == 'navigate':
            if auto_flag:
                try:
                    start_res = self.start(normalized, history=history)
                    started = bool(start_res.get('started'))
                    message = 'Voice command received; starting robot automatically.'
                except ValueError as err:
                    message = f'Prompt filled, but failed to start: {err}'
            else:
                message = 'Normalized and filled navigation prompt.'
        else:
            message = 'Could not understand voice command.'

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
                   'voice': dict(self.voice_state),
                   'ui_settings': dict(self.ui_settings)}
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
            raise ValueError('Instruction must be 1–240 characters.')
        if type(history) is not int or history not in (4, 8):
            raise ValueError('Select 4 or 8 frames.')
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                raise ValueError('A run is already active. Click Stop Robot before starting another.')
            if not PY.exists():
                raise ValueError('LightNav .ai_venv not found in Downloads.')
            if not KEY.exists():
                raise ValueError('SSH key not configured. Run one-time SSH setup first.')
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
            return {'started': True, 'message': 'Camera & AI active (monitoring mode).' if observe_only else ''}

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
                        self.error = 'Process exited with code ' + str(proc.returncode)

    def stop(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return {'requested': False}
            (self.run / 'STOP_REQUESTED').touch()
            self.phase = 'STOPPING'
            return {'requested': True, 'message': 'STOP requested. If the robot does not halt, cut motor power.'}

    def pause_ai(self):
        with self.lock:
            stopped = self.stop()['requested']
            lightnav_post('/api/pause')
            message = 'AI paused. Live camera feed remains active.'
            if stopped:
                message += ' Stop request sent to robot.'
            return {'message': message}

    def reset_run(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None or (
                    self.reader is not None and self.reader.is_alive()):
                raise ValueError('Click Stop Robot and wait for the run to finish before resetting.')
            if self.export_state == 'WORKING':
                raise ValueError('Wait for Export Log to finish before resetting.')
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
            message = 'Session reset. Click Start Camera/AI to begin.'
            if failures:
                message = 'Reset completed, but some files could not be removed: ' + ', '.join(failures)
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

PAGE = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>LightNav VLA Control</title>
<style>
:root{
  --bg:#060714;
  --surface:rgba(15,23,42,.72);
  --surface-strong:rgba(15,23,42,.9);
  --border:rgba(148,163,184,.16);
  --border-hi:rgba(148,163,184,.28);
  --text:#f1f5f9;
  --muted:#94a3b8;
  --blue-1:#3b82f6;
  --blue-2:#2563eb;
  --indigo:#4f46e5;
  --red:#ef4444;
  --red-2:#dc2626;
  --green:#10b981;
  --amber:#f59e0b;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{
  font:13.5px/1.45 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  color:var(--text);
  background-color:var(--bg);
  background-image:
    radial-gradient(640px circle at 10% -8%,rgba(59,130,246,.2),rgba(79,70,229,.09) 42%,transparent 72%),
    radial-gradient(480px circle at 92% 6%,rgba(79,70,229,.1),transparent 65%),
    linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),
    linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);
  background-size:100% 100%,100% 100%,32px 32px,32px 32px;
  background-attachment:fixed;
  -webkit-font-smoothing:antialiased;
}
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
svg.ico{width:15px;height:15px;flex:0 0 auto;display:block}
.glass{
  background:var(--surface);
  border:1px solid var(--border);
  backdrop-filter:blur(14px);
  -webkit-backdrop-filter:blur(14px);
}
/* --- PC SHELL --- */
.pc-shell{display:flex;flex-direction:column;height:100vh;overflow:hidden}
body.phone-mode .pc-shell{display:none}
body.phone-mode .phone-remote{display:flex}
.pc-header{
  position:relative;z-index:20;
  padding:8px 14px 7px;
  border-bottom:1px solid var(--border);
  background:rgba(6,7,20,.78);
  backdrop-filter:blur(16px);
  -webkit-backdrop-filter:blur(16px);
  display:flex;flex-direction:column;gap:7px;
}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:14.5px;letter-spacing:-.01em;color:#f8fafc}
.brand-mark{
  width:26px;height:26px;border-radius:8px;display:grid;place-items:center;
  background:linear-gradient(135deg,var(--blue-1),var(--indigo));
  box-shadow:0 0 18px rgba(59,130,246,.35);color:#fff;
}
.status-strip{display:flex;align-items:center;gap:6px;flex:1 1 auto;min-width:0;flex-wrap:wrap}
.top-actions{display:flex;align-items:center;gap:6px;flex:0 0 auto}
.pill{
  display:inline-flex;align-items:center;gap:6px;
  padding:3px 10px;border-radius:999px;font-size:12px;font-weight:500;
  background:rgba(30,41,59,.7);border:1px solid var(--border);color:#cbd5e1;
  max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
.pill.ok{background:rgba(16,185,129,.14);border-color:rgba(16,185,129,.35);color:#6ee7b7}
.pill.warn{background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.35);color:#fcd34d}
.pill.err{background:rgba(239,68,68,.15);border-color:rgba(239,68,68,.38);color:#fca5a5}
.pill.blue{background:rgba(59,130,246,.16);border-color:rgba(59,130,246,.35);color:#93c5fd}
.dot{width:7px;height:7px;border-radius:50%;background:var(--muted);flex:0 0 auto}
.dot.ok{background:var(--green);box-shadow:0 0 8px rgba(16,185,129,.7)}
.dot.warn{background:var(--amber);box-shadow:0 0 8px rgba(245,158,11,.7)}
.dot.err{background:var(--red);box-shadow:0 0 8px rgba(239,68,68,.7)}
.cmd-bar{
  display:flex;align-items:center;gap:7px;flex-wrap:wrap;
  padding:6px 10px;border-radius:12px;
}
.prompt-wrap{display:flex;align-items:center;gap:6px;flex:1 1 280px;min-width:210px}
#task{
  flex:1 1 auto;min-width:0;height:34px;padding:0 12px;border-radius:999px;
  background:rgba(2,6,23,.72);color:var(--text);border:1px solid var(--border-hi);
  font:inherit;outline:none;transition:border-color .15s,box-shadow .15s;
}
#task:focus{border-color:var(--blue-1);box-shadow:0 0 0 3px rgba(59,130,246,.18)}
#task::placeholder{color:#64748b}
button{
  display:inline-flex;align-items:center;justify-content:center;gap:6px;
  height:34px;padding:0 13px;border-radius:999px;border:1px solid transparent;
  font:600 12.5px/1 inherit;cursor:pointer;white-space:nowrap;
  transition:transform .12s,box-shadow .15s,background .15s,border-color .15s,opacity .15s;
}
button:active:not(:disabled){transform:scale(.97)}
button:disabled{opacity:.42;cursor:not-allowed}
.btn-primary{
  background:linear-gradient(135deg,var(--blue-1),var(--blue-2));color:#fff;
  box-shadow:0 4px 16px rgba(37,99,235,.32);
}
.btn-primary:hover:not(:disabled){box-shadow:0 6px 20px rgba(59,130,246,.45)}
.btn-stop{
  background:linear-gradient(135deg,var(--red),var(--red-2));color:#fff;
  box-shadow:0 4px 14px rgba(239,68,68,.28);
}
.btn-stop:hover:not(:disabled){box-shadow:0 6px 18px rgba(239,68,68,.42)}
.btn-glass{
  background:rgba(30,41,59,.72);color:#e2e8f0;border-color:var(--border-hi);
}
.btn-glass:hover:not(:disabled){background:rgba(51,65,85,.8);border-color:rgba(148,163,184,.4)}
.btn-mic{
  background:linear-gradient(135deg,var(--blue-1),var(--indigo));color:#fff;
  box-shadow:0 4px 14px rgba(59,130,246,.3);padding:0 14px;
}
.btn-mic.listening{
  background:linear-gradient(135deg,#f59e0b,#d97706);color:#0b0f19;
  box-shadow:0 0 0 4px rgba(245,158,11,.22),0 4px 16px rgba(245,158,11,.4);
  animation:micPulse 1.2s ease-in-out infinite;
}
@keyframes micPulse{0%,100%{opacity:1}50%{opacity:.78}}
.seg{
  display:inline-flex;align-items:center;padding:2px;border-radius:999px;
  background:rgba(2,6,23,.72);border:1px solid var(--border);
}
.seg button{
  height:28px;padding:0 10px;border-radius:999px;background:transparent;
  color:var(--muted);font-size:12px;font-weight:600;box-shadow:none;
}
.seg button.active{
  background:linear-gradient(135deg,var(--blue-1),var(--blue-2));color:#fff;
  box-shadow:0 2px 8px rgba(37,99,235,.35);
}
.switch-wrap{
  display:inline-flex;align-items:center;gap:7px;cursor:pointer;user-select:none;
  font-size:12.5px;color:#cbd5e1;padding:0 4px;
}
.switch{position:relative;display:inline-block;width:34px;height:19px}
.switch input{opacity:0;width:0;height:0}
.slider{
  position:absolute;inset:0;border-radius:999px;
  background:rgba(51,65,85,.85);border:1px solid var(--border-hi);transition:.2s;
}
.slider:before{
  content:"";position:absolute;height:13px;width:13px;left:2px;top:2px;
  border-radius:50%;background:#e2e8f0;transition:.2s;
}
.switch input:checked + .slider{background:var(--blue-1);border-color:var(--blue-1)}
.switch input:checked + .slider:before{transform:translateX(15px);background:#fff}
select#driveHistory{
  height:34px;padding:0 10px;border-radius:999px;
  background:rgba(2,6,23,.72);color:var(--text);border:1px solid var(--border-hi);
  font:500 12.5px inherit;outline:none;cursor:pointer;
}
.ctrl-group{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.voice-strip{
  display:flex;align-items:center;gap:8px;flex-wrap:wrap;
  padding:4px 10px;border-radius:10px;font-size:12px;color:var(--muted);
}
.voice-strip .val{color:#e2e8f0;font-weight:500}
.voice-strip .arrow{color:#475569}
.voice-strip .msg-err{color:#fca5a5;margin-left:auto;font-weight:500}
.phone-popover{
  display:none;position:absolute;top:48px;right:14px;z-index:40;
  width:min(460px,calc(100vw - 28px));padding:14px;border-radius:14px;
  background:var(--surface-strong);border:1px solid var(--border-hi);
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  box-shadow:0 18px 48px rgba(0,0,0,.6);
  gap:14px;align-items:center;flex-wrap:wrap;
}
.phone-popover.show{display:flex}
.phone-qr{background:#fff;padding:6px;border-radius:10px;line-height:0;flex:0 0 auto}
.phone-meta{flex:1 1 200px;font-size:12.5px;line-height:1.5;color:#cbd5e1}
.phone-url{
  font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
  color:#93c5fd;font-size:12.5px;word-break:break-all;margin:4px 0;
}
.https-warn{
  display:flex;align-items:flex-start;gap:6px;margin-top:6px;padding:6px 8px;
  border-radius:8px;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.3);
  color:#fcd34d;font-size:12px;line-height:1.4;
}
#events{
  display:none;margin:0;padding:8px 10px;max-height:128px;overflow:auto;
  border-radius:10px;background:rgba(2,6,23,.85);border:1px solid var(--border);
  font:11.5px/1.4 ui-monospace,SFMono-Regular,Consolas,monospace;color:#cbd5e1;
}
#events.show{display:block}
a#download{
  display:inline-flex;align-items:center;height:30px;padding:0 10px;border-radius:999px;
  background:rgba(16,185,129,.16);border:1px solid rgba(16,185,129,.35);
  color:#6ee7b7;text-decoration:none;font-size:12px;font-weight:600;
}
iframe#lightnav{flex:1 1 auto;width:100%;min-height:0;border:0;display:block;background:#040610}

/* --- PHONE REMOTE MODE --- */
.phone-remote{
  display:none;flex-direction:column;justify-content:space-between;align-items:center;
  min-height:100dvh;width:100%;padding:16px 16px calc(18px + env(safe-area-inset-bottom,0px));
  gap:16px;
}
.phone-top{
  width:100%;max-width:440px;padding:10px 12px;border-radius:16px;
  display:flex;flex-direction:column;gap:10px;
}
.phone-top-row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.phone-stage{
  flex:1 1 auto;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:18px;width:100%;max-width:440px;padding:10px 0;
}
.mic-orbit{position:relative;display:grid;place-items:center;width:196px;height:196px}
.mic-ring{
  position:absolute;inset:12px;border-radius:50%;
  border:2px solid rgba(59,130,246,.38);opacity:0;pointer-events:none;
}
.mic-orbit.listening .mic-ring{animation:ripple 1.8s cubic-bezier(.16,1,.3,1) infinite}
.mic-orbit.listening .mic-ring.r2{animation-delay:.6s}
@keyframes ripple{
  0%{transform:scale(.82);opacity:.85}
  100%{transform:scale(1.36);opacity:0}
}
#phoneMicBtn{
  position:relative;z-index:2;width:136px;height:136px;border-radius:50%;padding:0;
  border:1px solid rgba(147,197,253,.35);
  background:linear-gradient(145deg,#3b82f6,#2563eb);color:#fff;
  box-shadow:0 16px 40px rgba(37,99,235,.48),inset 0 1px 1px rgba(255,255,255,.3);
}
#phoneMicBtn svg{width:46px;height:46px}
#phoneMicBtn.listening{
  background:linear-gradient(145deg,#60a5fa,#2563eb);
  box-shadow:0 0 0 6px rgba(59,130,246,.24),0 18px 46px rgba(37,99,235,.6);
}
.phone-mic-label{font-size:16px;font-weight:600;color:#f8fafc;letter-spacing:-.01em}
.phone-mic-sub{font-size:12.5px;color:var(--muted);margin-top:-10px}
#phoneStopBtn{
  height:40px;padding:0 20px;font-size:13.5px;
  background:rgba(239,68,68,.16);color:#fca5a5;border:1px solid rgba(239,68,68,.38);
  box-shadow:none;
}
#phoneStopBtn.active-run{
  background:linear-gradient(135deg,var(--red),var(--red-2));color:#fff;border-color:transparent;
  box-shadow:0 8px 24px rgba(239,68,68,.42);
}
.phone-noti{
  width:100%;max-width:440px;padding:12px 14px;border-radius:16px;
  display:flex;flex-direction:column;gap:6px;font-size:13px;
}
.phone-noti-row{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.phone-noti-k{font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);flex:0 0 auto}
.phone-noti-v{color:#f1f5f9;text-align:right;word-break:break-word;font-weight:500}
.phone-noti-msg{
  padding-top:6px;border-top:1px solid var(--border);font-size:12.5px;color:#93c5fd;min-height:20px;
}
.phone-noti-msg.err{color:#fca5a5}
</style>
<body>
<select id="voiceLang" class="sr-only" aria-label="Voice recognition language">
  <option value="vi-VN">vi-VN</option>
  <option value="en-US" selected>en-US</option>
</select>

<!-- PC CONTROL SHELL -->
<div class="pc-shell">
  <header class="pc-header">
    <div class="topbar">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="3 11 22 2 13 21 11 13 3 11"/></svg>
        </span>
        <span>LightNav VLA Control</span>
      </div>
      <div class="status-strip">
        <span id="phasePill" class="pill blue"><span id="phaseDot" class="dot"></span><span id="phase">READY</span></span>
        <span id="ai" class="pill">Camera/AI Offline</span>
      </div>
      <div class="top-actions">
        <button id="phoneToggle" class="btn-glass" type="button">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="2" width="12" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>
          <span>Phone Mic (LAN)</span>
        </button>
        <button id="toggle" class="btn-glass" type="button">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
          <span>Log Details</span>
        </button>
      </div>
    </div>

    <div class="cmd-bar glass">
      <div class="prompt-wrap">
        <input id="task" type="text" placeholder="Enter navigation prompt or click Mic..." aria-label="Navigation prompt" maxlength="240">
        <button id="micBtn" class="btn-mic" type="button">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
          <span>Mic</span>
        </button>
        <span id="micStatus" class="pill">Ready</span>
      </div>

      <div class="seg" role="group" aria-label="Voice recognition language">
        <button type="button" class="lang-btn" data-lang="vi-VN">VI</button>
        <button type="button" class="lang-btn active" data-lang="en-US">EN</button>
      </div>

      <label class="switch-wrap">
        <span class="switch"><input id="voiceAutoStart" type="checkbox"><span class="slider"></span></span>
        <span>Auto-Run</span>
      </label>

      <select id="driveHistory" aria-label="AI frame history">
        <option value="8">8 frames</option>
        <option value="4">4 frames</option>
      </select>

      <div class="ctrl-group">
        <button id="services" class="btn-glass" type="button">Start Camera/AI</button>
        <button id="start" class="btn-primary" type="button">Start Robot</button>
        <button id="stop" class="btn-stop" type="button">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>
          <span>Stop Robot</span>
        </button>
        <button id="pauseAI" class="btn-glass" type="button" disabled>Pause AI</button>
        <button id="resetRun" class="btn-glass" type="button" disabled>Reset Run</button>
        <button id="export" class="btn-glass" type="button">Export Log</button>
        <span id="exportStatus" role="status" style="font-size:12px;color:var(--muted)"></span>
        <a id="download" href="/api/download" hidden>Download ZIP</a>
      </div>
    </div>

    <div class="voice-strip glass">
      <span>Raw: <span id="voiceRaw" class="val">—</span></span>
      <span class="arrow">→</span>
      <span>LightNav-0 Prompt: <span id="voiceNorm" class="val">—</span></span>
      <span id="voiceSource" class="pill" hidden></span>
      <span id="msg" class="msg-err"></span>
    </div>

    <div id="phoneBox" class="phone-popover">
      <div class="phone-qr">__QR_SVG__</div>
      <div class="phone-meta">
        <div style="font-weight:600;color:#f8fafc">Phone Mic (LAN)</div>
        <div>Scan QR code or open this URL on the same Wi-Fi network:</div>
        <div class="phone-url">__PHONE_URL__</div>
        <div style="color:#94a3b8;font-size:12px">First time opening: Chrome select <b>Advanced → Proceed</b>; Safari select <b>Show Details → Visit this website</b>.</div>
        __HTTPS_WARN__
      </div>
    </div>

    <pre id="events"></pre>
  </header>
  <iframe id="lightnav" title="LightNav Camera & Map" src="about:blank"></iframe>
</div>

<!-- PHONE REMOTE VIEW -->
<main class="phone-remote" aria-label="LightNav Voice Remote">
  <div class="phone-top glass">
    <div class="phone-top-row">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="3 11 22 2 13 21 11 13 3 11"/></svg>
        </span>
        <span>LightNav Voice Remote</span>
      </div>
      <span id="phoneConnPill" class="pill"><span id="phoneConnDot" class="dot"></span><span id="phoneConnText">Connecting...</span></span>
    </div>
    <div class="phone-top-row">
      <div class="seg" role="group" aria-label="Voice recognition language">
        <button type="button" class="lang-btn" data-lang="vi-VN">VI</button>
        <button type="button" class="lang-btn active" data-lang="en-US">EN</button>
      </div>
      <label class="switch-wrap">
        <span class="switch"><input id="phoneAutoStart" type="checkbox"><span class="slider"></span></span>
        <span>Auto-Run</span>
      </label>
    </div>
  </div>

  <div class="phone-stage">
    <div id="phoneMicOrbit" class="mic-orbit">
      <span class="mic-ring"></span>
      <span class="mic-ring r2"></span>
      <button id="phoneMicBtn" type="button" aria-label="Tap to Speak">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/><line x1="8" y1="23" x2="16" y2="23"/></svg>
      </button>
    </div>
    <div id="phoneMicLabel" class="phone-mic-label">Tap to Speak</div>
    <div id="phonePhaseSub" class="phone-mic-sub">Status: READY</div>
    <button id="phoneStopBtn" type="button">
      <svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>
      <span>Emergency Stop</span>
    </button>
  </div>

  <section class="phone-noti glass" aria-live="polite">
    <div class="phone-noti-row">
      <span class="phone-noti-k">LAST HEARD</span>
      <span id="phoneRaw" class="phone-noti-v">—</span>
    </div>
    <div class="phone-noti-row">
      <span class="phone-noti-k">PC PROMPT</span>
      <span id="phoneNorm" class="phone-noti-v">—</span>
    </div>
    <div id="phoneMsg" class="phone-noti-msg">Ready for voice command.</div>
  </section>
</main>

<script>
const csrf='__CSRF__';
const urlParams=new URLSearchParams(location.search);
const VOICE_SOURCE=(location.hostname==='127.0.0.1'||location.hostname==='localhost')?'pc':'phone';
const IS_PHONE_VIEW=(VOICE_SOURCE==='phone'||urlParams.get('view')==='phone');
const SYNC_SOURCE=IS_PHONE_VIEW?'phone':'pc';
if(IS_PHONE_VIEW){document.body.classList.add('phone-mode');}

let loaded=false;
let lastVoiceSeq=0;
let lastUiSeq=0;
let applyingRemoteUi=false;

const $=sel=>document.querySelector(sel);
const $$=sel=>Array.from(document.querySelectorAll(sel));

const EN_MAP=[
  [/LightNav \\u0111ang ch\\u1ea1y\\s*[\\u2014\\u2013-]\\s*m\\u0169i t\\u00ean chuy\\u1ec3n g\\u00f3c m\\u01b0\\u1ee3t/gi,'LightNav active \\u2014 smoothed heading vector'],
  [/AI \\u0111ang Standby|AI \\u0111ang t\\u1ea1m d\\u1eebng|AI t\\u1ea1m d\\u1eebng/gi,'AI Standby'],
  [/M\\u1ea5t camera/gi,'Camera lost'],
  [/L\\u1ed7i camera/gi,'Camera error'],
  [/Ch\\u01b0a c\\u00f3 \\u1ea3nh/gi,'No camera frame'],
  [/Ch\\u01b0a c\\u00f3 k\\u1ebft qu\\u1ea3/gi,'No prediction yet'],
  [/K\\u1ebft qu\\u1ea3 c\\u0169/gi,'Stale prediction'],
  [/L\\u1ed7i/gi,'Error']
];
function normalizeEn(text){
  if(typeof text!=='string'||!text)return text==null?'':String(text);
  let out=text;
  for(const [re,rep] of EN_MAP)out=out.replace(re,rep);
  return out;
}
function setText(el,text){
  if(!el)return;
  const next=normalizeEn(text);
  if(el.textContent!==next)el.textContent=next;
}

function taskSettings(){
  return {instruction:$('#task').value,history:Number($('#driveHistory').value)};
}
async function post(path,data={}){
  let r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-VLA-CSRF':csrf},body:JSON.stringify(data)});
  let x=await r.json();
  if(!r.ok)throw Error(x.error||r.status);
  return x;
}
function message(text,isErr=false){
  const clean=normalizeEn(text||'');
  setText($('#msg'),clean);
  const pm=$('#phoneMsg');
  if(pm&&clean){
    setText(pm,clean);
    const nextCls='phone-noti-msg'+(isErr?' err':'');
    if(pm.className!==nextCls)pm.className=nextCls;
  }
}
function setMicStatus(text,cls){
  const el=$('#micStatus');
  if(el){
    el.textContent=text;
    el.className='pill'+(cls?' '+cls:'');
  }
  const lbl=$('#phoneMicLabel');
  if(lbl){
    lbl.textContent=(cls==='warn')?'Listening...':(cls==='ok')?'Command Sent':(cls==='err')?'Mic Error':'Tap to Speak';
  }
}
function setListeningUI(active){
  $('#micBtn').classList.toggle('listening',active);
  $('#phoneMicBtn').classList.toggle('listening',active);
  $('#phoneMicOrbit').classList.toggle('listening',active);
}
function renderUiControls(lang,autoStart,history){
  if(lang){
    $('#voiceLang').value=lang;
    $$('.lang-btn').forEach(b=>b.classList.toggle('active',b.dataset.lang===lang));
  }
  if(typeof autoStart==='boolean'){
    $('#voiceAutoStart').checked=autoStart;
    $('#phoneAutoStart').checked=autoStart;
  }
  if(history===4||history===8){
    $('#driveHistory').value=String(history);
  }
}
function applyUiSettings(u){
  if(!u||typeof u.ui_seq!=='number'||u.ui_seq<=lastUiSeq)return;
  lastUiSeq=u.ui_seq;
  applyingRemoteUi=true;
  renderUiControls(u.voice_lang,u.voice_auto_start,u.drive_history);
  applyingRemoteUi=false;
}
async function pushUiSettings(patch){
  if(applyingRemoteUi)return;
  try{
    const updated=await post('/api/ui_settings',Object.assign({},patch,{source:SYNC_SOURCE}));
    applyUiSettings(updated);
  }catch(e){message(e.message,true);}
}
function applyVoiceState(vs){
  if(!vs||!vs.voice_seq||vs.voice_seq<=lastVoiceSeq)return;
  lastVoiceSeq=vs.voice_seq;
  const rawText=vs.raw_transcript||'—';
  const normText=vs.normalized_prompt||(vs.action==='stop'?'[EMERGENCY STOP]':'—');
  $('#voiceRaw').textContent=rawText;
  $('#voiceNorm').textContent=normText;
  $('#phoneRaw').textContent=rawText;
  $('#phoneNorm').textContent=normText;
  const srcEl=$('#voiceSource');
  if(vs.source){
    srcEl.hidden=false;
    srcEl.textContent=vs.source==='phone'?'Phone':'PC';
    srcEl.className='pill '+(vs.source==='phone'?'ok':'blue');
  }
  if(vs.action==='navigate'&&vs.normalized_prompt){
    $('#task').value=vs.normalized_prompt;
  }
}

// 2-way synced control listeners
$$('.lang-btn').forEach(btn=>{
  btn.onclick=()=>{
    const lang=btn.dataset.lang;
    renderUiControls(lang,null,null);
    pushUiSettings({voice_lang:lang});
  };
});
$('#voiceAutoStart').onchange=(e)=>{
  const val=!!e.target.checked;
  renderUiControls(null,val,null);
  pushUiSettings({voice_auto_start:val});
};
$('#phoneAutoStart').onchange=(e)=>{
  const val=!!e.target.checked;
  renderUiControls(null,val,null);
  pushUiSettings({voice_auto_start:val});
};
$('#driveHistory').onchange=(e)=>{
  pushUiSettings({drive_history:Number(e.target.value)});
};

// PC & Phone action buttons
$('#services').onclick=async()=>{try{message((await post('/api/services',taskSettings())).message)}catch(e){message(e.message,true)}};
$('#start').onclick=async()=>{try{message('');await post('/api/start',taskSettings())}catch(e){message(e.message,true)}};
async function triggerStop(){
  try{message((await post('/api/stop')).message||'No active run');}
  catch(e){message(e.message,true);}
}
$('#stop').onclick=triggerStop;
$('#phoneStopBtn').onclick=triggerStop;
$('#export').onclick=async()=>{try{await post('/api/export')}catch(e){message(e.message,true)}};
$('#toggle').onclick=()=>$('#events').classList.toggle('show');
$('#phoneToggle').onclick=()=>$('#phoneBox').classList.toggle('show');
$('#pauseAI').onclick=async()=>{try{message((await post('/api/pause-ai')).message)}catch(e){message(e.message,true)}};

let resetting=false;
$('#resetRun').onclick=async()=>{
  if(resetting||!confirm('Delete images, AI results, and temporary logs for the current run? Download ZIP first if you want to keep them.'))return;
  resetting=true;
  $('#resetRun').disabled=true;
  message('Resetting...');
  try{
    let result=await post('/api/reset-run');
    $('#lightnav').src='about:blank';loaded=false;
    message(result.message);
  }catch(e){message(e.message,true)}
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
      lang:$('#voiceLang').value,
      auto_start:$('#voiceAutoStart').checked,
      source:SYNC_SOURCE,
      history:Number($('#driveHistory').value)
    });
    applyVoiceState({
      voice_seq:res.voice_seq,
      raw_transcript:res.raw,
      normalized_prompt:res.normalized,
      action:res.action,
      source:res.source
    });
    setMicStatus('Command received','ok');
    message(res.message||'');
  }catch(e){
    setMicStatus('Error','err');
    message(e.message,true);
  }
}

async function toggleFallbackRecorder(){
  if(mediaRecorder&&mediaRecorder.state==='recording'){
    mediaRecorder.stop();
    setListeningUI(false);
    setMicStatus('Sending...','warn');
    return;
  }
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    setMicStatus('Error','err');
    message('Browser does not support Mic or requires HTTPS.',true);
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
          applyVoiceState({voice_seq:x.voice_seq,raw_transcript:x.raw,normalized_prompt:x.normalized,action:x.action,source:SYNC_SOURCE});
          setMicStatus('Command received','ok');
          message(x.message||'');
        }else{
          setMicStatus('Error','err');
          message(x.error||'Browser does not support Web Speech API.',true);
        }
      }catch(err){
        setMicStatus('Error','err');
        message(err.message,true);
      }
    };
    mediaRecorder.start();
    setListeningUI(true);
    setMicStatus('Listening...','warn');
    message('Recording audio (tap Mic again to stop)...');
  }catch(e){
    setMicStatus('Error','err');
    message('Microphone access failed: '+e.message,true);
  }
}

function handleMicClick(){
  if(!SpeechRec){
    toggleFallbackRecorder();
    return;
  }
  if(listening&&recognition){
    recognition.stop();
    return;
  }
  recognition=new SpeechRec();
  recognition.lang=$('#voiceLang').value;
  recognition.interimResults=false;
  recognition.maxAlternatives=1;
  recognition.onstart=()=>{
    listening=true;
    setListeningUI(true);
    setMicStatus('Listening...','warn');
    message('Listening for voice command...');
  };
  recognition.onresult=(ev)=>{
    const transcript=(ev.results&&ev.results[0]&&ev.results[0][0])?ev.results[0][0].transcript:'';
    if(transcript)sendTranscript(transcript);
    else setMicStatus('Ready','');
  };
  recognition.onerror=(ev)=>{
    setMicStatus('Error','err');
    message('Mic error ('+ev.error+'): check microphone permission or HTTPS.',true);
  };
  recognition.onend=()=>{
    listening=false;
    setListeningUI(false);
  };
  try{
    recognition.start();
  }catch(e){
    setMicStatus('Error','err');
    message(e.message,true);
  }
}
$('#micBtn').onclick=handleMicClick;
$('#phoneMicBtn').onclick=handleMicClick;

async function poll(){
  try{
    let [r,vr]=await Promise.all([
      fetch('/api/status',{cache:'no-store'}),
      fetch('/api/voice_state',{cache:'no-store'})
    ]);
    let s=await r.json();
    let vs=await vr.json();
    applyVoiceState(vs);
    applyUiSettings(s.ui_settings);

    $('#pauseAI').disabled=resetting||!s.ai||!s.ai.running;
    $('#resetRun').disabled=resetting||!s.ai||s.active||s.export_state==='WORKING';
    setText($('#phase'),s.phase+(s.finished?' · '+s.finished:''));
    const nextDot='dot '+(s.error?'err':s.active?'ok':s.phase==='STOPPING'?'warn':'');
    if($('#phaseDot').className!==nextDot)$('#phaseDot').className=nextDot;
    setText($('#events'),s.last.join(String.fromCharCode(10)));
    setText($('#ai'),s.ai?(s.ai.running?'':'AI Standby · ')+'Cam '+Number(s.ai.camera_age_s||0).toFixed(2)+'s · AI '+Math.round(s.ai.predict_ms||0)+'ms'+(s.stream_plan?' · '+s.stream_plan:'')+(s.ai.error?' · Error: '+s.ai.error:''):'Camera/AI Offline');
    $('#download').hidden=!s.export_ready;
    $('#export').disabled=s.export_state==='WORKING';
    setText($('#exportStatus'),s.export_state==='WORKING'?'Exporting logs...':s.export_state==='READY'?'Log archive ready.':s.export_state.startsWith('ERROR')?'Export failed.':'');

    // Phone status indicators
    if($('#phoneConnDot').className!=='dot ok')$('#phoneConnDot').className='dot ok';
    setText($('#phoneConnText'),'Connected');
    setText($('#phonePhaseSub'),'Status: '+s.phase);
    $('#phoneStopBtn').classList.toggle('active-run',!!s.active);

    if(s.ai&&!loaded&&!IS_PHONE_VIEW&&VOICE_SOURCE==='pc'){
      $('#lightnav').src='http://127.0.0.1:8785/?view=embedded';loaded=true;
    }
    if(!s.ai&&loaded){$('#lightnav').src='about:blank';loaded=false;}
    if(s.export_state.startsWith('ERROR'))message(s.export_state,true);
    if(s.error)message(s.error,true);
  }catch(e){
    if($('#phoneConnDot').className!=='dot err')$('#phoneConnDot').className='dot err';
    setText($('#phoneConnText'),'Disconnected');
    message(e.message,true);
  }
}
setInterval(poll,600);poll();
</script></body></html>'''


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
    warn_svg = (
        '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    )
    https_warn = (
        ''
        if SERVER_INFO.get('https_enabled')
        else f'<div class="https-warn">{warn_svg}<span>Running over HTTP (cryptography/openssl unavailable). Mobile browsers may block LAN microphone; PC localhost mic still works.</span></div>'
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
        route = self.path.split('?', 1)[0]
        if route == '/':
            data = _render_page()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif route == '/api/status':
            self.send(200, CONTROL.status())
        elif route == '/api/voice_state':
            self.send(200, CONTROL.get_voice_state())
        elif route == '/api/ui_settings':
            self.send(200, CONTROL.get_ui_settings())
        elif route == '/api/download':
            with CONTROL.lock:
                path = CONTROL.export
            if path is None or not path.exists():
                return self.send(404, {'error': 'No ZIP archive available yet'})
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
                    raise ValueError('Invalid audio upload size.')
                _ = self.rfile.read(size)
                return self.send(200, {
                    'ok': False,
                    'supported': False,
                    'error': 'Offline STT is not installed on this PC. Open this page in Chrome/Edge (PC) or Chrome/Safari on mobile over HTTPS for live speech recognition.',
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
            elif self.path == '/api/ui_settings':
                result = CONTROL.update_ui_settings(
                    voice_lang=body.get('voice_lang'),
                    voice_auto_start=body.get('voice_auto_start'),
                    drive_history=body.get('drive_history'),
                    source=body.get('source', 'pc'),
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
