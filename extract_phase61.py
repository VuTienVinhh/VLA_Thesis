import json, zipfile
from collections import Counter
from pathlib import Path

LOG_DIR = Path(r'D:\VLA-PROJECT\logs')
OUT_DIR = Path(r'D:\VLA_Thesis\logs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    'VLA_DEBUG_20261208_174132_9acd87.zip',
    'VLA_DEBUG_20261208_174343_33cb9e.zip',
    'VLA_DEBUG_20261208_174651_0b5eb9.zip',
    'VLA_DEBUG_20261208_223207_4a0388.zip',
    'VLA_DEBUG_20261208_223908_504b93.zip',
    'VLA_DEBUG_20261208_224108_da0b3a.zip',
    'VLA_DEBUG_20261208_224950_08cd54.zip',
]

sum_lines = [f'Phase 6.1 summary ({len(TARGETS)} runs)']
det_lines = []

for name in TARGETS:
    zp = LOG_DIR / name
    if not zp.exists():
        sum_lines.append(f'MISSING: {zp}')
        continue
    with zipfile.ZipFile(zp) as z:
        js = sorted(f for f in z.namelist() if f.endswith('.jsonl') and 'velocity_' in f)
        if not js:
            sum_lines.append(f'NO_JSONL: {name}')
            continue
        raw = z.read(js[-1]).decode('utf-8', errors='replace').splitlines()

    evts = [json.loads(l) for l in raw if l.strip()]
    t0 = evts[0]['at'] if evts else 0.0
    start = next((e for e in evts if e.get('event') == 'session_start'), {})
    end = next((e for e in reversed(evts) if e.get('event') == 'session_end'), {})

    modes, prims, vis_c = Counter(), Counter(), Counter()
    occs, frees, mems = [], [], []
    relays, key_evts = [], []
    vy_nz = 0
    diag_ticks = 0
    last_safety, last_pred = {}, {}
    prev_mode, prev_prim = None, None

    det_lines.append('=' * 76)
    det_lines.append(f'FILE: {name}')

    for e in evts:
        ev = e.get('event')
        t = round(e.get('at', t0) - t0, 2)
        tk = e.get('tick', -1)
        if ev == 'safety_eval':
            last_safety = e
            p = e.get('chosen_primitive')
            if p is not None:
                prims[p] += 1
                if str(p).startswith('diag_'):
                    diag_ticks += 1
            if e.get('occupied_cells') is not None:
                occs.append(e['occupied_cells'])
            if e.get('free_ratio') is not None:
                frees.append(e['free_ratio'])
            if e.get('memory_cells') is not None:
                mems.append(e['memory_cells'])
        elif ev == 'vla_prediction':
            last_pred = e
            vis_c[e.get('visible')] += 1
        elif ev == 'relay_stdout':
            ln = str(e.get('line', ''))
            if any(k in ln for k in ('TURN_BIND', 'TERRAIN_', 'STALL', 'FAULT', 'ESTOP', 'STOPPED,', 'RuntimeError', 'BRIDGE_EOF', 'READY')):
                relays.append(ln)
                det_lines.append(f't={t:6.2f} tk={tk:4d} relay: {ln}')
        elif ev in ('stop_decision', 'explore_phase_change', 'terrain_exit_retry', 'terrain_exit_timeout', 'motion_stall_watchdog', 'session_end'):
            key_evts.append(e)
            det_lines.append(f't={t:6.2f} tk={tk:4d} {ev}: {json.dumps(e, ensure_ascii=False)}')
        elif ev == 'control_tick':
            m = e.get('mode')
            modes[m] += 1
            cmd = e.get('cmd_sent')
            if isinstance(cmd, dict) and abs(cmd.get('vy', 0) or 0) > 0:
                vy_nz += 1
            elif isinstance(cmd, (list, tuple)) and len(cmd) >= 2 and abs(cmd[1] or 0) > 0:
                vy_nz += 1
            p = last_safety.get('chosen_primitive')
            if m != prev_mode or p != prev_prim or tk % 25 == 0:
                vis_info = (last_pred.get('visible'), last_pred.get('stop'), last_pred.get('apos_id'), last_pred.get('num_waypoints'))
                det_lines.append(
                    f"t={t:6.2f} tk={tk:4d} {str(m):15s} cmd={cmd} "
                    f"pose={e.get('pose_odom')} prim={p} clr={last_safety.get('min_clearance_m')} "
                    f"occ={last_safety.get('occupied_cells')} mem={last_safety.get('memory_cells')} "
                    f"free={last_safety.get('free_ratio')} side={last_safety.get('avoid_side')} vis={vis_info}"
                )
                prev_mode, prev_prim = m, p

    avg_occ = round(sum(occs) / len(occs), 1) if occs else 0.0
    avg_free = round(sum(frees) / len(frees), 3) if frees else 0.0
    avg_mem = round(sum(mems) / len(mems), 1) if mems else 0.0
    sum_lines.append('=' * 76)
    sum_lines.append(name)
    sum_lines.append(f"  build={start.get('pc_build')} hub={start.get('hub_build')} identity={start.get('identity')}")
    sum_lines.append(f"  cal={start.get('calibration')} geo={start.get('geometry')}")
    sum_lines.append(f"  end={end.get('reason')} dur={end.get('duration_s')}s rollout_ratio={end.get('rollout_ratio')} stop_ok={end.get('stop_confirmed')} nz_after_stop={end.get('nonzero_cmds_after_stop')}")
    sum_lines.append(f"  modes={dict(modes)}")
    sum_lines.append(f"  prims={dict(prims)}")
    sum_lines.append(f"  mecanum_vy_nz_ticks={vy_nz} diag_eval_ticks={diag_ticks}")
    sum_lines.append(f"  visible={dict(vis_c)} avg_occ={avg_occ} avg_mem={avg_mem} avg_free_ratio={avg_free}")
    sum_lines.append(f"  relays({len(relays)})={relays[:30]}")
    for ke in key_evts:
        if ke.get('event') != 'session_end':
            sum_lines.append(f"  EVT: {json.dumps(ke, ensure_ascii=False)}")

(OUT_DIR / 'PHASE6_1_SUMMARY.txt').write_text('\n'.join(sum_lines) + '\n', encoding='utf-8')
(OUT_DIR / 'PHASE6_1_DETAIL.txt').write_text('\n'.join(det_lines) + '\n', encoding='utf-8')
print('DONE:', OUT_DIR / 'PHASE6_1_SUMMARY.txt', OUT_DIR / 'PHASE6_1_DETAIL.txt')
