import json, zipfile
from collections import Counter
from pathlib import Path

LOG_DIR = Path(r'D:\VLA-PROJECT\logs')
OUT_DIR = Path(r'D:\VLA_Thesis\logs')
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    'VLA_DEBUG_20261208_141518_373256.zip',
    'VLA_DEBUG_20261208_141816_74d6d8.zip',
    'VLA_DEBUG_20261208_142127_4447e2.zip',
    'VLA_DEBUG_20261208_142403_4f9048.zip',
    'VLA_DEBUG_20261208_143531_b9efac.zip',
    'VLA_DEBUG_20261208_143720_137da5.zip',
]

sum_lines = [f'Phase 5 summary ({len(TARGETS)} runs)\n']
det_lines = []

for name in TARGETS:
    zp = LOG_DIR / name
    if not zp.exists():
        sum_lines.append(f'MISSING: {zp}\n')
        continue
    with zipfile.ZipFile(zp) as z:
        js = sorted(f for f in z.namelist() if f.endswith('.jsonl') and 'velocity_' in f)
        if not js:
            sum_lines.append(f'NO_JSONL: {name}\n')
            continue
        raw = z.read(js[-1]).decode('utf-8', errors='replace').splitlines()

    evts = [json.loads(l) for l in raw if l.strip()]
    t0 = evts[0]['at'] if evts else 0.0
    start = next((e for e in evts if e.get('event') == 'session_start'), {})
    end = next((e for e in reversed(evts) if e.get('event') == 'session_end'), {})

    modes, prims, vis_c = Counter(), Counter(), Counter()
    occs, frees, mems, relays, key_evts = [], [], [], [], []
    last_safety, last_pred = {}, {}

    det_lines.append('=' * 80)
    det_lines.append(name)
    prev_mode = prev_prim = None

    for e in evts:
        ev = e.get('event')
        t = e.get('at', t0) - t0
        tk = e.get('tick', 0)
        if ev == 'lightnav_pred':
            vis_c[e.get('visible')] += 1
            last_pred = e
        elif ev == 'safety_eval':
            last_safety = e
            if e.get('chosen_primitive'):
                prims[e['chosen_primitive']] += 1
            if e.get('occupied_cells') is not None:
                occs.append(e['occupied_cells'])
            if e.get('free_ratio') is not None:
                frees.append(e['free_ratio'])
            if e.get('memory_cells') is not None:
                mems.append(e['memory_cells'])
        elif ev == 'relay':
            ln = e.get('line', '')
            if any(k in ln for k in ('TURN_BIND', 'TERRAIN_', 'STALL_', 'STOPPED,', 'RuntimeError', 'BRIDGE_EOF', 'READY')):
                relays.append(ln)
                det_lines.append(f't={t:6.2f} tk={tk:4d} relay: {ln}')
        elif ev in ('stop_decision', 'explore_phase_change', 'terrain_exit_retry', 'terrain_exit_timeout', 'motion_stall_watchdog', 'session_end'):
            key_evts.append(e)
            det_lines.append(f't={t:6.2f} tk={tk:4d} {ev}: {json.dumps(e, ensure_ascii=False)}')
        elif ev == 'control_tick':
            m = e.get('mode')
            modes[m] += 1
            p = last_safety.get('chosen_primitive')
            if m != prev_mode or p != prev_prim or tk % 25 == 0:
                vis_info = (last_pred.get('visible'), last_pred.get('stop'), last_pred.get('apos_id'), last_pred.get('num_waypoints'))
                det_lines.append(
                    f"t={t:6.2f} tk={tk:4d} {str(m):15s} cmd={e.get('cmd_sent')} "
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
    sum_lines.append(f"  visible={dict(vis_c)} avg_occ={avg_occ} avg_mem={avg_mem} avg_free_ratio={avg_free}")
    sum_lines.append(f"  relays({len(relays)})={relays[:30]}")
    for ke in key_evts:
        if ke.get('event') != 'session_end':
            sum_lines.append(f"  EVT: {json.dumps(ke, ensure_ascii=False)}")

(OUT_DIR / 'PHASE5_SUMMARY.txt').write_text('\n'.join(sum_lines) + '\n', encoding='utf-8')
(OUT_DIR / 'PHASE5_DETAIL.txt').write_text('\n'.join(det_lines) + '\n', encoding='utf-8')
print('DONE:', OUT_DIR / 'PHASE5_SUMMARY.txt', OUT_DIR / 'PHASE5_DETAIL.txt')
