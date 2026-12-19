import collections
import glob
import json
import os
import zipfile

LOG_SRC = r"D:\VLA-PROJECT\logs\VLA_DEBUG_20261208_10*.zip"
OUT_DIR = r"D:\VLA_Thesis\logs"
SUMMARY_PATH = os.path.join(OUT_DIR, "PHASE4_3_SUMMARY.txt")
DETAIL_PATH = os.path.join(OUT_DIR, "PHASE4_3_DETAIL.txt")

os.makedirs(OUT_DIR, exist_ok=True)
files = sorted(glob.glob(LOG_SRC))
print(f"Found {len(files)} Phase 4.3 zip(s)")


def load_recs(zp: str):
    with zipfile.ZipFile(zp) as z:
        js = sorted(n for n in z.namelist() if "velocity_" in n and n.endswith(".jsonl"))
        if not js:
            return []
        raw = z.open(js[-1]).read().decode("utf-8", "replace")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
    out.write(f"Phase 4.3 summary ({len(files)} runs)\n\n")
    for zp in files:
        out.write("=" * 76 + "\n" + os.path.basename(zp) + "\n")
        recs = load_recs(zp)
        if not recs:
            out.write("  NO velocity_*.jsonl\n")
            continue
        st = next((r for r in recs if r.get("event") == "session_start"), {})
        en = next((r for r in reversed(recs) if r.get("event") == "session_end"), {})
        out.write(
            f"  build={st.get('pc_build')} hub={st.get('hub_build')} identity={st.get('identity')}\n"
            f"  cal={st.get('calibration')} geo={st.get('geometry')}\n"
            f"  end={en.get('reason')} dur={en.get('duration_s')}s "
            f"rollout_ratio={en.get('rollout_ratio')} stop_ok={en.get('stop_confirmed')} "
            f"nz_after_stop={en.get('nonzero_cmds_after_stop')}\n"
        )
        modes = collections.Counter(r.get("mode") for r in recs if r.get("event") == "control_tick")
        prims = collections.Counter(
            r.get("chosen_primitive")
            for r in recs
            if r.get("event") == "safety_eval" and r.get("chosen_primitive")
        )
        vis = collections.Counter(r.get("visible") for r in recs if r.get("event") == "lightnav_pred")
        occ_vals = [r.get("occupied_cells", 0) for r in recs if r.get("event") == "safety_eval"]
        free_vals = [r.get("free_ratio") for r in recs if r.get("event") == "safety_eval" and r.get("free_ratio") is not None]
        relays = [
            r.get("line", "")
            for r in recs
            if r.get("event") == "relay"
            and any(k in r.get("line", "") for k in ("TURN_BIND", "TERRAIN_", "HUB_FEEDBACK", "STALL", "STOPPED"))
        ]
        evts = [
            r
            for r in recs
            if r.get("event")
            in (
                "explore_phase_change",
                "terrain_exit_retry",
                "terrain_exit_timeout",
                "motion_stall_watchdog",
                "stop_decision",
            )
        ]
        avg_occ = round(sum(occ_vals) / len(occ_vals), 1) if occ_vals else 0
        avg_free = round(sum(free_vals) / len(free_vals), 3) if free_vals else None
        out.write(f"  modes={dict(modes)}\n")
        out.write(f"  prims={dict(prims)}\n")
        out.write(f"  visible={dict(vis)} avg_occ={avg_occ} avg_free_ratio={avg_free}\n")
        out.write(f"  relays({len(relays)})={relays[:25]}\n")
        for e in evts:
            out.write("  EVT: " + json.dumps(e, ensure_ascii=False) + "\n")

with open(DETAIL_PATH, "w", encoding="utf-8") as out:
    for zp in files:
        out.write("=" * 80 + "\n" + os.path.basename(zp) + "\n")
        recs = load_recs(zp)
        if not recs:
            continue
        t0 = recs[0].get("at", 0.0)
        last_s = {}
        last_v = None
        last_sig = None
        for r in recs:
            ev = r.get("event")
            dt = round(r.get("at", t0) - t0, 2)
            if ev == "safety_eval":
                last_s = r
            elif ev == "lightnav_pred":
                last_v = (
                    r.get("visible"),
                    r.get("stop"),
                    r.get("apos_id"),
                    len(r.get("waypoints_body") or []),
                )
            elif ev in (
                "relay",
                "explore_phase_change",
                "terrain_exit_retry",
                "terrain_exit_timeout",
                "motion_stall_watchdog",
                "stop_decision",
                "session_end",
            ):
                line = r.get("line", "")
                if ev == "relay" and (
                    line.startswith("HUB_BUILD")
                    or line.startswith("WHEEL_DRIVE")
                    or line.startswith("WHEEL_ASSIST")
                    or line.startswith("WHEEL_RECOVERY")
                    or line.startswith("WHEEL_LAG_LIMIT")
                ):
                    continue
                body = {k: v for k, v in r.items() if k not in ("at", "tick", "event")}
                out.write(f"t={dt:6.2f} tk={r.get('tick')} {ev}: {json.dumps(body, ensure_ascii=False)}\n")
            elif ev == "control_tick":
                sig = (r.get("mode"), last_s.get("chosen_primitive"))
                if sig != last_sig or (r.get("tick", 0) % 25 == 0):
                    last_sig = sig
                    out.write(
                        f"t={dt:6.2f} tk={r.get('tick'):4d} {str(r.get('mode')):15s} "
                        f"cmd={r.get('cmd_sent')} pose={r.get('pose_odom')} "
                        f"prim={last_s.get('chosen_primitive')} clr={last_s.get('min_clearance_m')} "
                        f"occ={last_s.get('occupied_cells')} mem={last_s.get('memory_cells')} "
                        f"free={last_s.get('free_ratio')} vis={last_v}\n"
                    )

print("Done:", SUMMARY_PATH)
print("Done:", DETAIL_PATH)