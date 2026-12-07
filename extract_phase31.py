"""Detailed timeline extractor for the 5 new Phase 3.1 test ZIPs (20261207_09*)."""
import json
import sys
import zipfile
from pathlib import Path

SRC_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\VLA-PROJECT\logs")
OUT_PATH = Path(r"D:\VLA_Thesis\logs\PHASE3_1_DETAIL.txt")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

zips = sorted(SRC_DIR.glob("VLA_DEBUG_20261207_09*.zip"))
if not zips:
    print(f"Khong tim thay VLA_DEBUG_20261207_09*.zip trong: {SRC_DIR}")
    sys.exit(1)

out = [f"Tong so ZIP moi: {len(zips)} (nguon: {SRC_DIR})\n"]

for zp in zips:
    out.append(f"==================== {zp.stem} ====================")
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        for m in names:
            if m.lower().endswith("console.txt"):
                lines = [l for l in zf.read(m).decode("utf-8", errors="replace").splitlines() if l.strip()]
                out.append(f"[console.txt] {len(lines)} dong | 12 dong cuoi:")
                out.extend("  " + l for l in lines[-12:])

        jsonls = sorted(m for m in names if m.lower().endswith(".jsonl") and "velocity_" in Path(m).name.lower())
        rows = None
        jname = None
        for m in reversed(jsonls):
            parsed = [json.loads(l) for l in zf.read(m).decode("utf-8", errors="replace").splitlines() if l.strip()]
            if any(r.get("event") == "session_start" for r in parsed):
                rows, jname = parsed, Path(m).name
                break

        if not rows:
            out.append("[jsonl] Khong tim thay")
            continue

        start = next((r for r in rows if r.get("event") == "session_start"), {})
        end = next((r for r in rows if r.get("event") == "session_end"), {})
        out.append(
            f"[jsonl: {jname}] build={start.get('pc_build')} | end={end.get('reason')} "
            f"| dur={end.get('duration_s')}s | stop_ok={end.get('stop_confirmed')} "
            f"| post_stop_nz={end.get('nonzero_cmds_after_stop')} | rollout={end.get('rollout_ratio')}"
        )
        out.append(f"  calib={start.get('calibration')} | geo={start.get('geometry')}")

        # Relay warnings (stall / wheel lag / turn bind)
        warns = [
            f"t={r.get('tick')} {r.get('line')}"
            for r in rows
            if r.get("event") == "relay"
            and any(k in str(r.get("line", "")) for k in ("STALL", "WHEEL_", "TURN_BIND", "HOLD", "LOST", "STOPPED"))
        ]
        if warns:
            out.append(f"  [relay_warns ({len(warns)})]:")
            out.extend("    " + w for w in warns[:20])

        # Timeline: lightnav_pred + stop_decision + transitions in safety_eval & control_tick
        out.append("  [timeline]:")
        last_key = None
        last_tick_printed = -999
        last_safe = {}
        for r in rows:
            ev = r.get("event")
            tk = r.get("tick")
            if ev == "lightnav_pred":
                wp0 = (r.get("waypoints_body") or [[]])[0]
                out.append(
                    f"    t={tk:4} PRED f={r.get('frame_seq')} stop={r.get('stop')} vis={r.get('visible')} "
                    f"apos={r.get('apos_id')} opos={r.get('opos_id')} wp0={wp0}"
                )
            elif ev == "stop_decision":
                out.append(f"    t={tk:4} STOP state={r.get('state')} reason={r.get('reason')} vis={r.get('visible')} opos={r.get('opos_id')}")
            elif ev == "safety_eval":
                last_safe = r
            elif ev == "control_tick":
                key = (r.get("active_layer"), r.get("mode"), last_safe.get("lightnav_safe"), last_safe.get("chosen_primitive"))
                if key != last_key or (tk - last_tick_printed >= 25):
                    last_key = key
                    last_tick_printed = tk
                    out.append(
                        f"    t={tk:4} TICK {r.get('active_layer')}/{r.get('mode')} cmd={r.get('cmd_sent')} "
                        f"pose={r.get('pose_odom')} | safe={last_safe.get('lightnav_safe')} "
                        f"clr={last_safe.get('min_clearance_m')} occ={last_safe.get('occupied_cells')} "
                        f"free={last_safe.get('free_ratio')} prim={last_safe.get('chosen_primitive')}"
                    )
    out.append("")

OUT_PATH.write_text("\n".join(out), encoding="utf-8")
print("XONG! Gui file nay len chat:", OUT_PATH)