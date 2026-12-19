import sys
import os
import glob
import re
import json
import math
import zipfile
from collections import Counter

DEFAULT_SRC_DIR = r"D:\VLA-PROJECT\logs"
DEFAULT_OUT_DIR = r"D:\VLA_Thesis\logs"


def main():
    if len(sys.argv) < 2:
        print("Usage: python export_vla_logs.py <TEN_DOT> [pattern] [src_dir]")
        print('Example: python export_vla_logs.py DEMO_20261219 "VLA_DEBUG_20261219_*.zip"')
        sys.exit(1)

    tag = sys.argv[1]
    pattern = sys.argv[2] if len(sys.argv) >= 3 else "VLA_DEBUG_*.zip"
    src_dir = sys.argv[3] if len(sys.argv) >= 4 else DEFAULT_SRC_DIR
    out_dir = DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    zips = sorted(glob.glob(os.path.join(src_dir, pattern)))
    if not zips:
        print(f"Khong tim thay file khop '{pattern}' trong: {src_dir}")
        sys.exit(1)

    sum_lines = [f"{tag} summary"]
    det_lines = [f"{tag} detail"]

    for zp in zips:
        zname = os.path.basename(zp)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            console = (
                zf.read("web_run/console.txt").decode("utf-8", errors="replace")
                if "web_run/console.txt" in names
                else ""
            )

            # Match exact active velocity log from console.txt (fallback: newest)
            m = re.search(r"VELOCITY_LOG,([^\r\n]+)", console)
            active = None
            if m:
                vbase = os.path.basename(m.group(1).strip().replace("\\", "/"))
                active = next((n for n in names if n.endswith(vbase)), None)
            if not active:
                vels = sorted(
                    n for n in names
                    if n.startswith("pc_logs/velocity_") and n.endswith(".jsonl")
                )
                active = vels[-1] if vels else None
            if not active:
                print(f"[SKIP] Khong co velocity jsonl trong {zname}")
                continue

            recs = [
                json.loads(line)
                for line in zf.read(active).decode("utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            ats = [r["at"] for r in recs if "at" in r]
            t0, t1 = (min(ats), max(ats)) if ats else (0.0, 0.0)
            dur = t1 - t0

            start_rec = next((r for r in recs if r.get("event") == "session_start"), {})
            end_rec = next((r for r in recs if r.get("event") == "session_end"), {})
            build = start_rec.get("hub_build") or start_rec.get("build") or "UNKNOWN"
            ident = start_rec.get("identity", [])

            cticks = [r for r in recs if r.get("event") == "control_tick"]
            lns = [r for r in recs if r.get("event") == "lightnav_pred"]
            ses = [r for r in recs if r.get("event") == "safety_eval"]
            relays = [r for r in recs if r.get("event") == "relay"]

            poses = [
                r["pose_odom"]
                for r in cticks
                if isinstance(r.get("pose_odom"), list) and len(r["pose_odom"]) >= 2
            ]
            path = sum(
                math.hypot(poses[i][0] - poses[i - 1][0], poses[i][1] - poses[i - 1][1])
                for i in range(1, len(poses))
            )
            modes = dict(Counter(r.get("mode") for r in cticks if r.get("mode")))
            prims = dict(
                Counter(
                    r.get("chosen_primitive")
                    for r in ses
                    if r.get("rollout_active") and r.get("chosen_primitive")
                )
            )
            vis = dict(Counter(r.get("visible") for r in lns))
            stops = sum(1 for r in lns if r.get("stop") is True)
            wlag = sum(1 for r in relays if "WHEEL_LAG_LIMIT" in r.get("line", ""))
            key_relays = [
                r["line"]
                for r in relays
                if any(
                    k in r.get("line", "")
                    for k in ("TURN_BIND", "TERRAIN_AXIS", "STALL_", "STOPPED,")
                )
            ]

            sum_lines += [
                "=" * 72,
                zname,
                f"build={build} dur={dur:.2f}s ticks={len(cticks)} path={path:.3f}m",
                f"identity={ident}",
                f"end={end_rec.get('reason')} stop_ok={end_rec.get('stop_confirmed')} nz={end_rec.get('nonzero_cmds_after_stop')}",
                f"modes={modes}",
                f"prims={prims}",
                f"vis={vis} ln={len(lns)} stop={stops} wlag={wlag}",
                f"relays={key_relays}",
            ]

            key_events = (
                "stop_decision",
                "motion_stall_watchdog",
                "terrain_exit_retry",
                "terrain_exit_timeout",
                "explore_phase_change",
                "session_end",
            )
            for r in recs:
                if r.get("event") in key_events:
                    sum_lines.append(
                        f"EVT: t+{r['at']-t0:6.2f}s tk={r.get('tick')} "
                        f"{r['event'].upper()} {json.dumps(r, ensure_ascii=False)}"
                    )

            det_lines += [
                "=" * 72,
                f"FILE: {zname} | build={build} | id={ident}",
            ]
            last_mode = None
            for r in recs:
                ev = r.get("event")
                dt = r.get("at", t0) - t0
                tk = r.get("tick")
                if ev == "lightnav_pred":
                    det_lines.append(
                        f"t+{dt:6.2f}s tk={tk} LN vis={r.get('visible')} "
                        f"stop={r.get('stop')} pred_ms={round(r.get('predict_ms', 0), 1)}"
                    )
                elif ev == "control_tick" and r.get("mode") != last_mode:
                    last_mode = r.get("mode")
                    det_lines.append(
                        f"t+{dt:6.2f}s tk={tk} MODE {r.get('active_layer')}/{last_mode} "
                        f"cmd={r.get('cmd_sent')} pose={r.get('pose_odom')}"
                    )
                elif ev == "safety_eval" and (
                    r.get("lightnav_safe") is False or r.get("rollout_active")
                ):
                    det_lines.append(
                        f"t+{dt:6.2f}s tk={tk} SE safe={r.get('lightnav_safe')} "
                        f"prim={r.get('chosen_primitive')} clr={r.get('min_clearance_m')} "
                        f"occ={r.get('occupied_cells')} mem={r.get('memory_cells')}"
                    )
                elif ev == "relay" and any(
                    k in r.get("line", "")
                    for k in ("TURN_BIND", "TERRAIN", "STALL", "WHEEL_DRIVE", "STOPPED")
                ):
                    det_lines.append(f"t+{dt:6.2f}s tk={tk} RELAY {r.get('line')}")
                elif ev in key_events:
                    det_lines.append(
                        f"t+{dt:6.2f}s tk={tk} {ev.upper()} {json.dumps(r, ensure_ascii=False)}"
                    )

    sum_path = os.path.join(out_dir, f"{tag}_SUMMARY.txt")
    det_path = os.path.join(out_dir, f"{tag}_DETAIL.txt")
    with open(sum_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sum_lines) + "\n")
    with open(det_path, "w", encoding="utf-8") as f:
        f.write("\n".join(det_lines) + "\n")

    print(f"Da xuat xong ({len(zips)} file ZIP):")
    print(" ", sum_path)
    print(" ", det_path)


if __name__ == "__main__":
    main()