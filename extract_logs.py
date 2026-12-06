"""Auto-extract .jsonl and console.txt from VLA_DEBUG_*.zip into D:\\VLA_Thesis\\logs."""
import json
import sys
import zipfile
from pathlib import Path

SRC_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path.home() / "Downloads")
OUT_DIR = Path(r"D:\VLA_Thesis\logs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

zips = sorted(SRC_DIR.glob("VLA_DEBUG_*.zip"))
if not zips:
    print(f"Khong tim thay file VLA_DEBUG_*.zip trong: {SRC_DIR}")
    sys.exit(1)

summary_lines = [f"Tong so ZIP: {len(zips)} (nguon: {SRC_DIR})\n"]

for zp in zips:
    tag = zp.stem
    summary_lines.append(f"================ {tag} ================")
    with zipfile.ZipFile(zp) as zf:
        for member in zf.namelist():
            low = member.lower()
            if not (low.endswith(".jsonl") or low.endswith("console.txt")):
                continue
            out_name = f"{tag}__{Path(member).name}"
            data = zf.read(member)
            (OUT_DIR / out_name).write_bytes(data)

            text = data.decode("utf-8", errors="replace")
            if low.endswith("console.txt"):
                lines = [l for l in text.splitlines() if l.strip()]
                summary_lines.append(f"[console.txt] {len(lines)} dong | 8 dong cuoi:")
                for l in lines[-8:]:
                    summary_lines.append(f"  {l}")
            elif low.endswith(".jsonl"):
                rows = [json.loads(l) for l in text.splitlines() if l.strip()]
                start = next((r for r in rows if r.get("event") == "session_start"), {})
                end = next((r for r in rows if r.get("event") == "session_end"), {})
                preds = [r for r in rows if r.get("event") == "lightnav_pred"]
                ticks = [r for r in rows if r.get("event") == "control_tick"]
                stops = [r for r in rows if r.get("event") == "stop_decision"]
                relays = [
                    r.get("line", "")
                    for r in rows
                    if r.get("event") == "relay"
                    and any(k in str(r.get("line", "")) for k in ("TURN_BIND", "TERRAIN", "HOLD", "LOST", "STALL", "STOP", "ERROR"))
                ]
                apos_set = sorted({p.get("apos_id") for p in preds if p.get("apos_id") is not None})
                vis_set = sorted({p.get("visible") for p in preds if p.get("visible") is not None})
                modes = sorted({t.get("mode") for t in ticks})
                summary_lines.append(
                    f"[jsonl] build={start.get('pc_build')} | end={end.get('reason')} "
                    f"| stop_ok={end.get('stop_confirmed')} | dur={end.get('duration_s')}s "
                    f"| post_stop_nz={end.get('nonzero_cmds_after_stop')}"
                )
                summary_lines.append(
                    f"  preds={len(preds)} | ticks={len(ticks)} | stops={len(stops)} "
                    f"| apos={apos_set} | visible={vis_set} | modes={modes}"
                )
                if relays:
                    summary_lines.append(f"  relays_warn={relays[:8]}")
                if preds:
                    summary_lines.append("  3 pred dau / 3 pred cuoi:")
                    sample = preds[:3] + (preds[-3:] if len(preds) > 3 else [])
                    for p in sample:
                        summary_lines.append(
                            f"    f={p.get('frame_seq')} stop={p.get('stop')} vis={p.get('visible')} "
                            f"apos={p.get('apos_id')} opos={p.get('opos_id')} wps={p.get('waypoints_body', [])[:2]}"
                        )
                if ticks:
                    max_cmd = [max(abs(t["cmd_sent"][i]) for t in ticks) for i in range(3)]
                    summary_lines.append(
                        f"  max_abs_cmd={max_cmd} | final_pose={ticks[-1].get('pose_odom')}"
                    )
    summary_lines.append("")

summary_path = OUT_DIR / "SUMMARY_FOR_REVIEW.txt"
summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
print(f"XONG! Da trich xuat vao: {OUT_DIR}")
print(f"File tom tat gui len chat: {summary_path}")