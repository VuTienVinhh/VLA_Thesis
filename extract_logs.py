"""Auto-extract latest .jsonl and console.txt from VLA_DEBUG_*.zip (Phase 3 summary)."""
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

summary = [f"Tong so ZIP: {len(zips)} (nguon: {SRC_DIR})\n"]

for zp in zips:
    tag = zp.stem
    summary.append(f"================ {tag} ================")
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        # 1. console.txt
        for m in names:
            if m.lower().endswith("console.txt"):
                data = zf.read(m)
                (OUT_DIR / f"{tag}__console.txt").write_bytes(data)
                lines = [l for l in data.decode("utf-8", errors="replace").splitlines() if l.strip()]
                summary.append(f"[console.txt] {len(lines)} dong | 6 dong cuoi:")
                for l in lines[-6:]:
                    summary.append(f"  {l}")

        # 2. Chi lay file velocity_*.jsonl moi nhat (co session_start)
        jsonls = sorted(m for m in names if m.lower().endswith(".jsonl") and "velocity_" in Path(m).name.lower())
        latest_rows = None
        latest_name = None
        for m in reversed(jsonls):
            raw = zf.read(m)
            text = raw.decode("utf-8", errors="replace")
            rows = [json.loads(l) for l in text.splitlines() if l.strip()]
            if any(r.get("event") == "session_start" for r in rows):
                latest_rows = rows
                latest_name = Path(m).name
                (OUT_DIR / f"{tag}__{latest_name}").write_bytes(raw)
                break

        if not latest_rows:
            summary.append("[jsonl] Khong tim thay file velocity_*.jsonl hop le")
        else:
            start = next((r for r in latest_rows if r.get("event") == "session_start"), {})
            end = next((r for r in latest_rows if r.get("event") == "session_end"), {})
            preds = [r for r in latest_rows if r.get("event") == "lightnav_pred"]
            ticks = [r for r in latest_rows if r.get("event") == "control_tick"]
            safes = [r for r in latest_rows if r.get("event") == "safety_eval"]
            modes = sorted({t.get("mode") for t in ticks})
            summary.append(
                f"[jsonl: {latest_name}] build={start.get('pc_build')} | end={end.get('reason')} "
                f"| stop_ok={end.get('stop_confirmed')} | dur={end.get('duration_s')}s "
                f"| post_stop_nz={end.get('nonzero_cmds_after_stop')} | rollout_ratio={end.get('rollout_ratio')}"
            )
            summary.append(f"  geometry={start.get('geometry')} | calib={start.get('calibration')}")
            summary.append(f"  preds={len(preds)} | ticks={len(ticks)} | modes={modes}")
            if safes:
                occ = [s.get("occupied_cells", 0) for s in safes]
                clrs = [s.get("min_clearance_m") for s in safes if s.get("min_clearance_m") is not None]
                fr = [s.get("free_ratio") for s in safes if s.get("free_ratio") is not None]
                prims = sorted({str(s.get("chosen_primitive")) for s in safes if s.get("chosen_primitive")})
                summary.append(
                    f"  safety_eval({len(safes)}): safe_true={sum(1 for s in safes if s.get('lightnav_safe'))} "
                    f"| occ_cells(min/max)={min(occ)}/{max(occ)} "
                    f"| min_clr={round(min(clrs),3) if clrs else None}..{round(max(clrs),3) if clrs else None} "
                    f"| free_ratio={round(min(fr),2) if fr else None}..{round(max(fr),2) if fr else None} "
                    f"| prims={prims[:5]}"
                )
                for s in safes[:3]:
                    summary.append(f"    safe_sample: {s}")
            if ticks:
                max_cmd = [max(abs(t["cmd_sent"][i]) for t in ticks) for i in range(3)]
                summary.append(f"  max_abs_cmd={max_cmd} | final_pose={ticks[-1].get('pose_odom')}")
    summary.append("")

out = OUT_DIR / "SUMMARY_FOR_REVIEW.txt"
out.write_text("\n".join(summary), encoding="utf-8")
print("XONG! File gui len chat:", out)