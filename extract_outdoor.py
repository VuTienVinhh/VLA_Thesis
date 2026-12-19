import csv, glob, json, math, os, zipfile
from collections import Counter

LOG_DIR = r"D:\VLA-PROJECT\logs"
OUT_DIR = r"D:\VLA_Thesis\logs"
TARGETS = {
    "1e3b76": "Outdoor_Direct_BlueChair",
    "31a7f3": "Outdoor_1Obs_BlueChair",
    "455982": "Outdoor_2Obs_BlueChair",
    "4c5611": "Outdoor_2Obs_BrownChair",
}

found = {}
for p in glob.glob(os.path.join(LOG_DIR, "**", "VLA_DEBUG_*.zip"), recursive=True):
    bn = os.path.basename(p)
    for tid in TARGETS:
        if tid in bn and tid not in found:
            found[tid] = p

summary_lines, traj_rows = [], []

for tid, label in TARGETS.items():
    zpath = found.get(tid)
    if not zpath:
        summary_lines.append(f"[MISSING] {tid} ({label})")
        continue

    with zipfile.ZipFile(zpath) as zf:
        vel_files = sorted(n for n in zf.namelist() if "velocity_" in n.lower() and n.endswith(".jsonl"))
        if not vel_files:
            summary_lines.append(f"[NO VELOCITY JSONL] {os.path.basename(zpath)}")
            continue
        newest = vel_files[-1]
        recs = []
        for line in zf.read(newest).decode("utf-8", "ignore").splitlines():
            if line.strip():
                try: recs.append(json.loads(line))
                except Exception: pass

    modes, prims = Counter(), Counter()
    dist, prev_xy, t0 = 0.0, None, None
    tbs = tcs = stalls = 0
    prompt = pc_build = hub_build = end_reason = ""
    preds, stop_decs, last_safety = [], [], []
    tick_idx = 0

    for r in recs:
        ev = str(r.get("event", ""))
        at = r.get("at")
        if at is not None and t0 is None:
            t0 = float(at)
        t_rel = (float(at) - t0) if (at is not None and t0 is not None) else 0.0

        if r.get("prompt") and not prompt:
            prompt = str(r["prompt"])
        if r.get("pc_build") and not pc_build:
            pc_build = str(r["pc_build"])
        if r.get("hub_build") and not hub_build:
            hub_build = str(r["hub_build"])
        if ev == "session_end":
            end_reason = str(r.get("reason", r.get("end_reason", end_reason)))

        if ev == "relay":
            ln = str(r.get("line", ""))
            if "TURN_BIND" in ln: tbs += 1
            if "TERRAIN_CLEAR" in ln: tcs += 1
            if "STALL" in ln: stalls += 1
            if "R17_" in ln and not hub_build:
                hub_build = ln.strip()[:40]

        if "predict_ms" in r:
            preds.append(r)

        if ev == "stop_decision":
            stop_decs.append(r)

        if ev == "safety_eval":
            last_safety.append(r)

        if "pose_odom" in r and "mode" in r:
            pose = r["pose_odom"]
            if isinstance(pose, list) and len(pose) >= 3:
                tick_idx += 1
                x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
                mode = str(r["mode"])
                modes[mode] += 1
                prim = str(r.get("primitive") or r.get("chosen_primitive") or "")
                if prim: prims[prim] += 1
                if prev_xy is not None:
                    dist += math.hypot(x - prev_xy[0], y - prev_xy[1])
                prev_xy = (x, y)
                traj_rows.append([label, os.path.basename(zpath), tick_idx, round(t_rel, 2), round(x, 4), round(y, 4), round(yaw, 4), mode])

    dur = traj_rows[-1][3] if tick_idx > 0 else 0.0
    vis_cnt = sum(1 for p in preds if p.get("visible"))
    lats = [float(p.get("predict_ms", 0) or 0) for p in preds if float(p.get("predict_ms", 0) or 0) > 0]
    avg_lat = sum(lats) / len(lats) if lats else 0.0
    rollout_pct = 100.0 * modes.get("LOCAL_AVOID", 0) / max(tick_idx, 1)

    summary_lines.append("=" * 72)
    summary_lines.append(f"CASE: {label} | ZIP: {os.path.basename(zpath)} | LOG: {os.path.basename(newest)}")
    summary_lines.append(f"Prompt: {prompt} | Build: {pc_build} / {hub_build}")
    summary_lines.append(f"Duration: {dur:.2f}s | Distance: {dist:.3f}m | Ticks: {tick_idx} | End: {end_reason}")
    summary_lines.append(f"Preds: {len(preds)} | Visible: {vis_cnt}/{len(preds)} ({100*vis_cnt/max(len(preds),1):.1f}%) | Avg Lat: {avg_lat:.1f}ms")
    summary_lines.append(f"Rollout: {rollout_pct:.1f}% | TB: {tbs} | TC: {tcs} | Stalls: {stalls}")
    summary_lines.append(f"Top Modes: {modes.most_common(6)}")
    summary_lines.append(f"Top Primitives: {prims.most_common(5)}")
    summary_lines.append("Last 5 Predictions:")
    for p in preds[-5:]:
        summary_lines.append(f"  t={p.get('tick')} vis={p.get('visible')} stop={p.get('stop')} lat={p.get('predict_ms')} keys={ {k: p.get(k) for k in ('goal_dist_m','traj_len_m','end_x','end_y','points_count') if k in p} }")
    summary_lines.append("Last 5 Stop Decisions:")
    for sd in stop_decs[-5:]:
        summary_lines.append(f"  t={sd.get('tick')} vis={sd.get('visible')} stop={sd.get('stop')} reason={sd.get('reason')} raw={ {k: v for k, v in sd.items() if k not in ('at','event')} }")
    if last_safety:
        summary_lines.append(f"Last Safety Eval: { {k: v for k, v in last_safety[-1].items() if k not in ('at','event')} }")

with open(os.path.join(OUT_DIR, "OUTDOOR_SUMMARY.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

with open(os.path.join(OUT_DIR, "OUTDOOR_TRAJECTORIES.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "zip_name", "tick", "t_rel_s", "x_m", "y_m", "yaw_rad", "mode"])
    w.writerows(traj_rows)

print(f"Done! Found {len(found)}/4 zips -> {OUT_DIR}\\OUTDOOR_SUMMARY.txt & OUTDOOR_TRAJECTORIES.csv")