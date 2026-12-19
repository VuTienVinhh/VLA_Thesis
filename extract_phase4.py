import glob, json, os, re, zipfile

LOG_DIR = r"D:\VLA-PROJECT\logs"
OUT_FILE = r"D:\VLA_Thesis\PHASE4_DETAIL.txt"

zips = sorted(glob.glob(os.path.join(LOG_DIR, "VLA_DEBUG_20261207_11*.zip")))
print(f"Found {len(zips)} zip files")

with open(OUT_FILE, "w", encoding="utf-8") as out:
    for zp in zips:
        name = os.path.basename(zp)
        out.write("=" * 90 + f"\nZIP: {name}\n" + "=" * 90 + "\n")
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            jsonl_files = sorted([n for n in names if n.endswith(".jsonl")])
            console_files = [n for n in names if n.endswith("console.txt")]

            target_jsonl_base = None
            if console_files:
                lines = zf.read(console_files[0]).decode("utf-8", "replace").splitlines()
                for l in lines:
                    m = re.search(r"VELOCITY_LOG,.*?([^\\/]+\.jsonl)", l)
                    if m:
                        target_jsonl_base = m.group(1)
                key_lines = [
                    l for l in lines
                    if any(k in l for k in [
                        "VELOCITY_LOG", "VLA_DEV", "AI_STOP", "STALL", "BLOCKED",
                        "SEARCH", "TIMEOUT", "ERROR", "WARN", "FINISHED", "MOTION_MODE"
                    ])
                ]
                out.write("--- CONSOLE ---\n")
                for l in key_lines[-25:]:
                    out.write("  " + l + "\n")

            chosen_jsonl = None
            if target_jsonl_base:
                chosen_jsonl = next((n for n in jsonl_files if n.endswith(target_jsonl_base)), None)
            if not chosen_jsonl and jsonl_files:
                chosen_jsonl = jsonl_files[-1]

            if not chosen_jsonl:
                out.write("  [NO JSONL]\n\n")
                continue

            out.write(f"JSONL: {chosen_jsonl}\n")
            events = []
            for raw in zf.read(chosen_jsonl).decode("utf-8", "replace").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    events.append(json.loads(raw))
                except Exception:
                    pass

            if not events:
                out.write("  [EMPTY JSONL]\n\n")
                continue

            t0 = events[0].get("at", 0.0)
            ev_counts = {}
            for e in events:
                ev = e.get("event", "?")
                ev_counts[ev] = ev_counts.get(ev, 0) + 1
            out.write(f"EVENTS: {ev_counts}\n")

            ss = next((e for e in events if e.get("event") == "session_start"), {})
            se = next((e for e in reversed(events) if e.get("event") == "session_end"), {})
            out.write(f"START: {json.dumps({k: v for k, v in ss.items() if k not in ('at','tick','event','geometry')}, ensure_ascii=False)}\n")
            out.write(f"END  : {json.dumps({k: v for k, v in se.items() if k not in ('at','tick','event')}, ensure_ascii=False)}\n")

            # Stats for safety_eval
            safes = [e for e in events if e.get("event") == "safety_eval"]
            if safes:
                acts = {}
                prims = {}
                mems = [e["memory_cells"] for e in safes if e.get("memory_cells") is not None]
                clrs = [e["min_clearance_m"] for e in safes if e.get("min_clearance_m") is not None]
                for e in safes:
                    a = e.get("safety_action") or e.get("action") or e.get("mode") or e.get("reason") or "?"
                    acts[a] = acts.get(a, 0) + 1
                    p = e.get("chosen_primitive") or e.get("primitive")
                    if p:
                        prims[p] = prims.get(p, 0) + 1
                out.write(f"SAFE_ACTS ({len(safes)}): {acts}\n")
                if prims:
                    out.write(f"PRIMITIVES: {prims}\n")
                if mems:
                    out.write(f"MEMORY_CELLS: min={min(mems)} max={max(mems)} avg={sum(mems)/len(mems):.1f}\n")
                if clrs:
                    out.write(f"MIN_CLEARANCE_M: min={min(clrs):.3f} max={max(clrs):.3f}\n")

            out.write("--- TIMELINE ---\n")
            last_safe_t = -999.0
            last_safe_sig = None
            last_cmd_t = -999.0
            for e in events:
                ev = e.get("event", "")
                t = e.get("at", t0) - t0
                body = {k: v for k, v in e.items() if k not in ("at", "tick", "event")}
                if ev == "safety_eval":
                    sig = (
                        body.get("safety_action") or body.get("action") or body.get("mode"),
                        body.get("chosen_primitive") or body.get("primitive"),
                        body.get("reason"),
                        body.get("stale"),
                        body.get("blocked"),
                    )
                    if sig != last_safe_sig or (t - last_safe_t) >= 0.6:
                        out.write(f"t={t:6.2f} [SAFE] {json.dumps(body, ensure_ascii=False)}\n")
                        last_safe_t = t
                        last_safe_sig = sig
                elif ev in ("prediction", "model_pred", "model_prediction", "vla_pred"):
                    out.write(f"t={t:6.2f} [PRED] {json.dumps(body, ensure_ascii=False)}\n")
                elif ev in ("cmd", "control_cmd", "cmd_sent"):
                    if (t - last_cmd_t) >= 0.6:
                        out.write(f"t={t:6.2f} [CMD ] {json.dumps(body, ensure_ascii=False)}\n")
                        last_cmd_t = t
                elif ev == "relay":
                    line = str(body.get("line", ""))
                    if any(k in line for k in ("STALL", "STOPPED", "BIND", "ERR", "WARN")):
                        out.write(f"t={t:6.2f} [HUB ] {line}\n")
                elif ev not in ("session_start", "session_end", "odom", "pose"):
                    out.write(f"t={t:6.2f} [{ev}] {json.dumps(body, ensure_ascii=False)}\n")
        out.write("\n")

print(f"Done -> {OUT_FILE} ({os.path.getsize(OUT_FILE)/1024:.1f} KB)")