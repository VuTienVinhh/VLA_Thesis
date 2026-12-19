"""Regenerate clean, slide-ready, hash-free figures for CO4041 report revision."""
import csv
import math
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

FIG_DIR = Path(r"D:\VLA_Thesis\report_workspace\report_src\figures")
LOG_DIR = Path(r"D:\VLA_Thesis\logs")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "axes.edgecolor": "#1e293b",
    "axes.linewidth": 0.9,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.75,
})

MODE_COLORS = {
    "FOLLOW": "#2563eb",
    "FOLLOW_SLOWDOWN": "#60a5fa",
    "LOCAL_AVOID": "#f59e0b",
    "SEARCH_SPIN": "#9333ea",
    "EXPLORE_ALIGN": "#ec4899",
    "EXPLORE_MOVE": "#a855f7",
    "TERRAIN_EXIT": "#ef4444",
    "TERRAIN_ARM": "#dc2626",
    "WAIT": "#94a3b8",
    "LOCAL_BLOCKED": "#64748b",
    "AI_STOP_CHECK": "#10b981",
    "AI_STOP": "#059669",
}


def gen_fig4_prompt_ablation():
    """Figure 5.5: X-axis strictly 0-100%, Y-axis labels T1-T5 matching Table 5.4."""
    labels = [
        "T1: Short Prompt\n(Rice Cooker)",
        "T2: Short Prompt\n(Same-Class Occl.)",
        "T3: Multi-Clause Prompt\n(Mid-Path Occl.)",
        "T4: Relational Prompt\n(Same-Class Occl.)",
        "T5: Complex Multi-Clause\n(Same-Class Occl.)",
    ]
    values = [36.7, 90.0, 29.4, 23.6, 1.3]
    colors = ["#059669", "#f59e0b", "#ea580c", "#ef4444", "#b91c1c"]
    notes = [
        "36.7%\nReached True Target (AI_STOP)",
        "90.0% — Early Stop on Brown Chair (0.52 m)",
        "29.4%\nTerrain Lock Timeout",
        "23.6%\nPassed Obstacle -> Visibility Collapsed",
        "1.3%\nSevere Visibility Collapse (USER_STOP)",
    ]

    fig, ax = plt.subplots(figsize=(10.6, 4.9), dpi=220)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.58, color=colors, edgecolor="none", zorder=3)

    for yi, val, note in zip(y, values, notes):
        if val >= 70.0:
            ax.text(
                val - 2.0, yi, note,
                va="center", ha="right",
                fontsize=9.2, fontweight="bold", color="#0f172a", zorder=4,
            )
        else:
            ax.text(
                val + 1.8, yi, note,
                va="center", ha="left",
                fontsize=8.9, fontweight="bold", color="#0f172a", zorder=4,
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color="#1e293b")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("LightNav-0 Target Visibility Rate (%)", fontsize=10.5)
    ax.set_title("Prompt Sensitivity & Same-Class Occlusion Ablation (Ablation T1–T5)", pad=12)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIG_DIR / "fig4_prompt_ablation.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)


def gen_fig9_indoor_vs_outdoor():
    """Figure 5.11: Remove 'Reliability' from (a) title; remove inset box from (b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Subplot (a)
    metrics = ["AI_STOP\nSuccess Rate", "Mean Target\nVisibility", "Mean P2\nRollout Ratio"]
    indoor_vals = [100.0, 79.6, 30.1]
    outdoor_vals = [100.0, 76.8, 4.0]
    x = np.arange(len(metrics))
    w = 0.34

    b1 = ax1.bar(x - w / 2, indoor_vals, w, label="Indoor Final Acceptance (n=3)", color="#2563eb", zorder=3)
    b2 = ax1.bar(x + w / 2, outdoor_vals, w, label="Outdoor Concrete Zero-Shot (n=4)", color="#059669", zorder=3)
    for bars, col in [(b1, "#1d4ed8"), (b2, "#047857")]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.4, fontweight="bold", color="#1e293b")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)", fontsize=10.2)
    ax1.set_title("(a) Completion, Visibility & Rollout Engagement", pad=10)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Subplot (b) — clean, NO inset box
    domains = ["Indoor Acceptance\n(n=3)", "Outdoor Zero-Shot\n(n=4)"]
    lat_vals = [819.8, 747.0]
    bars = ax2.bar(domains, lat_vals, width=0.52, color=["#2563eb", "#059669"], zorder=3)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 18, f"{h:.1f} ms",
                 ha="center", va="bottom", fontsize=9.4, fontweight="bold", color="#0f172a")

    ax2.set_ylim(0, 1020)
    ax2.set_ylabel("Mean LightNav-0 Latency (ms)", fontsize=10.2)
    ax2.set_title("(b) Mean LightNav-0 Inference Latency", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.tick_params(axis="x", labelsize=9.3)

    plt.tight_layout(w_pad=2.5)
    out = FIG_DIR / "fig9_indoor_vs_outdoor.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)


def load_trajectories(csv_path: Path):
    data = defaultdict(list)
    with open(csv_path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            data[row["scenario"]].append({
                "t": float(row["t_rel_s"]),
                "x": float(row["x_m"]),
                "y": float(row["y_m"]),
                "yaw": float(row["yaw_rad"]),
                "mode": row["mode"].strip(),
            })
    return data


def plot_mode_colored_traj(ax, pts, title, show_modes):
    if not pts:
        ax.set_title(title)
        return
    for i in range(len(pts) - 1):
        m = pts[i + 1]["mode"]
        c = MODE_COLORS.get(m, "#64748b")
        ax.plot([pts[i]["x"], pts[i + 1]["x"]], [pts[i]["y"], pts[i + 1]["y"]],
                color=c, linewidth=2.6, solid_capstyle="round", zorder=3)
    ax.scatter([pts[0]["x"]], [pts[0]["y"]], color="#0f172a", s=58, zorder=5)
    ax.scatter([pts[-1]["x"]], [pts[-1]["y"]], marker="*", color="#10b981", edgecolor="#064e3b",
               linewidth=0.7, s=165, zorder=6)

    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    xr = max(max(xs) - min(xs), 0.3)
    yr = max(max(ys) - min(ys), 0.35)
    ax.set_xlim(min(xs) - 0.06 * xr, max(xs) + 0.08 * xr)
    ax.set_ylim(min(ys) - 0.25 * yr, max(ys) + 0.25 * yr)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Odometry X (m)", fontsize=9.2)
    ax.set_ylabel("Odometry Y (m)", fontsize=9.2)
    ax.grid(True, zorder=0)


def gen_fig7_outdoor_trajectories():
    """Figure 5.8: Remove hash IDs from all 4 subplot titles."""
    data = load_trajectories(LOG_DIR / "OUTDOOR_TRAJECTORIES.csv")
    specs = [
        ("Outdoor_Direct_BlueChair", "Case O1: Direct Blue Chair\n13.8s | 1.32m | 100% vis | AI_STOP"),
        ("Outdoor_1Obs_BlueChair", "Case O2: 1 Obstacle -> Blue Chair\n19.0s | 1.30m | 50% vis | AI_STOP"),
        ("Outdoor_2Obs_BlueChair", "Case O3: 2 Obstacles -> Blue Chair\n35.9s | 3.00m | 80% vis | AI_STOP"),
        ("Outdoor_2Obs_BrownChair", "Case O4: 2 Obstacles -> Brown Chair\n24.6s | 2.03m | 77% vis | 14.8% rollout"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.4), dpi=220)
    for ax, (key, title) in zip(axes.flat, specs):
        plot_mode_colored_traj(ax, data[key], title, None)

    handles = [
        plt.Line2D([0], [0], color=MODE_COLORS["FOLLOW"], lw=2.8, label="FOLLOW"),
        plt.Line2D([0], [0], color=MODE_COLORS["FOLLOW_SLOWDOWN"], lw=2.8, label="FOLLOW_SLOWDOWN"),
        plt.Line2D([0], [0], color=MODE_COLORS["LOCAL_AVOID"], lw=2.8, label="LOCAL_AVOID"),
        plt.Line2D([0], [0], color=MODE_COLORS["SEARCH_SPIN"], lw=2.8, label="SEARCH_SPIN"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0f172a", markersize=7.5, label="Start"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#10b981", markeredgecolor="#064e3b", markersize=11.5, label="AI_STOP"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", fontsize=8.8, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = FIG_DIR / "fig7_outdoor_trajectories.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)


def gen_fig2_final_trajectories():
    """Figure 5.2: Remove hash IDs from all 3 subplot titles."""
    data = load_trajectories(LOG_DIR / "PHASE7_TRAJECTORIES.csv")
    print("PHASE7 scenarios:", list(data.keys()))
    keys = list(data.keys())
    specs = [
        (keys[0], "Case 1: Direct Target\n16.5 s | 1.34 m | 100% visible"),
        (keys[1], "Case 2: Obstacle Avoidance\n37.5 s | 2.44 m | 64.7% local rollout"),
        (keys[2], "Case 3: Hidden Target Search\n86.4 s | 3.79 m | 2/2 TURN_BIND cleared"),
    ]
    # Match explicitly if names differ
    for k in keys:
        kl = k.lower()
        if "direct" in kl:
            specs[0] = (k, "Case 1: Direct Target\n16.5 s | 1.34 m | 100% visible")
        elif "obs" in kl or "avoid" in kl:
            specs[1] = (k, "Case 2: Obstacle Avoidance\n37.5 s | 2.44 m | 64.7% local rollout")
        elif "hid" in kl or "search" in kl:
            specs[2] = (k, "Case 3: Hidden Target Search\n86.4 s | 3.79 m | 2/2 TURN_BIND cleared")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.35), dpi=220)
    for ax, (key, title) in zip(axes, specs):
        plot_mode_colored_traj(ax, data[key], title, None)

    handles = [
        plt.Line2D([0], [0], color=MODE_COLORS["FOLLOW"], lw=2.8, label="FOLLOW"),
        plt.Line2D([0], [0], color=MODE_COLORS["FOLLOW_SLOWDOWN"], lw=2.8, label="FOLLOW_SLOWDOWN"),
        plt.Line2D([0], [0], color=MODE_COLORS["LOCAL_AVOID"], lw=2.8, label="LOCAL_AVOID"),
        plt.Line2D([0], [0], color=MODE_COLORS["SEARCH_SPIN"], lw=2.8, label="SEARCH_SPIN"),
        plt.Line2D([0], [0], color=MODE_COLORS["EXPLORE_ALIGN"], lw=2.8, label="EXPLORE_ALIGN"),
        plt.Line2D([0], [0], color=MODE_COLORS["TERRAIN_EXIT"], lw=2.8, label="TERRAIN_EXIT"),
        plt.Line2D([0], [0], color=MODE_COLORS["WAIT"], lw=2.8, label="WAIT"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0f172a", markersize=7, label="Start"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#10b981", markeredgecolor="#064e3b", markersize=11, label="AI_STOP"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", fontsize=8.4, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.13, 1, 1])
    out = FIG_DIR / "fig2_final_trajectories.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)


def gen_fig5_heading_and_speed():
    """Figure 5.4: Remove hash IDs from Case 2 & Case 3 subplot titles."""
    data = load_trajectories(LOG_DIR / "PHASE7_TRAJECTORIES.csv")
    c2_key = next(k for k in data if "obs" in k.lower() or "avoid" in k.lower())
    c3_key = next(k for k in data if "hid" in k.lower() or "search" in k.lower())

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 5.7), dpi=220, sharex="col")
    band_colors = {
        "FOLLOW": "#bfdbfe",
        "FOLLOW_SLOWDOWN": "#dbeafe",
        "LOCAL_AVOID": "#fed7aa",
        "SEARCH_SPIN": "#e9d5ff",
        "EXPLORE_ALIGN": "#fbcfe8",
        "TERRAIN_EXIT": "#fecaca",
        "WAIT": "#e2e8f0",
    }

    for col, (key, title) in enumerate([(c2_key, "Case 2: Obstacle Avoidance"), (c3_key, "Case 3: Hidden Target Search")]):
        pts = data[key]
        ts = np.array([p["t"] for p in pts])
        xs = np.array([p["x"] for p in pts])
        ys = np.array([p["y"] for p in pts])
        yaws = np.unwrap(np.array([p["yaw"] for p in pts])) * 180.0 / math.pi
        modes = [p["mode"] for p in pts]

        dt = np.diff(ts)
        dt = np.where(dt > 1e-4, dt, 1e-4)
        speed = np.concatenate([[0.0], np.hypot(np.diff(xs), np.diff(ys)) / dt * 1000.0])

        ax_s, ax_y = axes[0, col], axes[1, col]
        # Shade contiguous mode intervals
        start = 0
        for i in range(1, len(modes) + 1):
            if i == len(modes) or modes[i] != modes[start]:
                col_bg = band_colors.get(modes[start], "#e2e8f0")
                ax_s.axvspan(ts[start], ts[min(i, len(ts) - 1)], color=col_bg, alpha=0.65, lw=0, zorder=0)
                ax_y.axvspan(ts[start], ts[min(i, len(ts) - 1)], color=col_bg, alpha=0.65, lw=0, zorder=0)
                start = i

        ax_s.plot(ts, speed, color="#1e3a8a", lw=1.6, zorder=3)
        ax_s.axhline(120, color="#dc2626", ls=":", lw=1.2, zorder=2)
        ax_s.set_ylim(0, 155)
        ax_s.set_ylabel("Linear Speed (mm/s)", fontsize=9.5)
        ax_s.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
        ax_s.grid(True, zorder=1)

        ax_y.plot(ts, yaws, color="#0f766e", lw=1.7, zorder=3)
        ax_y.set_ylabel("Heading Yaw (deg)", fontsize=9.5)
        ax_y.set_xlabel("Elapsed Time (s)", fontsize=9.5)
        ax_y.grid(True, zorder=1)

    legend_items = [
        ("FOLLOW", "FOLLOW"),
        ("LOCAL_AVOID", "LOCAL_AVOID"),
        ("SEARCH_SPIN", "SEARCH_SPIN"),
        ("EXPLORE_ALIGN", "EXPLORE_ALIGN"),
        ("TERRAIN_EXIT", "TERRAIN_EXIT"),
        ("WAIT", "WAIT"),
    ]
    patches = [mpatches.Patch(color=band_colors[k], label=lbl, alpha=0.85) for k, lbl in legend_items]
    fig.legend(handles=patches, loc="lower center", ncol=6, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", fontsize=8.6, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    out = FIG_DIR / "fig5_heading_and_speed.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    gen_fig4_prompt_ablation()
    gen_fig9_indoor_vs_outdoor()
    gen_fig7_outdoor_trajectories()
    gen_fig2_final_trajectories()
    gen_fig5_heading_and_speed()
