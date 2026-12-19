# Research on Vision-Language-Action Control for Mobile Robot Navigation

> **CO4041 Engineering Project** — Office for International Study Programs (OISP), Ho Chi Minh City University of Technology (HCMUT), 2026  
> **Project ID:** `HK261-DAGD1-479` · **Major:** Computer Engineering · **Class:** CC09

## Overview

This repository contains the source code, automated test suite, experimental logs, and final engineering report for a real-world **Vision-Language-Action (VLA)** mobile robot navigation system built on the open-source **LightNav-0** model.

Unlike classical indoor navigation stacks (e.g., ROS 2 Nav2) that require a pre-built SLAM map, range sensors (LiDAR), and metric goal poses, this system navigates directly from a **monocular RGB camera stream** and **natural-language instructions** (English/Vietnamese text or speech) on a 4-wheel holonomic Mecanum robot.

### Team & Supervision

- **Supervisor:** Dr. Nguyễn Hòa Hưng
- **Students:**
  - Vũ Tiến Vinh (2353334)
  - Phạm Quốc Vương (2353346)
  - Nguyễn Viết Tấn Vương (2353345)

---

## System Architecture

The system is structured into four tiers using a **Single Command Arbitrator** design that pairs sub-hertz VLA planning with a deterministic 12.5 Hz local safety and tracking loop:

1. **Web & Bilingual Voice Console (`src/vla_web_oneclick/control_web.py`, `voice_normalizer.py`)**
   - Self-contained Dark Obsidian web console served to the PC and LAN smartphones over self-signed HTTPS with offline QR pairing.
   - Supports bilingual (Vietnamese/English) text and speech input normalized into clean LightNav-0 instructions.

2. **Dual-Rate PC Host (`src/vla_web_oneclick/pc/`)**
   - **High-level VLA Planner (~1.2 Hz):** `lightnav_client.py` interfaces with the LightNav-0 server to obtain action waypoint chunks (`H = 1..10`) and stop signals.
   - **Low-level Priority Arbitrator (12.5 Hz / 80 ms):** `velocity_stream.py` evaluates commands in strict priority order:
     - **P0 — E-STOP / Watchdog / Link & Terrain Fault:** Immediate zero-velocity bypass on user halt, link loss, or `TURN_BIND`.
     - **P1 — Independent STOP Supervisor (`stop_supervisor.py`):** Latches terminal `AI_STOP` when verified or holds `STOP_UNVERIFIED`; prevents obstacle-avoidance modules from overriding stop decisions.
     - **P2 — Safety & Local Planner (`local_freespace.py`, `local_planner.py`, `floor_projection.py`, `obstacle_memory.py`):** CIE $L^*a^*b^*$ floor freespace estimation with a single-margin swept-footprint checker and holonomic Mecanum rollout only when the nominal trajectory is unsafe.
     - **P3 — Holonomic Mecanum Trajectory Tracker (`mecanum_tracker.py`):** Extends LightNav unicycle MPC to holonomic $(v_x, v_y, \omega_z)$ control with pose-aligned reference tracking.

3. **Raspberry Pi 4 Relay (`src/vla_web_oneclick/pi/motion_pi_velocity_v1.py`)**
   - Streams 640×480 MJPEG video from the CSI camera and relays `VLA_VELOCITY_V1` velocity frames (`V,seq,vx,vy,wz`) and encoder odometry (`ODOM`) over SSH/USB.

4. **Motor Hub Firmware (`src/vla_web_oneclick/hub/motion_hub_velocity_v1.py`, `R17_DIRECTIONAL_EXIT`)**
   - Runs a 20 Hz closed-loop 4-wheel PI controller protected by a 250 ms command watchdog.

---

## Key Validation Results

- **Offline Software Verification:** **82/82** automated unit tests passing (`tests/`).
- **Indoor Hardware Validation:** **98 archived records** (97 distinct runs) across **16 iterative builds**, with **6/7 (85.7%)** `AI_STOP` in Phase 6.6 (Final Indoor) and a 98-run global median LightNav-0 inference latency of **≈ 743 ms**.
- **Acceptance Benchmarks:** **3/3** stall-free indoor acceptance runs (Direct, Mid-Path Obstacle, Hidden Target) ending in `AI_STOP`.
- **Zero-Shot Outdoor Generalization:** **4/4** outdoor trials on rough concrete ending in `AI_STOP` with zero encoder stalls and zero `TURN_BIND` faults.
- **Demonstration Videos:** [Google Drive Folder](https://drive.google.com/drive/folders/1RwRjZH77R3H7Y3OcRYnHe4MuF44wTpfH?usp=drive_link)

---

## Repository Structure

```text
VLA_Thesis/
├── CO4041_VLA_Report_FINAL.pdf          # Final signed engineering project report (PDF)
├── CO4041_VLA_Report_FINAL_Overleaf.zip # Final Overleaf LaTeX package (tex + figures)
├── docs/                                # System architecture & Phase 0 audit docs
│   ├── ARCHITECTURE.md
│   └── PHASE0_AUDIT.md
├── src/
│   └── vla_web_oneclick/            # Complete PC, Pi, Hub, and Web UI codebase
│       ├── control_web.py           # HTTPS Web & Smartphone Voice Console
│       ├── voice_normalizer.py      # Bilingual EN/VI voice command normalizer
│       ├── start.py                 # One-click launcher
│       ├── pc/                      # Dual-rate VLA host, freespace, local planner, MPC tracker
│       ├── pi/                      # Raspberry Pi velocity & odometry relay
│       └── hub/                     # Motor hub velocity interface
├── tests/                           # 82 offline unit tests (Phases 2–7)
│   ├── test_phase2.py
│   ├── test_phase3.py
│   ├── test_phase4.py
│   └── test_phase7_voice.py
├── logs/                            # Phase-by-phase experiment summaries, details & trajectories
├── report_workspace/                # LaTeX report source, figures & figure regeneration scripts
├── extract_*.py / export_vla_logs.py # Log parsing & experiment analysis utilities
└── ref/                             # Reference upstream repository (LightNav-0)
```

---

## Quick Start

### 1. Run Offline Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Launch the Web Control Console (Windows PC)

Run the one-click script:

```cmd
src\vla_web_oneclick\01_MO_WEB_DIEU_KHIEN.cmd
```

Or launch directly with Python:

```bash
python src/vla_web_oneclick/start.py
```

For detailed architecture specifications and hardware calibration notes, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`CO4041_VLA_Report_FINAL.pdf`](CO4041_VLA_Report_FINAL.pdf).
