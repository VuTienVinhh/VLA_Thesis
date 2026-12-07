"""Phase 3 automated unit & mock integration tests (Groups B & C offline checks).

Covers:
1. 2D Homography (DLT + reprojection error mm), 3-mark compatibility, uncalibrated fallback.
2. 3-state LocalFreeSpaceEstimator (FREE / OCCUPIED / UNKNOWN, shadow immunity, multi-color floors).
3. Quantitative Single-Margin proof: 610 mm gap PASS (centered & +-40 mm), 350 mm gap BLOCKED.
4. Layer P2 LocalPlanner: 19 Mecanum primitives, mid-path avoidance, 2-tick handback hysteresis,
   dead-end LOCAL_BLOCKED (0, 0, 0) with no blind reverse/spin.
5. In-place SEARCH_SPIN (ever_seen_target 1-frame flicker guard, rotation-only P2 check during spin,
   330-deg sweep unlock gated by P2) + 100% P1 STOP Supervisor invariants.

Note: Offline unit/mock tests verify software logic only; real-robot acceptance runs separately.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "vla_web_oneclick"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pc.calibrate_floor import calibrate_homography, calibrate_three_mark  # noqa: E402
from pc.floor_projection import (  # noqa: E402
    FloorProjection,
    compute_homography_dlt,
    load_floor_projection,
)
from pc.lightnav_client import HttpLegacyAdapter, LightNavPrediction  # noqa: E402
from pc.local_freespace import (  # noqa: E402
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_SIZE_M,
    CELL_UNKNOWN,
    GRID_CELLS,
    GRID_X_MIN_M,
    GRID_Y_MIN_M,
    FreeSpaceGrid,
    LocalFreeSpaceEstimator,
)
from pc.local_planner import DEFAULT_PRIMITIVES, LocalPlanner  # noqa: E402
from pc.mecanum_tracker import (  # noqa: E402
    APOS_ROT_LEFT_ID,
    APOS_ROT_RIGHT_ID,
    InPlaceSearchController,
    MecanumTracker,
    SEARCH_LOST_CONFIRM_PREDS,
    SEARCH_TIMEOUT_S,
    VY_MAX_M_S,
    WZ_MAX_DEFAULT_RAD_S,
    ZERO,
)
from pc.passage_geometry import (  # noqa: E402
    MAX_ALLOWANCE_M,
    SingleMarginFootprint,
    polyline_clearance,
    turn_clearance,
    twist_clearance,
)
from pc.velocity_geometry import Geometry, load_geometry  # noqa: E402
from pc import velocity_stream  # noqa: E402

from tests.test_phase2 import IDENTITY, MockPiProcess, make_http_state, read_jsonl  # noqa: E402


def make_synthetic_pinhole_camera():
    """Exact pinhole camera mounted at (x=0.10m, y=0.0m, z=0.22m), pitched down 20 deg, yawed 3 deg."""
    fx, fy = 380.0, 380.0
    cx, cy = 320.0, 240.0
    cam_pos = np.array([0.10, 0.0, 0.22], dtype=np.float64)
    pitch = math.radians(20.0)
    yaw = math.radians(3.0)

    # Camera forward axis in robot frame (x=fwd, y=left, z=up)
    fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch)])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    down /= np.linalg.norm(down)

    def project(x_m: float, y_m: float, z_m: float = 0.0) -> tuple[float, float]:
        rel = np.array([x_m, y_m, z_m], dtype=np.float64) - cam_pos
        zc = float(np.dot(rel, fwd))
        xc = float(np.dot(rel, right))
        yc = float(np.dot(rel, down))
        u = cx + fx * xc / zc
        v = cy + fy * yc / zc
        return (u, v)

    return project


def make_grid_from_occupied_points(
    occupied_xy: list[tuple[float, float]],
    *,
    calibration_mode: str = "homography",
    now: float | None = None,
) -> FreeSpaceGrid:
    """Build a synthetic 100x100 FreeSpaceGrid with FREE background and specified OCCUPIED points."""
    grid = np.full((GRID_CELLS, GRID_CELLS), CELL_FREE, dtype=np.uint8)
    for x, y in occupied_xy:
        ix = int(math.floor((x - GRID_X_MIN_M) / CELL_SIZE_M))
        iy = int(math.floor((y - GRID_Y_MIN_M) / CELL_SIZE_M))
        if 0 <= ix < GRID_CELLS and 0 <= iy < GRID_CELLS:
            grid[ix, iy] = CELL_OCCUPIED
    occ_idx = np.argwhere(grid == CELL_OCCUPIED)
    if len(occ_idx) > 0:
        occ_arr = np.column_stack(
            (
                GRID_X_MIN_M + (occ_idx[:, 0].astype(np.float64) + 0.5) * CELL_SIZE_M,
                GRID_Y_MIN_M + (occ_idx[:, 1].astype(np.float64) + 0.5) * CELL_SIZE_M,
            )
        )
    else:
        occ_arr = np.empty((0, 2), dtype=np.float64)
    total = float(GRID_CELLS * GRID_CELLS)
    free_count = int(np.count_nonzero(grid == CELL_FREE))
    occ_count = int(len(occ_idx))
    unk_count = int(GRID_CELLS * GRID_CELLS - free_count - occ_count)
    return FreeSpaceGrid(
        grid=grid,
        occupied_xy=occ_arr,
        occupied_cells=occ_count,
        free_cells=free_count,
        unknown_cells=unk_count,
        free_ratio=round(free_count / total, 4),
        unknown_ratio=round(unk_count / total, 4),
        timestamp_mono=time.monotonic() if now is None else now,
        frame_count=1,
        calibration_mode=calibration_mode,
        stale=False,
    )


def make_corridor_grid(gap_width_m: float, *, y_offset_m: float = 0.0) -> FreeSpaceGrid:
    """Create two vertical side walls forming an opening of `gap_width_m` shifted by `y_offset_m`."""
    half_gap = gap_width_m / 2.0
    pts: list[tuple[float, float]] = []
    # Place walls from x=0.25m to x=1.20m with wall faces at y = y_offset +- half_gap
    for ix in range(12, 60):
        x = (ix + 0.5) * CELL_SIZE_M
        # Cell center immediately outside each wall face
        pts.append((x, y_offset_m + half_gap + 0.005))
        pts.append((x, y_offset_m - half_gap - 0.005))
        # Extra wall thickness behind the face
        pts.append((x, y_offset_m + half_gap + 0.025))
        pts.append((x, y_offset_m - half_gap - 0.025))
    return make_grid_from_occupied_points(pts)


class TestFloorProjectionAndCalibration(unittest.TestCase):
    def test_homography_dlt_accuracy_and_persistence(self) -> None:
        cam_proj = make_synthetic_pinhole_camera()
        ground_pts = [
            (0.40, 0.25),
            (0.40, -0.25),
            (0.80, 0.35),
            (0.80, -0.35),
            (1.30, 0.40),
            (1.30, -0.40),
        ]
        pixel_pts = [cam_proj(x, y, 0.0) for x, y in ground_pts]

        H, rms_mm, max_mm = compute_homography_dlt(pixel_pts, ground_pts)
        self.assertEqual(H.shape, (3, 3))
        self.assertLess(rms_mm, 0.5)
        self.assertLess(max_mm, 1.0)

        with tempfile.TemporaryDirectory() as td:
            out_path, proj = calibrate_homography(Path(td), pixel_pts, ground_pts)
            self.assertTrue(out_path.is_file())
            self.assertEqual(proj.mode, "homography")
            self.assertTrue(proj.calibrated)

            # Verify test points at 0.3m, 0.6m, 1.0m, 1.5m (B1 criterion: lateral err <= 20 mm)
            loaded = load_floor_projection(Path(td))
            self.assertEqual(loaded.mode, "homography")
            for x_true, y_true in ((0.35, 0.10), (0.60, -0.20), (1.00, 0.30), (1.50, -0.25)):
                u, v = cam_proj(x_true, y_true, 0.0)
                est = loaded.pixel_to_ground(u, v, img_w=640, img_h=480)
                self.assertIsNotNone(est)
                assert est is not None
                err_mm = 1000.0 * math.hypot(est[0] - x_true, est[1] - y_true)
                self.assertLess(err_mm, 2.0)

                # Verify inverse projection and half-resolution scaling (320x240)
                est_half = loaded.pixel_to_ground(u * 0.5, v * 0.5, img_w=320, img_h=240)
                self.assertIsNotNone(est_half)
                assert est_half is not None
                self.assertAlmostEqual(est_half[0], est[0], places=4)
                self.assertAlmostEqual(est_half[1], est[1], places=4)
                uv_back = loaded.ground_to_pixel(x_true, y_true)
                self.assertIsNotNone(uv_back)
                assert uv_back is not None
                self.assertAlmostEqual(uv_back[0], u, places=2)
                self.assertAlmostEqual(uv_back[1], v, places=2)

    def test_3mark_backward_compatibility_and_priority_fallback(self) -> None:
        # Three marks at bumper distances 25 cm, 50 cm, 90 cm -> pixel rows on 640x480
        # For default horizon=51, scale=14, bias=0, half_length=0.1325, cam_fwd=0.10:
        # z = d + 0.1325 - 0.10 = d + 0.0325 => row_160 = 51 + 14 / z in (25, 109)
        marks_cm = (25.0, 50.0, 90.0)
        half_len = 0.1325
        rows_640 = [4.0 * (51.0 + 14.0 / (cm / 100.0 + half_len - 0.10)) for cm in marks_cm]
        marks = list(zip(rows_640, marks_cm))

        with tempfile.TemporaryDirectory() as td:
            # 1. No file -> uncalibrated safe fallback
            uncal = load_floor_projection(Path(td), half_length_m=half_len)
            self.assertEqual(uncal.mode, "uncalibrated")
            self.assertFalse(uncal.calibrated)
            self.assertIsNone(uncal.reproj_err_mm)

            # 2. 3-mark file -> 3mark mode, reproduces exact center distances
            calibrate_three_mark(Path(td), marks, half_len)
            proj_3m = load_floor_projection(Path(td), half_length_m=half_len)
            self.assertEqual(proj_3m.mode, "3mark")
            self.assertTrue(proj_3m.calibrated)
            for row_640, cm in marks:
                pt = proj_3m.pixel_to_ground(320.0, row_640)
                self.assertIsNotNone(pt)
                assert pt is not None
                expected_x = cm / 100.0 + half_len
                self.assertAlmostEqual(pt[0], expected_x, delta=0.005)
                self.assertAlmostEqual(pt[1], 0.0, delta=0.005)

            # 3. Homography file added alongside 3-mark -> homography wins priority
            cam_proj = make_synthetic_pinhole_camera()
            g_pts = [(0.40, 0.20), (0.40, -0.20), (0.90, 0.30), (0.90, -0.30)]
            p_pts = [cam_proj(x, y, 0.0) for x, y in g_pts]
            calibrate_homography(Path(td), p_pts, g_pts)
            proj_h = load_floor_projection(Path(td), half_length_m=half_len)
            self.assertEqual(proj_h.mode, "homography")


class TestLocalFreeSpaceEstimator(unittest.TestCase):
    def _make_calibrated_projection(self) -> tuple[FloorProjection, object]:
        cam_proj = make_synthetic_pinhole_camera()
        g_pts = [
            (0.35, 0.25),
            (0.35, -0.25),
            (0.80, 0.35),
            (0.80, -0.35),
            (1.30, 0.40),
            (1.30, -0.40),
        ]
        p_pts = [cam_proj(x, y, 0.0) for x, y in g_pts]
        proj = FloorProjection.from_homography_points(p_pts, g_pts)
        return proj, cam_proj

    def test_empty_floors_multiple_colors_and_dark_shadow_no_false_positive(self) -> None:
        proj, _ = self._make_calibrated_projection()
        # Test 3 totally different floor colors (no hardcoded floor color assumptions)
        for floor_rgb in ((210, 205, 195), (65, 70, 75), (155, 115, 78)):
            est = LocalFreeSpaceEstimator(proj)
            img = np.full((240, 320, 3), floor_rgb, dtype=np.uint8)
            snap = est.process_rgb(img, timestamp_mono=10.0)
            self.assertEqual(snap.occupied_cells, 0, msg=f"False obstacle on floor {floor_rgb}")
            self.assertGreater(snap.free_cells, 1500)

        # Dark shadow cast across mid-floor (40% darker luminance, same chromaticity)
        est = LocalFreeSpaceEstimator(proj)
        base = np.array([205, 200, 190], dtype=np.float32)
        img = np.tile(base.astype(np.uint8), (240, 320, 1))
        # Cast a broad shadow patch across rows 125..175, cols 90..230
        shadow_rgb = np.round(base * 0.58).astype(np.uint8)
        img[125:175, 90:230, :] = shadow_rgb
        snap = est.process_rgb(img, timestamp_mono=11.0)
        self.assertEqual(snap.occupied_cells, 0)
        self.assertGreater(snap.free_cells, 1500)

    def test_obstacle_detected_as_occupied_and_occluded_region_unknown(self) -> None:
        proj, cam_proj = self._make_calibrated_projection()
        est = LocalFreeSpaceEstimator(proj)

        # Uniform floor
        img = np.full((240, 320, 3), (200, 196, 188), dtype=np.uint8)

        # Draw a solid vertical obstacle standing on the floor at x=0.65m, y in [-0.10, +0.10]m
        u_l, v_bot = cam_proj(0.65, 0.10, 0.0)
        u_r, _ = cam_proj(0.65, -0.10, 0.0)
        _, v_top = cam_proj(0.65, 0.0, 0.35)
        u0 = max(0, int(min(u_l, u_r) * 0.5))
        u1 = min(319, int(max(u_l, u_r) * 0.5))
        r_bot = min(220, int(v_bot * 0.5))
        r_top = max(0, int(v_top * 0.5))
        img[r_top : r_bot + 1, u0 : u1 + 1, :] = (40, 95, 165)

        snap = est.process_rgb(img, timestamp_mono=12.0)
        self.assertGreater(snap.occupied_cells, 0)

        # Occupied points should cluster near x ≈ 0.65 m, y ≈ 0.0 m
        xs = snap.occupied_xy[:, 0]
        ys = snap.occupied_xy[:, 1]
        self.assertTrue(np.any((xs >= 0.58) & (xs <= 0.74) & (np.abs(ys) <= 0.14)))

        # Floor clearly in front of the obstacle (x=0.45m, y=0.0m, above bottom 23% mask) must be FREE
        self.assertEqual(snap.cell_state_at(0.45, 0.0), CELL_FREE)

        # Occluded floor behind the obstacle along the center ray (x=1.10m, y=0.0m) must be UNKNOWN
        self.assertEqual(snap.cell_state_at(1.10, 0.0), CELL_UNKNOWN)

    def test_control_hub_in_bottom_23pct_masked_empty_floor_safe_and_real_obstacle_detected(self) -> None:
        proj, cam_proj = self._make_calibrated_projection()
        est = LocalFreeSpaceEstimator(proj)
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        fwd_path = [(0.25, 0.0, 0.0), (0.50, 0.0, 0.0)]

        # 640x480 glossy tile floor with subtle reflection gradient & thin 2px grout lines
        img_640 = np.full((480, 640, 3), (212, 208, 200), dtype=np.uint8)
        # Subtle overhead light reflection band
        img_640[200:340, 220:420, :] = (228, 224, 216)
        # Thin tile grout lines (2px tall in 640x480 -> 1px in 320x240, below min_obstacle_run_px=4)
        img_640[260:262, :, :] = (165, 160, 152)
        img_640[320:322, :, :] = (165, 160, 152)

        # Draw high-contrast ORC Control Hub box + colorful wire bundle across bottom 23% (v=370..480)
        bottom_cut_640 = int(round(480 * 0.77))  # 370
        img_640[bottom_cut_640:, 140:500, :] = (25, 25, 30)       # dark Control Hub casing
        img_640[bottom_cut_640 + 4 : 440, 200:300, :] = (220, 40, 35)  # bright red wire bundle
        img_640[bottom_cut_640 + 2 : 460, 420:540, :] = (30, 175, 65)  # green/yellow cables

        snap_empty = est.process_rgb(img_640, timestamp_mono=20.0)
        self.assertEqual(snap_empty.occupied_cells, 0)
        self.assertGreater(snap_empty.free_cells, 1200)
        dec_empty = planner.evaluate_local(fwd_path, snap_empty, now=20.0)
        self.assertTrue(dec_empty.lightnav_safe)
        self.assertEqual(dec_empty.action, "PASS_THROUGH")

        # Add a real obstacle standing on the floor at x=0.55m, y in [-0.10, +0.10]m (above bottom 23%)
        img_obs = img_640.copy()
        u_l, v_bot = cam_proj(0.55, 0.10, 0.0)
        u_r, _ = cam_proj(0.55, -0.10, 0.0)
        _, v_top = cam_proj(0.55, 0.0, 0.30)
        u0 = max(0, int(min(u_l, u_r)))
        u1 = min(639, int(max(u_l, u_r)))
        r_bot = min(bottom_cut_640 - 4, int(v_bot))
        r_top = max(0, int(v_top))
        img_obs[r_top : r_bot + 1, u0 : u1 + 1, :] = (35, 85, 170)

        snap_obs = est.process_rgb(img_obs, timestamp_mono=21.0)
        self.assertGreater(snap_obs.occupied_cells, 0)
        xs = snap_obs.occupied_xy[:, 0]
        ys = snap_obs.occupied_xy[:, 1]
        self.assertTrue(np.any((xs >= 0.48) & (xs <= 0.65) & (np.abs(ys) <= 0.14)))
        dec_obs = planner.evaluate_local(fwd_path, snap_obs, now=21.0)
        self.assertFalse(dec_obs.lightnav_safe)


class TestSingleMarginAndLocalPlanner(unittest.TestCase):
    def _conservative_geometry(self) -> Geometry:
        # ARCHITECTURE.md §3.2 conservative upper-bound chassis: 305 x 265 mm, 35 mm margin -> 405 mm req
        return Geometry(
            circumference_mm=188,
            arm_mm=185,
            body_width_mm=305,
            body_length_mm=265,
            safety_margin_mm=35,
            geometry_estimated=False,
        )

    def test_610mm_gap_passes_centered_and_offset_and_350mm_blocked(self) -> None:
        geo = self._conservative_geometry()
        fp = SingleMarginFootprint.from_geometry(geo)
        self.assertAlmostEqual(fp.half_width_m, 0.1875, places=6)
        self.assertAlmostEqual(fp.half_length_m, 0.1675, places=6)
        self.assertAlmostEqual(fp.cell_radius_m, 0.010, places=6)

        planner = LocalPlanner(geo)
        fwd_path = [(0.15, 0.0, 0.0), (0.30, 0.0, 0.0), (0.45, 0.0, 0.0)]

        # B2: 610 mm gap centered -> PASS with > +90 mm margin
        grid_610_center = make_corridor_grid(0.610, y_offset_m=0.0)
        clr_center = polyline_clearance(fwd_path, grid_610_center.occupied_xy, fp)
        self.assertGreater(clr_center, 0.095)
        dec_center = planner.evaluate_local(fwd_path, grid_610_center, now=1.0)
        self.assertEqual(dec_center.action, "PASS_THROUGH")
        self.assertTrue(dec_center.lightnav_safe)
        self.assertFalse(dec_center.rollout_active)

        # B3: 610 mm gap off-center by +40 mm and -40 mm -> PASS
        for offset in (-0.040, 0.040):
            grid_610_off = make_corridor_grid(0.610, y_offset_m=offset)
            clr_off = polyline_clearance(fwd_path, grid_610_off.occupied_xy, fp)
            self.assertGreater(clr_off, 0.055)
            dec_off = planner.evaluate_local(fwd_path, grid_610_off, now=2.0)
            self.assertEqual(dec_off.action, "PASS_THROUGH")
            self.assertTrue(dec_off.lightnav_safe)

        # B4: Narrow 350 mm gap (< 405 mm required) -> HARD BLOCKED
        grid_350 = make_corridor_grid(0.350, y_offset_m=0.0)
        clr_350 = polyline_clearance(fwd_path, grid_350.occupied_xy, fp)
        self.assertLess(clr_350, 0.0)
        dec_350 = planner.evaluate_local(fwd_path, grid_350, now=3.0)
        self.assertFalse(dec_350.lightnav_safe)
        self.assertNotEqual(dec_350.action, "PASS_THROUGH")

    def test_unknown_never_treated_as_occupied(self) -> None:
        geo = self._conservative_geometry()
        planner = LocalPlanner(geo)
        # Entire grid UNKNOWN, zero OCCUPIED cells
        grid = FreeSpaceGrid(
            grid=np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8),
            occupied_xy=np.empty((0, 2), dtype=np.float64),
            occupied_cells=0,
            free_cells=0,
            unknown_cells=GRID_CELLS * GRID_CELLS,
            free_ratio=0.0,
            unknown_ratio=1.0,
            timestamp_mono=1.0,
            frame_count=1,
            calibration_mode="homography",
            stale=False,
        )
        dec = planner.evaluate_local([(0.30, 0.0, 0.0)], grid, now=1.0)
        self.assertEqual(dec.action, "PASS_THROUGH")
        self.assertTrue(dec.lightnav_safe)

    def test_smooth_primitives_no_pure_strafe_midpath_avoidance_and_2_tick_handback(self) -> None:
        # Phase 3.2: 13 smooth-roll primitives, zero pure-strafe or diagonal (all vy == 0)
        self.assertEqual(len(DEFAULT_PRIMITIVES), 13)
        for prim in DEFAULT_PRIMITIVES:
            self.assertEqual(prim.vy_m_s, 0.0, msg=f"Primitive {prim.name} has non-zero vy")
            self.assertFalse(prim.name.startswith("strafe"), msg=f"Pure strafe primitive found: {prim.name}")
            self.assertFalse(prim.name.startswith("diag"), msg=f"Diagonal primitive found: {prim.name}")

        geo = self._conservative_geometry()
        planner = LocalPlanner(geo, handback_cycles=2)
        fwd_path = [(0.20, 0.0, 0.0), (0.40, 0.0, 0.0)]

        # Obstacle centered ahead at x=0.35..0.45 m, y=-0.06..+0.06 m (open space left & right)
        obs_pts = [
            (x, y)
            for x in (0.35, 0.37, 0.39, 0.41, 0.43)
            for y in (-0.05, -0.03, -0.01, 0.01, 0.03, 0.05)
        ]
        grid_obs = make_grid_from_occupied_points(obs_pts)

        # Native trajectory is unsafe -> P2 activates rollout with a smooth arc (vx>0, vy=0, wz!=0)
        dec1 = planner.evaluate_local(fwd_path, grid_obs, now=10.0)
        self.assertEqual(dec1.action, "ROLLOUT")
        self.assertEqual(dec1.active_layer, "P2_ROLLOUT")
        self.assertEqual(dec1.mode, "LOCAL_AVOID")
        self.assertFalse(dec1.lightnav_safe)
        self.assertTrue(dec1.rollout_active)
        self.assertIsNotNone(dec1.cmd)
        assert dec1.cmd is not None
        self.assertNotEqual(dec1.cmd, ZERO)
        self.assertEqual(dec1.cmd[1], 0)
        self.assertGreater(dec1.cmd[0], 0)
        # Chosen primitive must itself be collision-free
        chosen_prim = next(p for p in DEFAULT_PRIMITIVES if p.name == dec1.chosen_primitive)
        self.assertFalse(chosen_prim.is_in_place_turn)
        self.assertGreaterEqual(
            twist_clearance(
                grid_obs.occupied_xy,
                planner.footprint,
                chosen_prim.vx_m_s * planner.horizon_s,
                chosen_prim.vy_m_s * planner.horizon_s,
                chosen_prim.wz_rad_s * planner.horizon_s,
            ),
            0.0,
        )

        # Path clears -> hysteresis requires 2 consecutive safe ticks before returning to P3
        grid_clear = make_grid_from_occupied_points([])
        dec_hb1 = planner.evaluate_local(fwd_path, grid_clear, now=10.08)
        self.assertTrue(dec_hb1.lightnav_safe)
        self.assertTrue(dec_hb1.rollout_active)
        self.assertEqual(dec_hb1.handback_count, 1)

        dec_hb2 = planner.evaluate_local(fwd_path, grid_clear, now=10.16)
        self.assertTrue(dec_hb2.lightnav_safe)
        self.assertEqual(dec_hb2.action, "PASS_THROUGH")
        self.assertEqual(dec_hb2.active_layer, "P3_TRACKER")
        self.assertFalse(dec_hb2.rollout_active)
        self.assertEqual(dec_hb2.handback_count, 2)

    def test_dead_end_blocks_zero_no_blind_reverse_or_spin_and_times_out(self) -> None:
        geo = self._conservative_geometry()
        planner = LocalPlanner(geo, blocked_timeout_s=2.0)
        fwd_path = [(0.25, 0.0, 0.0)]

        # Surround the robot tightly in front and on both sides (dead-end box)
        box_pts: list[tuple[float, float]] = []
        # Front wall right outside L_half (x = 0.21 m)
        for iy in range(-15, 16):
            box_pts.append((0.21, iy * 0.02))
        # Left & right walls right outside W_half (y = +-0.21 m)
        for ix in range(0, 20):
            box_pts.append((ix * 0.02, 0.21))
            box_pts.append((ix * 0.02, -0.21))
        grid_box = make_grid_from_occupied_points(box_pts)

        d0 = planner.evaluate_local(fwd_path, grid_box, now=5.0)
        self.assertEqual(d0.action, "BLOCKED")
        self.assertEqual(d0.active_layer, "P2_BLOCKED")
        self.assertEqual(d0.mode, "LOCAL_BLOCKED")
        self.assertEqual(d0.cmd, ZERO)
        self.assertEqual(d0.chosen_primitive, "standstill")
        self.assertFalse(d0.timed_out)

        d_end = planner.evaluate_local(fwd_path, grid_box, now=7.05)
        self.assertEqual(d_end.action, "BLOCKED")
        self.assertEqual(d_end.cmd, ZERO)
        self.assertTrue(d_end.timed_out)
        self.assertEqual(d_end.finish_reason, "LOCAL_PATH_BLOCKED")


class TestInPlaceSearchAndP1Invariants(unittest.TestCase):
    def _make_pred(
        self,
        job_id: str,
        *,
        visible: bool | None,
        stop: bool = False,
        apos_id: int | None = None,
        opos_id: int | None = None,
        waypoints: tuple[tuple[float, float, float], ...] = ((0.25, 0.0, 0.0),),
    ) -> LightNavPrediction:
        return LightNavPrediction(
            source="http_legacy",
            job_id=job_id,
            frame_seq=1,
            capture_mono=10.0,
            received_mono=10.05,
            stop=stop,
            visible=visible,
            opos_id=opos_id,
            apos_id=apos_id,
            waypoints=() if stop else waypoints,
        )

    def test_wz_default_lowered_and_search_spin_rules(self) -> None:
        self.assertAlmostEqual(WZ_MAX_DEFAULT_RAD_S, 0.35, places=6)
        self.assertAlmostEqual(VY_MAX_M_S, 0.04, places=6)
        self.assertEqual(SEARCH_LOST_CONFIRM_PREDS, 4)
        self.assertAlmostEqual(SEARCH_TIMEOUT_S, 25.0, places=6)
        tracker = MecanumTracker()
        self.assertAlmostEqual(tracker.wz_max, 0.35, places=6)
        self.assertAlmostEqual(tracker.vy_max, 0.04, places=6)

        # Tracker suppresses vy to 0 when turning (|wz| > 0.15) or slow forward (|vx| < 0.04)
        cmd_curve = tracker.compute([(0.20, 0.08, 0.40)], (0.0, 0.0, 0.0))
        self.assertGreater(abs(cmd_curve[2]), 150)
        self.assertEqual(cmd_curve[1], 0)

        ctrl = InPlaceSearchController()

        # 1. Target never seen (ever_seen_target=False) -> immediate SEARCH_SPIN on 1st visible=False
        p1 = self._make_pred("j1", visible=False, apos_id=APOS_ROT_RIGHT_ID, waypoints=((0.25, 0.0, 0.0),))
        self.assertTrue(ctrl.on_prediction(p1, current_yaw=0.0, now=10.0))
        self.assertEqual(ctrl.spin_command(), (0, 0, -300))

        # 2. Target becomes visible -> immediately exits SEARCH_SPIN and marks ever_seen_target=True
        p2 = self._make_pred("j2", visible=True, opos_id=400, waypoints=((0.25, 0.0, 0.0),))
        self.assertFalse(ctrl.on_prediction(p2, current_yaw=-0.4, now=10.5))
        self.assertIsNone(ctrl.spin_command())
        self.assertTrue(ctrl.ever_seen_target)

        # 3. 1st, 2nd, 3rd consecutive visible=False after seeing target -> do NOT trigger SEARCH_SPIN
        for idx in (3, 4, 5):
            p_flicker = self._make_pred(
                f"j{idx}", visible=False, apos_id=APOS_ROT_LEFT_ID, waypoints=((0.25, 0.0, 0.15),)
            )
            self.assertFalse(ctrl.on_prediction(p_flicker, current_yaw=-0.4, now=10.5 + 0.1 * idx))
            self.assertIsNone(ctrl.spin_command())

        # 4. 4th consecutive visible=False -> activates SEARCH_SPIN cleanly using apos_id/yaw direction
        p6 = self._make_pred("j6", visible=False, apos_id=APOS_ROT_LEFT_ID, waypoints=((0.25, 0.0, 0.15),))
        self.assertTrue(ctrl.on_prediction(p6, current_yaw=-0.4, now=11.2))
        self.assertEqual(ctrl.spin_command(), (0, 0, 300))

        # 5. Sweeping >= 330 deg via odometry releases SEARCH_SPIN for cautious forward exploration
        yaw = -0.4
        t = 11.2
        for _ in range(12):
            yaw += math.radians(30.0)
            t += 0.2
            ctrl.update_odometry(yaw, now=t)
        self.assertFalse(ctrl.active)
        self.assertTrue(ctrl.sweep_completed)
        self.assertIsNone(ctrl.spin_command())

    def test_spin_stall_fallback_to_rolling_turn_and_reverse_when_blocked(self) -> None:
        ctrl = InPlaceSearchController()
        p1 = self._make_pred("s1", visible=False, apos_id=APOS_ROT_LEFT_ID)
        self.assertTrue(ctrl.on_prediction(p1, current_yaw=0.0, now=10.0))
        self.assertEqual(ctrl.spin_command(front_clear=True), (0, 0, 300))

        # Still under 2.0 s window -> remains normal in-place spin
        ctrl.update_odometry(0.02, now=11.5)
        self.assertFalse(ctrl.spin_stalled)
        self.assertFalse(ctrl.rolling_turn_active)
        self.assertEqual(ctrl.spin_command(front_clear=True), (0, 0, 300))

        # >= 2.0 s elapsed with yaw change 0.03 < 0.08 rad -> spin-stall triggers rolling-turn
        ctrl.update_odometry(0.03, now=12.1)
        self.assertTrue(ctrl.spin_stalled)
        self.assertTrue(ctrl.rolling_turn_active)
        self.assertEqual(ctrl.spin_command(front_clear=True), (45, 0, 280))
        # If P2 says front is not clear, falls back to reversed in-place spin
        self.assertEqual(ctrl.spin_command(front_clear=False), (0, 0, -300))

        # Verify P2 evaluate_rolling_turn approves clear floor and blocks close front obstacle
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        dec_clear = planner.evaluate_rolling_turn(45, 280, make_grid_from_occupied_points([]), now=12.1)
        self.assertEqual(dec_clear.action, "PASS_THROUGH")
        dec_blocked = planner.evaluate_rolling_turn(
            45, 280, make_grid_from_occupied_points([(0.18, 0.0)]), now=12.1
        )
        self.assertEqual(dec_blocked.action, "BLOCKED")

        # Once odometry shows yaw broke free (>= 0.08 rad), stall clears and returns to normal spin
        ctrl.update_odometry(0.15, now=12.5)
        self.assertFalse(ctrl.spin_stalled)
        self.assertFalse(ctrl.rolling_turn_active)
        self.assertEqual(ctrl.spin_command(front_clear=True), (0, 0, 300))

    def test_search_timeout_25s_unit_and_end_to_end(self) -> None:
        # Unit check: default 25.0 s hard timeout prevents infinite spinning
        ctrl = InPlaceSearchController()
        p1 = self._make_pred("t1", visible=False, apos_id=APOS_ROT_LEFT_ID)
        self.assertTrue(ctrl.on_prediction(p1, current_yaw=0.0, now=100.0))
        ctrl.update_odometry(0.0, now=124.9)
        self.assertTrue(ctrl.active)
        self.assertFalse(ctrl.timed_out)
        ctrl.update_odometry(0.0, now=125.0)
        self.assertFalse(ctrl.active)
        self.assertTrue(ctrl.timed_out)
        self.assertIsNone(ctrl.spin_command())

        # End-to-end check: SEARCH_TIMEOUT stops cleanly, logs session_end, and raises BLOCKED_TEXT
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        freespace.set_grid_for_test(make_grid_from_occupied_points([], calibration_mode="uncalibrated"))

        mock_pi = MockPiProcess(odom_period_s=0.015)
        done = Event()

        def feeder() -> None:
            frame = 1
            while not done.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_grid_from_occupied_points([], calibration_mode="uncalibrated", now=now)
                )
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"search_to_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        visible=False,
                        opos_id=0,
                        apos_id=APOS_ROT_LEFT_ID,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                frame += 1
                time.sleep(0.025)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()
        short_ctrl = InPlaceSearchController(search_timeout_s=1.0, spin_stall_window_s=0.25)
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError) as ctx:
                    velocity_stream._run_stream(
                        lambda cmd: ["mock", cmd],
                        geo,
                        IDENTITY,
                        lambda: None,
                        client=client,
                        freespace=freespace,
                        projection=proj,
                        log_dir=Path(td),
                        ready_timeout_s=3.0,
                        shutdown_timeout_s=2.0,
                        process_factory=lambda _cmd: mock_pi,
                        loop_kwargs={"period_s": 0.025, "search_controller": short_ctrl},
                    )
                self.assertIn("SEARCH_TIMEOUT", str(ctx.exception))
                log_files = list(Path(td).glob("velocity_*.jsonl"))
                self.assertEqual(len(log_files), 1)
                records = read_jsonl(log_files[0])
        finally:
            done.set()
            t_feed.join(timeout=1.0)

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "SEARCH_TIMEOUT")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)
        # Verify rolling-turn recovery was also attempted during the stalled spin
        self.assertGreaterEqual(short_ctrl.stall_recoveries, 1)

    def test_in_place_spin_not_blocked_by_42cm_front_obstacle_but_blocked_by_20cm(self) -> None:
        geo = Geometry(
            circumference_mm=188,
            arm_mm=185,
            body_width_mm=305,
            body_length_mm=265,
            safety_margin_mm=35,
            geometry_estimated=False,
        )
        planner = LocalPlanner(geo)

        # Obstacle 42 cm ahead: blocks forward waypoint, but does NOT block in-place SEARCH_SPIN
        grid_42 = make_grid_from_occupied_points([(0.42, 0.0), (0.42, 0.02), (0.42, -0.02)])
        dec_fwd = planner.evaluate_local([(0.30, 0.0, 0.0)], grid_42, now=1.0)
        self.assertFalse(dec_fwd.lightnav_safe)

        dec_spin_ok = planner.evaluate_in_place_spin(300, grid_42, now=1.0)
        self.assertEqual(dec_spin_ok.action, "PASS_THROUGH")
        self.assertTrue(dec_spin_ok.lightnav_safe)
        self.assertGreater(dec_spin_ok.min_clearance_m, 0.10)

        # Obstacle at 20 cm ahead (inside rotation corner radius ~25 cm): DOES block in-place spin
        grid_20 = make_grid_from_occupied_points([(0.20, 0.05)])
        dec_spin_blocked = planner.evaluate_in_place_spin(300, grid_20, now=1.0)
        self.assertEqual(dec_spin_blocked.action, "BLOCKED")
        self.assertEqual(dec_spin_blocked.cmd, ZERO)

    def test_end_to_end_rollout_then_p1_ai_stop_overrides_immediately(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)

        # Place obstacle directly on forward path at x=0.35 m -> triggers P2_ROLLOUT
        obs_pts = [(0.35, y) for y in (-0.04, -0.02, 0.0, 0.02, 0.04)]
        freespace.set_grid_for_test(make_grid_from_occupied_points(obs_pts, calibration_mode="uncalibrated"))

        mock_pi = MockPiProcess(odom_period_s=0.015)
        done = Event()

        def feeder() -> None:
            frame = 1
            while not done.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_grid_from_occupied_points(obs_pts, calibration_mode="uncalibrated", now=now)
                )
                if len(mock_pi.velocity_cmds) < 8:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"avoid_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            visible=True,
                            opos_id=500,
                            waypoints=[[0.30, 0.0, 0.0]],
                        ),
                    )
                else:
                    # Valid AI_STOP arrives right in the middle of P2_ROLLOUT!
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="stop_during_rollout",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=True,
                            visible=True,
                            opos_id=500,
                            apos_id=1299,
                        ),
                    )
                    break
                frame += 1
                time.sleep(0.025)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    freespace=freespace,
                    projection=proj,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_feed.join(timeout=1.0)

        start_rec = [r for r in records if r["event"] == "session_start"][0]
        self.assertEqual(start_rec["pc_build"], velocity_stream.PC_BUILD)
        self.assertEqual(start_rec["calibration"]["mode"], "uncalibrated")

        safety_recs = [r for r in records if r["event"] == "safety_eval"]
        self.assertTrue(any(r["rollout_active"] and r["chosen_primitive"] is not None for r in safety_recs))

        ticks = [r for r in records if r["event"] == "control_tick"]
        self.assertTrue(any(t["active_layer"] == "P2_ROLLOUT" and t["mode"] == "LOCAL_AVOID" for t in ticks))

        # P1 STOP won absolutely with 0 non-zero commands afterward
        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)
        self.assertGreater(end_rec["rollout_ratio"], 0.0)
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)

    def test_end_to_end_search_spin_with_front_obstacle_and_unverified_stop_invariant(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)

        # Obstacle 42 cm ahead: robot must spin in place (vx=0, vy=0, wz!=0) instead of crashing into it
        obs_pts = [(0.42, y) for y in (-0.04, -0.02, 0.0, 0.02, 0.04)]
        freespace.set_grid_for_test(make_grid_from_occupied_points(obs_pts, calibration_mode="uncalibrated"))

        mock_pi = MockPiProcess(odom_period_s=0.015)
        done = Event()

        def feeder() -> None:
            frame = 1
            # Phase A: visible=False (never seen target), LightNav proposes forward x=0.25m
            for _ in range(7):
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_grid_from_occupied_points(obs_pts, calibration_mode="uncalibrated", now=now)
                )
                client.set_snapshot_for_test(
                    now,
                    make_http_state(
                        now,
                        job_id=f"search_{frame}",
                        frame_seq=frame,
                        capture_mono=now - 0.02,
                        visible=False,
                        opos_id=0,
                        apos_id=APOS_ROT_LEFT_ID,
                        waypoints=[[0.25, 0.0, 0.0]],
                    ),
                )
                frame += 1
                time.sleep(0.025)

            # Phase B: Ambiguous STOP (stop=True, visible=False) -> P1 STOP_UNVERIFIED (ZERO, NO spin!)
            t_hold = time.monotonic()
            client.set_snapshot_for_test(
                t_hold,
                make_http_state(
                    t_hold,
                    job_id="ambig_stop_in_search",
                    frame_seq=frame,
                    capture_mono=t_hold - 0.01,
                    stop=True,
                    visible=False,
                    opos_id=0,
                    apos_id=1299,
                ),
            )
            frame += 1
            time.sleep(0.10)

            # Phase C: Valid AI_STOP -> clean terminal exit
            t_end = time.monotonic()
            client.set_snapshot_for_test(
                t_end,
                make_http_state(
                    t_end,
                    job_id="valid_stop_end",
                    frame_seq=frame,
                    capture_mono=t_end - 0.01,
                    stop=True,
                    visible=True,
                    opos_id=450,
                    apos_id=1299,
                ),
            )

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                logpath = velocity_stream._run_stream(
                    lambda cmd: ["mock", cmd],
                    geo,
                    IDENTITY,
                    lambda: None,
                    client=client,
                    freespace=freespace,
                    projection=proj,
                    log_dir=Path(td),
                    ready_timeout_s=3.0,
                    shutdown_timeout_s=2.0,
                    process_factory=lambda _cmd: mock_pi,
                    loop_kwargs={"period_s": 0.025},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_feed.join(timeout=1.0)

        ticks = [r for r in records if r["event"] == "control_tick"]
        spin_ticks = [t for t in ticks if t["mode"] == "SEARCH_SPIN"]
        self.assertGreaterEqual(len(spin_ticks), 2)
        for st in spin_ticks:
            # Never drives forward/strafe into the 42 cm front obstacle during SEARCH_SPIN
            self.assertEqual(st["cmd_sent"][0], 0)
            self.assertEqual(st["cmd_sent"][1], 0)
            self.assertGreater(st["cmd_sent"][2], 0)

        # During STOP_UNVERIFIED, all commands are ZERO (no SEARCH_SPIN emitted on STOP)
        unver_ticks = [t for t in ticks if t["mode"] == "STOP_UNVERIFIED"]
        self.assertGreaterEqual(len(unver_ticks), 1)
        for ut in unver_ticks:
            self.assertEqual(ut["cmd_sent"], [0, 0, 0])
            self.assertEqual(ut["active_layer"], "P1_STOP")

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
