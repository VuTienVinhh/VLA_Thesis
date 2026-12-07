"""Phase 4 / Phase 4.1 automated unit & mock integration tests.

Covers:
1. LocalObstacleMemory: 2-consecutive-frame promotion filter (1-frame floor noise rejected from
   3.5 s memory while active on current tick; 2 consecutive frames with 1-voxel drift promoted),
   out-of-FOV / lateral blind-spot retention (TTL = 3.5 s, radius <= 1.2 m), free-space clearing,
   and rear-pass pruning.
2. Entry debounce (-0.03 <= min_clearance_m < 0.0 requires 2 ticks; < -0.03 enters P2_ROLLOUT on
   tick 1) and standstill ghost purge (> 1.0 s standstill with occupied_cells == 0 purges > 1.2 s).
3. Hub R17_DIRECTIONAL_EXIT lifecycle: TURN_BIND -> 1 tick TERRAIN_ARM ([0,0,0]) -> TERRAIN_EXIT
   ([60,0,0] when front clear, [-60,0,0] when front blocked, vy=0, wz=0) -> TERRAIN_CLEAR ->
   WAIT_NEW_VIEW -> resume, plus 4.0 s terrain_exit_timeout safety escape.
4. Target-aware SEARCH_SPIN direction (turning right wz < 0 after left avoidance, turning left
   wz > 0 after right avoidance, preserving default when target never seen) & motion_stall_watchdog.
5. Side Commitment (w_flip = 0.35, 4-tick handback), 610 mm corridor PASS_THROUGH, 2-obstacle
   closed-loop slalom with zero collisions, and VLA_DEV_PHASE4_1 end-to-end verification.

Note: Offline unit/mock tests verify software logic only; real-robot acceptance runs separately.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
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

from pc.floor_projection import FloorProjection  # noqa: E402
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
from pc.local_planner import (  # noqa: E402
    DEFAULT_PRIMITIVES,
    ENTRY_DEBOUNCE_CLEARANCE_M,
    ENTRY_DEBOUNCE_TICKS,
    HANDBACK_HYSTERESIS_TICKS,
    SIDE_COMMIT_FLIP_WEIGHT,
    STANDSTILL_GHOST_MAX_AGE_S,
    STANDSTILL_GHOST_PURGE_S,
    LocalPlanner,
)
from pc.mecanum_tracker import (  # noqa: E402
    APOS_ROT_LEFT_ID,
    APOS_ROT_RIGHT_ID,
    InPlaceSearchController,
    MecanumTracker,
    ZERO,
)
from pc.obstacle_memory import (  # noqa: E402
    MEMORY_MAX_RADIUS_M,
    MEMORY_TTL_S,
    LocalObstacleMemory,
    _odom_to_body_xy,
)
from pc.passage_geometry import SingleMarginFootprint, polyline_clearance, twist_clearance  # noqa: E402
from pc.velocity_geometry import Geometry, load_geometry, rotate, world_trajectory, wrap  # noqa: E402
from pc import velocity_stream  # noqa: E402

from tests.test_phase2 import IDENTITY, MockPiProcess, make_http_state, read_jsonl  # noqa: E402
from tests.test_phase3 import make_corridor_grid, make_grid_from_occupied_points  # noqa: E402


LEGACY_R22_MODULES: tuple[str, ...] = (
    "chair_vision.py",
    "jug_vision.py",
    "floor_objects.py",
    "obstacle_pass.py",
    "motion_policy.py",
    "goal_memory.py",
    "target_history.py",
)


def make_fov_grid_from_world_obstacles(
    robot_pose: tuple[float, float, float],
    world_obstacles_odom: list[tuple[float, float]],
    *,
    now: float,
    frame_count: int = 1,
    hfov_deg: float = 62.0,
    min_visible_x_m: float = 0.18,
    max_visible_x_m: float = 1.55,
    extra_body_occupied: list[tuple[float, float]] | None = None,
) -> FreeSpaceGrid:
    """Simulate a realistic forward camera 3-state grid with lateral/near blind spots (UNKNOWN).

    - Cells inside the forward camera cone [min_visible_x_m, max_visible_x_m] and |angle| <= hfov/2
      are CELL_FREE up to the first obstacle hit along each angular ray, CELL_OCCUPIED at contact,
      and CELL_UNKNOWN behind obstacles or outside the camera FOV / near-chassis blind zone.
    """
    grid = np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8)
    half_fov = math.radians(hfov_deg * 0.5)

    # Project world obstacles into current robot body frame
    if world_obstacles_odom:
        obs_arr = _odom_to_body_xy(np.asarray(world_obstacles_odom, dtype=np.float64), robot_pose)
    else:
        obs_arr = np.empty((0, 2), dtype=np.float64)

    # Compute visible obstacle hits inside camera FOV
    in_fov_obs: list[tuple[int, int, float, float]] = []
    for lx, ly in obs_arr:
        ang = math.atan2(ly, lx)
        if min_visible_x_m <= lx <= max_visible_x_m and abs(ang) <= half_fov:
            ix = int(math.floor((lx - GRID_X_MIN_M) / CELL_SIZE_M))
            iy = int(math.floor((ly - GRID_Y_MIN_M) / CELL_SIZE_M))
            if 0 <= ix < GRID_CELLS and 0 <= iy < GRID_CELLS:
                in_fov_obs.append((ix, iy, math.hypot(lx, ly), ang))

    # Fill visible cone with CELL_FREE unless occluded behind a visible obstacle
    xs = GRID_X_MIN_M + (np.arange(GRID_CELLS, dtype=np.float64) + 0.5) * CELL_SIZE_M
    ys = GRID_Y_MIN_M + (np.arange(GRID_CELLS, dtype=np.float64) + 0.5) * CELL_SIZE_M
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    ang_grid = np.arctan2(yy, xx)
    rng_grid = np.hypot(xx, yy)
    in_cone = (xx >= min_visible_x_m) & (xx <= max_visible_x_m) & (np.abs(ang_grid) <= half_fov)

    occluded = np.zeros((GRID_CELLS, GRID_CELLS), dtype=bool)
    for _, _, r_hit, a_hit in in_fov_obs:
        occluded |= (np.abs(ang_grid - a_hit) <= 0.045) & (rng_grid > r_hit + 0.015)

    grid[in_cone & (~occluded)] = CELL_FREE
    for ix, iy, _, _ in in_fov_obs:
        grid[ix, iy] = CELL_OCCUPIED

    if extra_body_occupied:
        for bx, by in extra_body_occupied:
            ix = int(math.floor((bx - GRID_X_MIN_M) / CELL_SIZE_M))
            iy = int(math.floor((by - GRID_Y_MIN_M) / CELL_SIZE_M))
            if 0 <= ix < GRID_CELLS and 0 <= iy < GRID_CELLS:
                grid[ix, iy] = CELL_OCCUPIED

    occ_idx = np.argwhere(grid == CELL_OCCUPIED)
    if len(occ_idx) > 0:
        occ_xy = np.column_stack(
            (
                GRID_X_MIN_M + (occ_idx[:, 0].astype(np.float64) + 0.5) * CELL_SIZE_M,
                GRID_Y_MIN_M + (occ_idx[:, 1].astype(np.float64) + 0.5) * CELL_SIZE_M,
            )
        )
    else:
        occ_xy = np.empty((0, 2), dtype=np.float64)

    total = float(GRID_CELLS * GRID_CELLS)
    occ_count = int(len(occ_idx))
    free_count = int(np.count_nonzero(grid == CELL_FREE))
    unk_count = int(GRID_CELLS * GRID_CELLS - occ_count - free_count)
    return FreeSpaceGrid(
        grid=grid,
        occupied_xy=occ_xy,
        occupied_cells=occ_count,
        free_cells=free_count,
        unknown_cells=unk_count,
        free_ratio=round(free_count / total, 4),
        unknown_ratio=round(unk_count / total, 4),
        timestamp_mono=now,
        frame_count=frame_count,
        calibration_mode="homography",
        stale=False,
    )


def integrate_pose(
    pose: tuple[float, float, float],
    cmd_hub: tuple[int, int, int],
    dt_s: float,
) -> tuple[float, float, float]:
    """Advance odom pose (x, y, yaw) by one constant body-frame velocity step."""
    vx = cmd_hub[0] / 1000.0
    vy = cmd_hub[1] / 1000.0
    wz = cmd_hub[2] / 1000.0
    yaw_mid = pose[2] + 0.5 * wz * dt_s
    dx, dy = rotate(vx * dt_s, vy * dt_s, yaw_mid)
    return (pose[0] + dx, pose[1] + dy, wrap(pose[2] + wz * dt_s))


class TestLocalObstacleMemoryAndBlindSpot(unittest.TestCase):
    def _real_geometry(self) -> Geometry:
        return load_geometry(SRC_ROOT / "robot_geometry.json")

    def test_blind_spot_obstacle_retained_3_5s_blocks_right_turn_and_prunes_past_rear(self) -> None:
        """Reproduces runs 094550 & 094650: obstacle slips out of right FOV into blind zone."""
        geo = self._real_geometry()
        planner = LocalPlanner(geo)
        self.assertAlmostEqual(planner.memory.ttl_s, 3.5, places=6)
        self.assertAlmostEqual(planner.memory.max_radius_m, 1.2, places=6)

        # Stationary obstacle cluster ahead-right in odom at x=0.38..0.46 m, y=-0.16..-0.02 m
        right_obs_odom = [
            (ox, oy)
            for ox in (0.38, 0.40, 0.42, 0.44, 0.46)
            for oy in (-0.16, -0.13, -0.10, -0.07, -0.04, -0.02)
        ]
        traj_odom = [(0.15 * i, 0.0, 0.0) for i in range(1, 10)]

        # Step 1 (t=10.0s & 10.12s): Obstacle is visible across 2 consecutive camera frames ->
        # Frame 1 triggers left avoidance immediately (0 latency); Frame 2 promotes to 3.5s memory!
        pose0 = (0.0, 0.0, 0.0)
        grid0_f1 = make_fov_grid_from_world_obstacles(pose0, right_obs_odom, now=10.0, frame_count=1)
        self.assertGreater(grid0_f1.occupied_cells, 0)

        dec0 = planner.evaluate_local([(0.35, 0.0, 0.0)], grid0_f1, now=10.0, robot_pose=pose0)
        self.assertEqual(dec0.action, "ROLLOUT")
        self.assertIsNotNone(dec0.cmd)
        assert dec0.cmd is not None
        self.assertGreater(dec0.cmd[2], 0, msg="Must steer left (wz > 0) around right-center obstacle")
        self.assertEqual(planner.avoid_side, 1)
        self.assertEqual(dec0.memory_cells, 0, msg="1st frame alone must stay pending, not yet 3.5s memory")

        grid0_f2 = make_fov_grid_from_world_obstacles(pose0, right_obs_odom, now=10.12, frame_count=2)
        dec0_confirm = planner.evaluate_local([(0.35, 0.0, 0.0)], grid0_f2, now=10.12, robot_pose=pose0)
        self.assertEqual(dec0_confirm.action, "ROLLOUT")
        self.assertGreater(dec0_confirm.memory_cells, 0, msg="2nd consecutive frame must promote to memory")

        # Step 2 (t=11.2s, within 3.5s TTL): Robot avoided left & yawed left to pose=(0.24, 0.12, +0.28).
        # The obstacle at (0.38..0.46, -0.16..-0.02) is now beside the right flank outside the right
        # camera FOV / below the bottom mask (single-frame grid only sees 2 specks ahead at y~0.0).
        pose_blind = (0.24, 0.12, 0.28)
        grid_blind = make_fov_grid_from_world_obstacles(
            pose_blind,
            right_obs_odom,
            now=11.2,
            frame_count=3,
            extra_body_occupied=[(0.30, -0.02), (0.30, 0.0)],
        )
        # Single-frame grid only sees the 2 specks; right-flank obstacle is completely invisible!
        self.assertEqual(grid_blind.occupied_cells, 2)
        wps_pull_right = [(0.30, -0.04, -0.18)]

        # Verify a memoryless planner on this exact same frame falsely steers right (arc_050_r320)!
        memoryless_planner = LocalPlanner(geo)
        dec_naive = memoryless_planner.evaluate_local(
            wps_pull_right, grid_blind, now=11.2, robot_pose=pose_blind
        )
        self.assertEqual(dec_naive.action, "ROLLOUT")
        assert dec_naive.cmd is not None
        self.assertLess(dec_naive.cmd[2], 0, msg="Memoryless baseline expected to steer right into blind spot")

        # With LocalObstacleMemory, right-flank obstacle stays in memory and blocks right arcs!
        dec_blind = planner.evaluate_local(
            wps_pull_right, grid_blind, now=11.2, robot_pose=pose_blind
        )
        self.assertGreater(dec_blind.memory_cells, 2, msg="Right-flank obstacle must remain in memory")
        assert dec_blind.cmd is not None
        self.assertGreaterEqual(
            dec_blind.cmd[2],
            0,
            msg=f"Planner turned right ({dec_blind.chosen_primitive}) into blind-spot obstacle!",
        )

        # Verify ground-truth clearance against the observed obstacle voxels from Step 1
        seen_odom_obs = _odom_to_body_xy(grid0_f2.occupied_xy, (0.0, 0.0, 0.0))  # identity at pose0
        seen_in_blind_body = _odom_to_body_xy(seen_odom_obs, pose_blind)
        chosen_prim = next(p for p in DEFAULT_PRIMITIVES if p.name == dec_blind.chosen_primitive)
        true_clr = twist_clearance(
            seen_in_blind_body,
            planner.footprint,
            chosen_prim.vx_m_s * planner.horizon_s,
            chosen_prim.vy_m_s * planner.horizon_s,
            chosen_prim.wz_rad_s * planner.horizon_s,
        )
        self.assertGreaterEqual(true_clr, 0.0)

        # Step 3 (t=12.5s, still < 3.5s TTL): Robot advances to x=0.86 m so all remembered obstacles
        # (including the speck at x_odom~0.54 m) are at lx <= -0.31 m (past rear envelope) -> pruned!
        pose_past = (0.86, 0.05, 0.0)
        grid_past = make_fov_grid_from_world_obstacles(pose_past, [], now=12.5, frame_count=4)
        dec_past = planner.evaluate(traj_odom, pose_past, grid_past, now=12.5)
        self.assertEqual(dec_past.memory_cells, 0)

    def test_one_frame_noise_rejected_from_memory_while_two_frames_with_drift_promoted(self) -> None:
        """Phase 4.1: 1-frame floor noise must not become a 3.5 s ghost; 2 consecutive frames promote."""
        geo = self._real_geometry()
        mem = LocalObstacleMemory(geo)

        def unknown_grid(now_t: float, frame_no: int) -> FreeSpaceGrid:
            return FreeSpaceGrid(
                grid=np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8),
                occupied_xy=np.empty((0, 2), dtype=np.float64),
                occupied_cells=0,
                free_cells=0,
                unknown_cells=GRID_CELLS * GRID_CELLS,
                free_ratio=0.0,
                unknown_ratio=1.0,
                timestamp_mono=now_t,
                frame_count=frame_no,
                calibration_mode="homography",
                stale=False,
            )

        # 1. Single-frame noise speck at (0.44, 0.02), even if read on 2 control ticks (same camera frame)
        grid_noise = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [(0.44, 0.02)], now=5.0, frame_count=1)
        snap_tick1 = mem.update(grid_noise, (0.0, 0.0, 0.0), now=5.0)
        snap_tick2_same_frame = mem.update(grid_noise, (0.01, 0.0, 0.0), now=5.08)
        self.assertGreater(len(snap_tick1.occupied_xy), 0, msg="Current-frame points must still be active")
        self.assertEqual(snap_tick1.memory_cells, 0)
        self.assertEqual(snap_tick2_same_frame.memory_cells, 0, msg="Same camera frame must not self-promote")

        # Next camera frame is UNKNOWN (blind spot, no FREE clearing) -> 1-frame noise leaves 0 ghost!
        snap_after_noise = mem.update(unknown_grid(5.20, 2), (0.01, 0.0, 0.0), now=5.20)
        self.assertEqual(snap_after_noise.memory_cells, 0)
        self.assertEqual(len(snap_after_noise.occupied_xy), 0)

        # 2. Real obstacle seen in 2 consecutive camera frames with ~20 mm (1-voxel) odom drift -> promoted!
        g_real_1 = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [(0.50, 0.04)], now=6.0, frame_count=3)
        g_real_2 = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [(0.519, 0.058)], now=6.12, frame_count=4)
        self.assertEqual(mem.update(g_real_1, (0.0, 0.0, 0.0), now=6.0).memory_cells, 0)
        snap_promoted = mem.update(g_real_2, (0.0, 0.0, 0.0), now=6.12)
        self.assertGreaterEqual(snap_promoted.memory_cells, 1)

        # Retained across UNKNOWN blind-spot frames up to 3.5 s TTL
        snap_blind = mem.update(unknown_grid(8.50, 5), (0.0, 0.0, 0.0), now=8.50)
        self.assertGreaterEqual(snap_blind.memory_cells, 1)
        self.assertGreaterEqual(len(snap_blind.occupied_xy), 1)

    def test_free_space_clearing_no_ghost_and_ttl_radius_and_reset(self) -> None:
        geo = self._real_geometry()
        mem = LocalObstacleMemory(geo)

        obs_pts = [(0.50, 0.0), (0.50, 0.02), (0.52, 0.0)]
        grid_obs1 = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=20.0, frame_count=1)
        grid_obs2 = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=20.12, frame_count=2)
        mem.update(grid_obs1, (0.0, 0.0, 0.0), now=20.0)
        snap1 = mem.update(grid_obs2, (0.0, 0.0, 0.0), now=20.12)
        self.assertGreaterEqual(snap1.memory_cells, 2)

        # 1. Obstacle disappears in directly observed CELL_FREE floor -> immediately cleared (no ghost)
        grid_free = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=20.24, frame_count=3)
        self.assertEqual(grid_free.cell_state_at(0.50, 0.0), CELL_FREE)
        snap_cleared = mem.update(grid_free, (0.0, 0.0, 0.0), now=20.24)
        self.assertEqual(snap_cleared.memory_cells, 0)
        self.assertEqual(len(snap_cleared.occupied_xy), 0)

        # 2. Obstacle enters UNKNOWN blind spot -> kept up to TTL=3.5s, evicted right after 3.5s
        mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=29.88, frame_count=4),
            (0.0, 0.0, 0.0),
            now=29.88,
        )
        snap2 = mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=30.0, frame_count=5),
            (0.0, 0.0, 0.0),
            now=30.0,
        )
        self.assertGreaterEqual(snap2.memory_cells, 2)

        grid_all_unknown = FreeSpaceGrid(
            grid=np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8),
            occupied_xy=np.empty((0, 2), dtype=np.float64),
            occupied_cells=0,
            free_cells=0,
            unknown_cells=GRID_CELLS * GRID_CELLS,
            free_ratio=0.0,
            unknown_ratio=1.0,
            timestamp_mono=33.49,
            frame_count=6,
            calibration_mode="homography",
            stale=False,
        )
        snap_before_ttl = mem.update(grid_all_unknown, (0.0, 0.0, 0.0), now=33.49)
        self.assertGreaterEqual(snap_before_ttl.memory_cells, 2)
        self.assertGreaterEqual(len(snap_before_ttl.occupied_xy), 2)

        snap_after_ttl = mem.update(grid_all_unknown, (0.0, 0.0, 0.0), now=33.51)
        self.assertEqual(snap_after_ttl.memory_cells, 0)
        self.assertEqual(len(snap_after_ttl.occupied_xy), 0)
        self.assertAlmostEqual(MEMORY_TTL_S, 3.5, places=6)
        self.assertAlmostEqual(MEMORY_MAX_RADIUS_M, 1.2, places=6)

        # 3. Radius > 1.2 m bound evicts distant obstacles when robot moves away
        mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=39.88, frame_count=7),
            (0.0, 0.0, 0.0),
            now=39.88,
        )
        mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=40.0, frame_count=8),
            (0.0, 0.0, 0.0),
            now=40.0,
        )
        self.assertGreater(mem.cell_count, 0)
        # Robot at (-0.80, 0, 0) -> obstacle at x_odom=0.50 is 1.30 m away (> 1.2 m)
        snap_far = mem.update(grid_all_unknown, (-0.80, 0.0, 0.0), now=40.2)
        self.assertEqual(snap_far.memory_cells, 0)

        # 4. reset() clears everything immediately
        mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=49.88, frame_count=9),
            (0.0, 0.0, 0.0),
            now=49.88,
        )
        mem.update(
            make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=50.0, frame_count=10),
            (0.0, 0.0, 0.0),
            now=50.0,
        )
        self.assertGreater(mem.cell_count, 0)
        mem.reset()
        self.assertEqual(mem.cell_count, 0)


class TestSideCommitmentAndHysteresis(unittest.TestCase):
    def test_side_commitment_prevents_left_right_flip_and_4_tick_handback(self) -> None:
        self.assertEqual(HANDBACK_HYSTERESIS_TICKS, 4)
        self.assertAlmostEqual(SIDE_COMMIT_FLIP_WEIGHT, 0.35, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        planner_no_commit = LocalPlanner(geo, w_flip=0.0)

        # Symmetric obstacle centered at y=0.0 (cell centers -0.03, -0.01, +0.01, +0.03 m)
        obs_pts = [
            (x, y)
            for x in (0.35, 0.37, 0.39, 0.41)
            for y in (-0.03, -0.01, 0.01, 0.03)
        ]
        grid_obs1 = make_grid_from_occupied_points(obs_pts, now=10.0)

        # Tick 1: slight initial left preference -> both planners start left (avoid_side = +1)
        for pl in (planner, planner_no_commit):
            d1 = pl.evaluate_local([(0.30, 0.02, 0.05)], grid_obs1, now=10.0)
            self.assertEqual(d1.action, "ROLLOUT")
            self.assertEqual(pl.avoid_side, 1)
            assert d1.cmd is not None
            self.assertGreater(d1.cmd[2], 0)

        # Tick 2: 1-tick flicker to clear floor (reproducing 094650 t=76..78):
        # 4-tick hysteresis keeps rollout active, chooses straight_100 (prev_u=(0.10,0,0)),
        # while avoid_side stays +1!
        grid_flicker = make_grid_from_occupied_points([], now=10.08)
        for pl in (planner, planner_no_commit):
            d_flk = pl.evaluate_local([(0.30, 0.0, 0.0)], grid_flicker, now=10.08)
            self.assertEqual(d_flk.action, "ROLLOUT")
            self.assertEqual(d_flk.handback_count, 1)
            self.assertEqual(pl.avoid_side, 1)

        # Tick 3: Symmetric obstacle right ahead (x=0.19..0.23m, blocking straight_060/100) after an
        # intermediate straight step (prev_u=(0.08,0,0)), while LightNav pulls right (-0.05m, -0.20 rad):
        # Without w_flip (w_flip=0.0), planner flips RIGHT (wz < 0); with w_flip=0.35, stays LEFT (wz > 0)!
        planner.prev_u = (0.08, 0.0, 0.0)
        planner_no_commit.prev_u = (0.08, 0.0, 0.0)
        close_sym_obs = [
            (x, y)
            for x in (0.19, 0.21, 0.23)
            for y in (-0.03, -0.01, 0.01, 0.03)
        ]
        grid_obs2 = make_grid_from_occupied_points(close_sym_obs, now=10.16)
        d_flip_bad = planner_no_commit.evaluate_local([(0.30, -0.05, -0.20)], grid_obs2, now=10.16)
        assert d_flip_bad.cmd is not None
        self.assertLess(d_flip_bad.cmd[2], 0, msg="Baseline w_flip=0 expected to flip right")

        dec2 = planner.evaluate_local([(0.30, -0.05, -0.20)], grid_obs2, now=10.16)
        self.assertEqual(dec2.action, "ROLLOUT")
        self.assertEqual(planner.avoid_side, 1)
        assert dec2.cmd is not None
        self.assertGreater(
            dec2.cmd[2],
            0,
            msg=f"Side commitment failed: flipped to {dec2.chosen_primitive} despite avoid_side=+1",
        )

        # Now clear the obstacle in observed FREE space -> verify 4-tick hysteresis before P3 handback
        grid_clear = make_grid_from_occupied_points([], now=10.24)
        fwd_path = [(0.30, 0.0, 0.0)]

        for expected_hb in (1, 2, 3):
            dec_hb = planner.evaluate_local(fwd_path, grid_clear, now=10.16 + 0.08 * expected_hb)
            self.assertTrue(dec_hb.lightnav_safe)
            self.assertTrue(dec_hb.rollout_active)
            self.assertEqual(dec_hb.action, "ROLLOUT")
            self.assertEqual(dec_hb.handback_count, expected_hb)
            self.assertEqual(planner.avoid_side, 1)

        # 4th consecutive safe tick -> handback completes cleanly and resets avoid_side to 0
        dec_hb4 = planner.evaluate_local(fwd_path, grid_clear, now=10.56)
        self.assertTrue(dec_hb4.lightnav_safe)
        self.assertEqual(dec_hb4.action, "PASS_THROUGH")
        self.assertEqual(dec_hb4.active_layer, "P3_TRACKER")
        self.assertFalse(dec_hb4.rollout_active)
        self.assertEqual(dec_hb4.handback_count, 4)
        self.assertEqual(planner.avoid_side, 0)


class TestMultiObstacleSlalomAnd610mmCorridor(unittest.TestCase):
    def test_two_staggered_obstacles_closed_loop_slalom_zero_collisions(self) -> None:
        """Closed-loop simulation past 2 staggered obstacles (right then left) with realistic FOV."""
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        tracker = MecanumTracker()

        # Obstacle 1 at x=0.45..0.49, y=-0.25..-0.01 (right & center -> robot avoids left)
        obs1 = [(x, y) for x in (0.45, 0.47, 0.49) for y in (-0.25, -0.20, -0.15, -0.10, -0.05, -0.01)]
        # Obstacle 2 at x=1.15..1.19, y=+0.14..+0.35 (ahead-left -> robot later curves right)
        obs2 = [(x, y) for x in (1.15, 1.17, 1.19) for y in (0.14, 0.18, 0.22, 0.26, 0.30, 0.35)]
        all_world_obs = obs1 + obs2

        def lightnav_chunk_to_goal(
            cur_pose: tuple[float, float, float],
            target_xy: tuple[float, float] = (1.85, 0.0),
        ) -> tuple[tuple[float, float, float], ...]:
            gx, gy = rotate(target_xy[0] - cur_pose[0], target_xy[1] - cur_pose[1], -cur_pose[2])
            ang = max(-0.35, min(0.35, math.atan2(gy, max(0.15, gx))))
            wps_body = [
                (0.12 * i * math.cos(ang), 0.12 * i * math.sin(ang), ang * min(1.0, 0.35 * i))
                for i in range(1, 5)
            ]
            return world_trajectory(cur_pose, wps_body)

        pose = (0.0, 0.0, 0.0)
        dt = 0.08
        now = 100.0
        saw_left_avoid = False
        saw_right_avoid = False
        saw_blind_spot_memory = False

        for step in range(1, 260):
            now += dt
            traj_odom = lightnav_chunk_to_goal(pose)
            grid = make_fov_grid_from_world_obstacles(pose, all_world_obs, now=now, frame_count=step)
            dec = planner.evaluate(traj_odom, pose, grid, now=now)
            self.assertNotEqual(dec.action, "BLOCKED", msg=f"Unexpected LOCAL_BLOCKED at step={step}, pose={pose}")

            if dec.occupied_cells == 0 and dec.memory_cells > 0:
                saw_blind_spot_memory = True

            if dec.action == "ROLLOUT" and dec.cmd is not None:
                cmd = dec.cmd
                if cmd[2] > 0:
                    saw_left_avoid = True
                elif cmd[2] < 0:
                    saw_right_avoid = True
            else:
                cmd = tracker.compute(traj_odom, pose)

            pose = integrate_pose(pose, cmd, dt)

            # Assert strict Single-Margin collision-free clearance against ALL ground-truth obstacles
            body_obs = _odom_to_body_xy(np.asarray(all_world_obs, dtype=np.float64), pose)
            true_clr = twist_clearance(body_obs, planner.footprint, 0.0, 0.0, 0.0)
            self.assertGreaterEqual(
                true_clr,
                0.0,
                msg=f"Collision at step={step}, pose={pose}, true_clr={true_clr:.4f}",
            )

            if pose[0] >= 1.50:
                break

        self.assertGreaterEqual(pose[0], 1.50, msg=f"Robot did not pass both obstacles: final pose={pose}")
        self.assertTrue(saw_left_avoid, msg="Expected left avoidance around Obstacle #1")
        self.assertTrue(saw_right_avoid, msg="Expected right avoidance around Obstacle #2")
        self.assertTrue(saw_blind_spot_memory, msg="Expected blind-spot retention (occ=0, memory_cells>0)")

    def test_610mm_corridor_still_passes_with_obstacle_memory(self) -> None:
        # Conservative chassis upper bound (305 x 265 mm + 35 mm margin)
        geo = Geometry(
            circumference_mm=188,
            arm_mm=185,
            body_width_mm=305,
            body_length_mm=265,
            safety_margin_mm=35,
            geometry_estimated=False,
        )
        fp = SingleMarginFootprint.from_geometry(geo)
        planner = LocalPlanner(geo)
        fwd_path = [(0.15, 0.0, 0.0), (0.30, 0.0, 0.0), (0.45, 0.0, 0.0)]

        for idx, offset in enumerate((0.0, -0.040, 0.040), start=1):
            grid_610_f1 = make_corridor_grid(0.610, y_offset_m=offset)
            grid_610_f2 = make_corridor_grid(0.610, y_offset_m=offset)
            planner.evaluate_local(fwd_path, grid_610_f1, now=float(idx))
            dec = planner.evaluate_local(fwd_path, grid_610_f2, now=float(idx) + 0.12)
            self.assertEqual(dec.action, "PASS_THROUGH")
            self.assertTrue(dec.lightnav_safe)
            self.assertFalse(dec.rollout_active)
            self.assertGreater(dec.memory_cells, 0)
            clr = polyline_clearance(fwd_path, grid_610_f2.occupied_xy, fp)
            self.assertGreater(clr, 0.055)


class TestPhase41DebounceGhostPurgeSearchAndTerrain(unittest.TestCase):
    def test_entry_debounce_mild_boundary_needs_2_ticks_while_deep_intrusion_triggers_immediately(
        self,
    ) -> None:
        self.assertAlmostEqual(ENTRY_DEBOUNCE_CLEARANCE_M, -0.03, places=6)
        self.assertEqual(ENTRY_DEBOUNCE_TICKS, 2)

        # Conservative footprint: half_width_m = 0.1875, cell_radius = 0.010 -> y=0.190 gives ~ -0.0125 m
        geo = Geometry(188, 185, 305, 265, 35, False)
        planner = LocalPlanner(geo)
        fwd_path = [(0.15, 0.0, 0.0), (0.30, 0.0, 0.0)]

        grid_mild_1 = make_grid_from_occupied_points([(0.28, 0.185)], now=10.0)
        dec_m1 = planner.evaluate_local(fwd_path, grid_mild_1, now=10.0)
        self.assertFalse(dec_m1.lightnav_safe)
        self.assertIsNotNone(dec_m1.min_clearance_m)
        assert dec_m1.min_clearance_m is not None
        self.assertGreaterEqual(dec_m1.min_clearance_m, -0.03)
        self.assertLess(dec_m1.min_clearance_m, 0.0)
        self.assertEqual(dec_m1.action, "PASS_THROUGH", msg="1st mild tick must debounce in P3_TRACKER")
        self.assertFalse(dec_m1.rollout_active)

        # Transient 1-tick noise clears on tick 2 -> counter resets, zero rollout triggered!
        dec_clear = planner.evaluate_local(fwd_path, make_grid_from_occupied_points([], now=10.08), now=10.08)
        self.assertTrue(dec_clear.lightnav_safe)
        self.assertEqual(dec_clear.action, "PASS_THROUGH")
        self.assertFalse(dec_clear.rollout_active)

        # 2 consecutive mild ticks -> tick 1 holds P3, tick 2 activates P2_ROLLOUT!
        dec_2a = planner.evaluate_local(
            fwd_path, make_grid_from_occupied_points([(0.28, 0.185)], now=10.16), now=10.16
        )
        self.assertEqual(dec_2a.action, "PASS_THROUGH")
        self.assertFalse(dec_2a.rollout_active)

        dec_2b = planner.evaluate_local(
            fwd_path, make_grid_from_occupied_points([(0.28, 0.185)], now=10.24), now=10.24
        )
        self.assertEqual(dec_2b.action, "ROLLOUT", msg="2nd consecutive mild unsafe tick must enter ROLLOUT")
        self.assertTrue(dec_2b.rollout_active)

        # Deep intrusion (min_clearance_m ~ -0.0525 < -0.03 m) -> enters P2_ROLLOUT on TICK 1!
        planner.reset()
        grid_deep = make_grid_from_occupied_points([(0.42, 0.0), (0.42, 0.02), (0.42, -0.02)], now=20.0)
        dec_deep = planner.evaluate_local([(0.30, 0.0, 0.0)], grid_deep, now=20.0)
        assert dec_deep.min_clearance_m is not None
        self.assertLess(dec_deep.min_clearance_m, -0.03)
        self.assertEqual(dec_deep.action, "ROLLOUT", msg="Close obstacle (< -0.03 m) must enter ROLLOUT on tick 1")
        self.assertTrue(dec_deep.rollout_active)

    def test_standstill_ghost_purge_after_1s_when_live_camera_sees_zero_occupied(self) -> None:
        self.assertAlmostEqual(STANDSTILL_GHOST_PURGE_S, 1.0, places=6)
        self.assertAlmostEqual(STANDSTILL_GHOST_MAX_AGE_S, 1.2, places=6)

        geo = Geometry(188, 185, 305, 265, 35, False)
        planner = LocalPlanner(geo)
        fwd_path = [(0.25, 0.0, 0.0)]

        # Surround robot across 2 frames so voxels enter 3.5 s memory (seen_mono = 10.08)
        box_pts = [(0.21, iy * 0.02) for iy in range(-15, 16)] + [
            (ix * 0.02, s * 0.21) for ix in range(20) for s in (-1, 1)
        ]
        planner.evaluate_local(fwd_path, make_grid_from_occupied_points(box_pts, now=10.0), now=10.0)
        d_confirm = planner.evaluate_local(
            fwd_path, make_grid_from_occupied_points(box_pts, now=10.08), now=10.08
        )
        self.assertEqual(d_confirm.action, "BLOCKED")
        self.assertEqual(d_confirm.chosen_primitive, "standstill")
        self.assertGreater(d_confirm.memory_cells, 10)

        def empty_unknown_grid(now_t: float, frame_no: int) -> FreeSpaceGrid:
            return FreeSpaceGrid(
                grid=np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8),
                occupied_xy=np.empty((0, 2), dtype=np.float64),
                occupied_cells=0,
                free_cells=0,
                unknown_cells=GRID_CELLS * GRID_CELLS,
                free_ratio=0.0,
                unknown_ratio=1.0,
                timestamp_mono=now_t,
                frame_count=frame_no,
                calibration_mode="homography",
                stale=False,
            )

        # At t=10.80 (< 1.0 s in standstill): memory still holds ghost box
        d_hold = planner.evaluate_local(fwd_path, empty_unknown_grid(10.80, 3), now=10.80)
        self.assertEqual(d_hold.action, "BLOCKED")
        self.assertGreater(d_hold.memory_cells, 10)

        # At t=11.35 (> 1.0 s standstill AND ghost age > 1.2 s, occupied_cells == 0, not stale):
        # Purges > 1.2 s ghost memory and immediately escapes LOCAL_BLOCKED (instead of waiting 3.5 s)!
        d_escaped = planner.evaluate_local(fwd_path, empty_unknown_grid(11.35, 4), now=11.35)
        self.assertEqual(d_escaped.memory_cells, 0)
        self.assertNotEqual(d_escaped.action, "BLOCKED")
        self.assertIsNotNone(d_escaped.cmd)
        assert d_escaped.cmd is not None
        self.assertGreater(d_escaped.cmd[0], 0)

    def test_search_spin_direction_turns_back_to_target_after_left_or_right_avoidance(self) -> None:
        def make_pred(
            job_id: str,
            *,
            visible: bool,
            apos_id: int | None = None,
            waypoints: tuple[tuple[float, float, float], ...] = ((0.30, 0.0, 0.0),),
        ) -> LightNavPrediction:
            return LightNavPrediction(
                source="http_legacy",
                job_id=job_id,
                frame_seq=1,
                capture_mono=10.0,
                received_mono=10.05,
                stop=False,
                visible=visible,
                opos_id=410 if visible else 0,
                apos_id=apos_id,
                waypoints=waypoints,
            )

        # Case A (reproduces 07d620): Target seen at yaw=0.0, robot avoids LEFT (yaw=+0.57 rad,
        # avoid_side=+1), then loses visible for 4 frames (even with left-biased invisible waypoints):
        # Must spin RIGHT (wz < 0) back toward last_target_yaw_odom!
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(make_pred("vis0", visible=True, waypoints=((0.30, 0.0, 0.0),)), current_yaw=0.0, now=1.0)
        ctrl.record_avoid_side(+1)
        for k in range(1, 5):
            # Invisible predictions try to mislead left (+0.30 rad), as in 07d620 frame_seq=40044
            ctrl.on_prediction(
                make_pred(f"lost_l_{k}", visible=False, apos_id=1249, waypoints=((0.08, 0.02, 0.30),)),
                current_yaw=0.57,
                now=1.0 + 0.2 * k,
            )
        self.assertTrue(ctrl.active)
        cmd_after_left = ctrl.spin_command()
        self.assertIsNotNone(cmd_after_left)
        assert cmd_after_left is not None
        self.assertLess(cmd_after_left[2], 0, msg=f"Expected right spin (wz < 0) after left avoid, got {cmd_after_left}")

        # Case A2: Small yaw delta (|delta_yaw| < 0.08 rad) right after left avoidance (last_avoid_side=+1)
        # -> still spins RIGHT (-last_avoid_side -> wz < 0)!
        ctrl_small_l = InPlaceSearchController()
        ctrl_small_l.record_avoid_side(+1)
        ctrl_small_l.on_prediction(
            make_pred("vis_l_near", visible=True, waypoints=((0.30, 0.0, 0.0),)),
            current_yaw=0.55,
            now=2.0,
        )
        for k in range(1, 5):
            ctrl_small_l.on_prediction(
                make_pred(f"lost_ln_{k}", visible=False, apos_id=APOS_ROT_LEFT_ID),
                current_yaw=0.58,
                now=2.0 + 0.2 * k,
            )
        self.assertTrue(ctrl_small_l.active)
        assert ctrl_small_l.spin_command() is not None
        self.assertLess(ctrl_small_l.spin_command()[2], 0)  # type: ignore[index]

        # Case B: After RIGHT avoidance (yaw=-0.52 rad, avoid_side=-1) -> spins LEFT (wz > 0)!
        ctrl_r = InPlaceSearchController()
        ctrl_r.on_prediction(make_pred("vis_r0", visible=True, waypoints=((0.30, 0.0, 0.0),)), current_yaw=0.0, now=5.0)
        ctrl_r.record_avoid_side(-1)
        for k in range(1, 5):
            ctrl_r.on_prediction(
                make_pred(f"lost_r_{k}", visible=False, apos_id=APOS_ROT_RIGHT_ID, waypoints=((0.08, -0.02, -0.30),)),
                current_yaw=-0.52,
                now=5.0 + 0.2 * k,
            )
        self.assertTrue(ctrl_r.active)
        cmd_after_right = ctrl_r.spin_command()
        self.assertIsNotNone(cmd_after_right)
        assert cmd_after_right is not None
        self.assertGreater(
            cmd_after_right[2], 0, msg=f"Expected left spin (wz > 0) after right avoid, got {cmd_after_right}"
        )

        # Case C (reproduces ff769f): Target NEVER seen from session start -> preserves default direction
        ctrl_never = InPlaceSearchController()
        ctrl_never.on_prediction(
            make_pred("never_1", visible=False, apos_id=APOS_ROT_RIGHT_ID),
            current_yaw=0.0,
            now=10.0,
        )
        self.assertEqual(ctrl_never.spin_command(), (0, 0, -300))

    def test_turn_bind_to_terrain_arm_terrain_exit_fwd_rev_and_terrain_clear_wait_new_view(self) -> None:
        self.assertIn("TERRAIN_EXIT", velocity_stream.STATUS)
        self.assertAlmostEqual(velocity_stream.TERRAIN_EXIT_TIMEOUT_S, 4.0, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        freespace.set_grid_for_test(make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=time.monotonic()))

        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def driver() -> None:
            frame = 1
            bind_sent = False
            blocked_front_tested = False
            clear_sent = False
            clear_at = 0.0
            terrain_fwd_seen = 0
            terrain_rev_seen = 0
            wait_new_view_seen = 0

            while not done.is_set():
                now = time.monotonic()
                cmds = list(mock_pi.velocity_cmds)

                # Feed initial visible prediction; after TERRAIN_CLEAR, hold old capture_mono briefly
                # so WAIT_NEW_VIEW is exercised for several ticks before sending a fresh post-clear view!
                if not clear_sent:
                    freespace.set_grid_for_test(
                        make_fov_grid_from_world_obstacles(
                            (0.0, 0.0, 0.0),
                            [(0.22, -0.02), (0.22, 0.0), (0.22, 0.02)] if blocked_front_tested else [],
                            now=now,
                            frame_count=frame,
                        )
                    )
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"tb_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.30, 0.0, 0.25]],
                        ),
                    )
                elif wait_new_view_seen < 3:
                    # Keep plan older than clear_at so ControlLoop holds WAIT_NEW_VIEW ([0, 0, 0])
                    wait_new_view_seen += 1
                elif wait_new_view_seen < 7:
                    # Deliver fresh view captured AFTER TERRAIN_CLEAR -> resumes FOLLOW!
                    freespace.set_grid_for_test(
                        make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                    )
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"post_clear_{frame}",
                            frame_seq=frame,
                            capture_mono=max(now - 0.01, clear_at + 0.02),
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.35, 0.0, 0.0]],
                        ),
                    )
                    wait_new_view_seen += 1
                else:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="tb_stop",
                            frame_seq=frame,
                            capture_mono=now - 0.01,
                            stop=True,
                            visible=True,
                            opos_id=412,
                            apos_id=1299,
                        ),
                    )
                    break

                if not bind_sent and len(cmds) >= 3:
                    bind_sent = True
                    mock_pi._emit_line(f"TURN_BIND,{cmds[-1][1]},RR,456,50")
                elif bind_sent and not clear_sent:
                    for _, _, vx, vy, wz in cmds[-2:]:
                        if (vx, vy, wz) == (60, 0, 0):
                            terrain_fwd_seen += 1
                        elif (vx, vy, wz) == (-60, 0, 0):
                            terrain_rev_seen += 1
                    if terrain_fwd_seen >= 2 and not blocked_front_tested:
                        blocked_front_tested = True
                    if blocked_front_tested and terrain_rev_seen >= 2:
                        clear_sent = True
                        clear_at = time.monotonic()
                        mock_pi._emit_line(f"TERRAIN_CLEAR,{cmds[-1][1]},86")

                frame += 1
                time.sleep(0.02)

        t_drv = Thread(target=driver, daemon=True)
        t_drv.start()
        stdout_buf = io.StringIO()
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(stdout_buf):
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
                    loop_kwargs={"period_s": 0.02},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_drv.join(timeout=1.5)

        ticks = [r for r in records if r["event"] == "control_tick"]
        modes = [t["mode"] for t in ticks]
        self.assertIn("TERRAIN_ARM", modes)
        self.assertIn("TERRAIN_EXIT", modes)
        self.assertIn("WAIT_NEW_VIEW", modes)

        arm_indices = [i for i, t in enumerate(ticks) if t["mode"] == "TERRAIN_ARM"]
        self.assertEqual(len(arm_indices), 1, msg=f"Expected 1 TERRAIN_ARM tick, got {len(arm_indices)}")
        self.assertEqual(ticks[arm_indices[0]]["cmd_sent"], [0, 0, 0])

        exit_ticks = [t for t in ticks if t["mode"] == "TERRAIN_EXIT"]
        self.assertGreaterEqual(len(exit_ticks), 2)
        for et in exit_ticks:
            self.assertEqual(et["cmd_sent"][1], 0, msg=f"TERRAIN_EXIT must enforce vy == 0: {et}")
            self.assertEqual(et["cmd_sent"][2], 0, msg=f"TERRAIN_EXIT must enforce wz == 0: {et}")
        self.assertTrue(any(et["cmd_sent"] == [60, 0, 0] for et in exit_ticks), msg="Expected [60, 0, 0] when clear")
        self.assertTrue(
            any(et["cmd_sent"] == [-60, 0, 0] for et in exit_ticks),
            msg="Expected [-60, 0, 0] when front blocked",
        )

        # Verify ordering: TERRAIN_ARM -> TERRAIN_EXIT -> WAIT_NEW_VIEW -> FOLLOW -> AI_STOP_CHECK
        first_exit = next(i for i, t in enumerate(ticks) if t["mode"] == "TERRAIN_EXIT")
        first_wait_view = next(i for i, t in enumerate(ticks) if i > first_exit and t["mode"] == "WAIT_NEW_VIEW")
        resumed_follow = [i for i, t in enumerate(ticks) if i > first_wait_view and t["mode"].startswith("FOLLOW")]
        self.assertGreater(first_exit, arm_indices[0])
        self.assertGreater(first_wait_view, first_exit)
        self.assertEqual(ticks[first_wait_view]["cmd_sent"], [0, 0, 0])
        self.assertGreaterEqual(len(resumed_follow), 1, msg="Expected robot to resume FOLLOW after WAIT_NEW_VIEW")
        self.assertIn(velocity_stream.STATUS["TERRAIN_EXIT"], stdout_buf.getvalue())

    def test_terrain_exit_timeout_4s_and_motion_stall_watchdog_3_5s(self) -> None:
        self.assertAlmostEqual(velocity_stream.TERRAIN_EXIT_TIMEOUT_S, 4.0, places=6)
        self.assertAlmostEqual(velocity_stream.MOTION_STALL_WINDOW_S, 3.5, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        freespace.set_grid_for_test(make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=time.monotonic()))

        # 1. Verify exact > 3.5 s motion_stall_watchdog threshold directly on ControlLoop
        log_buf = io.StringIO()
        mock_pi_unit = MockPiProcess(odom_period_s=0.05)
        try:
            from queue import SimpleQueue

            loop = velocity_stream.ControlLoop(
                mock_pi_unit,
                SimpleQueue(),
                client,
                geo,
                IDENTITY,
                log_buf,
                lambda: None,
                freespace=freespace,
                projection=proj,
            )
            self.assertAlmostEqual(loop.terrain_exit_timeout_s, 4.0, places=6)
            self.assertAlmostEqual(loop.motion_stall_window_s, 3.5, places=6)

            # Excluded modes (WAIT / WAIT_NEW_VIEW / AI_STOP_CHECK) must never trigger stall watchdog
            loop._check_motion_stall_watchdog((100, 0, 0), (0.0, 0.0, 0.0), "WAIT", 100.0)
            loop._check_motion_stall_watchdog((100, 0, 0), (0.0, 0.0, 0.0), "WAIT", 105.0)
            self.assertEqual(log_buf.getvalue(), "")

            # Active FOLLOW command with frozen pose (< 5 mm, < 0.03 rad) for > 3.5 s logs event!
            loop.terrain_exit_active = True
            loop._check_motion_stall_watchdog((60, 0, 0), (0.10, 0.20, 0.30), "TERRAIN_EXIT", 200.0)
            loop._check_motion_stall_watchdog((60, 0, 0), (0.101, 0.201, 0.305), "TERRAIN_EXIT", 203.4)
            self.assertEqual(log_buf.getvalue(), "", msg="Must not fire before 3.5 s")

            loop._check_motion_stall_watchdog((60, 0, 0), (0.102, 0.201, 0.310), "TERRAIN_EXIT", 203.6)
            stall_events = [
                velocity_stream.json.loads(line)
                for line in log_buf.getvalue().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(stall_events), 1)
            self.assertEqual(stall_events[0]["event"], "motion_stall_watchdog")
            self.assertEqual(stall_events[0]["mode"], "TERRAIN_EXIT")
            self.assertEqual(stall_events[0]["cmd_sent"], [60, 0, 0])
            self.assertTrue(stall_events[0]["terrain_exit_active"])
        finally:
            mock_pi_unit.stdin.close()
            mock_pi_unit.stdout.close()
            mock_pi_unit.kill()

        # 2. End-to-end _run_stream verification of terrain_exit_timeout + motion_stall_watchdog JSONL
        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def feeder() -> None:
            frame = 1
            bind_emitted = False
            started_at = time.monotonic()
            while not done.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                )
                if not bind_emitted and len(mock_pi.velocity_cmds) >= 2:
                    bind_emitted = True
                    mock_pi._emit_line(f"TURN_BIND,{mock_pi.velocity_cmds[-1][1]},RR,456,50")

                if (now - started_at) < 0.75:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"to_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.35, 0.0, 0.0]],
                        ),
                    )
                else:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="to_stop",
                            frame_seq=frame,
                            capture_mono=now - 0.01,
                            stop=True,
                            visible=True,
                            opos_id=412,
                            apos_id=1299,
                        ),
                    )
                    break
                frame += 1
                time.sleep(0.02)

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
                    loop_kwargs={
                        "period_s": 0.02,
                        "terrain_exit_timeout_s": 0.28,
                        "motion_stall_window_s": 0.22,
                    },
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_feed.join(timeout=1.5)

        to_events = [r for r in records if r["event"] == "terrain_exit_timeout"]
        self.assertEqual(len(to_events), 1, msg="Expected terrain_exit_timeout JSONL event")

        # Tick immediately coinciding with terrain_exit_timeout must emit [0, 0, 0] and release TERRAIN_EXIT
        to_tick_no = to_events[0]["tick"]
        timeout_ticks = [
            r for r in records if r["event"] == "control_tick" and r["tick"] == to_tick_no
        ]
        self.assertEqual(len(timeout_ticks), 1)
        self.assertEqual(timeout_ticks[0]["mode"], "TERRAIN_EXIT")
        self.assertEqual(timeout_ticks[0]["cmd_sent"], [0, 0, 0])

        after_to_modes = [
            r["mode"]
            for r in records
            if r["event"] == "control_tick" and r["tick"] > to_tick_no
        ]
        self.assertTrue(any(m.startswith("FOLLOW") for m in after_to_modes))

        watchdog_events = [r for r in records if r["event"] == "motion_stall_watchdog"]
        self.assertGreaterEqual(len(watchdog_events), 1)
        self.assertIn("mode", watchdog_events[0])
        self.assertIn("cmd_sent", watchdog_events[0])
        self.assertIn("terrain_exit_active", watchdog_events[0])


class TestPhase4EndToEndAndR22Cleanup(unittest.TestCase):
    def test_seven_legacy_r22_files_deleted_and_no_references_remain(self) -> None:
        pc_dir = SRC_ROOT / "pc"
        for filename in LEGACY_R22_MODULES:
            self.assertFalse(
                (pc_dir / filename).exists(),
                msg=f"Legacy R22 file still exists: {pc_dir / filename}",
            )

        for py_file in SRC_ROOT.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for filename in LEGACY_R22_MODULES:
                stem = filename[:-3]
                self.assertNotIn(stem, content, msg=f"Found legacy reference '{stem}' in {py_file}")

    def test_end_to_end_vla_dev_phase4_logs_memory_cells_and_resets_on_ai_stop(self) -> None:
        self.assertEqual(velocity_stream.PC_BUILD, "VLA_DEV_PHASE4_1")
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        planner = LocalPlanner(geo)

        obs_pts = [(0.36, y) for y in (-0.08, -0.04, 0.0, 0.04)]
        grid_obs = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=time.monotonic(), frame_count=1)
        freespace.set_grid_for_test(grid_obs)

        mock_pi = MockPiProcess(odom_period_s=0.015)
        done = Event()

        def feeder() -> None:
            frame = 1
            while not done.is_set():
                now = time.monotonic()
                n_cmds = len(mock_pi.velocity_cmds)
                if n_cmds < 4:
                    # Obstacle directly visible
                    freespace.set_grid_for_test(
                        make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=now, frame_count=frame)
                    )
                else:
                    # Obstacle slips into UNKNOWN blind spot (occupied_cells == 0 in single frame)
                    freespace.set_grid_for_test(
                        FreeSpaceGrid(
                            grid=np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8),
                            occupied_xy=np.empty((0, 2), dtype=np.float64),
                            occupied_cells=0,
                            free_cells=0,
                            unknown_cells=GRID_CELLS * GRID_CELLS,
                            free_ratio=0.0,
                            unknown_ratio=1.0,
                            timestamp_mono=now,
                            frame_count=frame,
                            calibration_mode="homography",
                            stale=False,
                        )
                    )

                if n_cmds < 9:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"p4_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.30, 0.0, 0.0]],
                        ),
                    )
                else:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="p4_ai_stop",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=True,
                            visible=True,
                            opos_id=412,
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
                    loop_kwargs={"period_s": 0.025, "planner": planner},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_feed.join(timeout=1.0)

        start_rec = [r for r in records if r["event"] == "session_start"][0]
        self.assertEqual(start_rec["pc_build"], "VLA_DEV_PHASE4_1")

        safety_recs = [r for r in records if r["event"] == "safety_eval"]
        self.assertGreaterEqual(len(safety_recs), 5)
        for s_rec in safety_recs:
            self.assertIn("memory_cells", s_rec)

        # Verify blind-spot ticks had occupied_cells == 0 in raw grid YET memory_cells > 0 in memory!
        blind_mem_recs = [
            s for s in safety_recs if s["occupied_cells"] == 0 and s["memory_cells"] > 0
        ]
        self.assertGreaterEqual(
            len(blind_mem_recs),
            1,
            msg="Expected safety_eval records where raw occupied_cells=0 while memory_cells>0",
        )

        # Verify P1 AI_STOP wiped LocalObstacleMemory & avoid_side and emitted zero velocity
        self.assertEqual(planner.memory.cell_count, 0)
        self.assertEqual(planner.avoid_side, 0)
        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)


if __name__ == "__main__":
    unittest.main(verbosity=2)
