"""Phase 4 / Phase 4.1 / Phase 4.2 / Phase 4.3 automated unit & mock integration tests.

Covers:
1. LocalObstacleMemory: 2-consecutive-frame promotion filter (1-frame floor noise rejected from
   3.5 s memory while active on current tick; 2 consecutive frames with 1-voxel drift promoted),
   out-of-FOV / lateral blind-spot retention (TTL = 3.5 s, radius <= 1.2 m), free-space clearing,
   and rear-pass pruning.
2. Entry debounce (-0.03 <= min_clearance_m < 0.0 requires 2 ticks; < -0.03 enters P2_ROLLOUT on
   tick 1) and standstill ghost purge (> 1.0 s standstill with occupied_cells == 0 purges > 1.2 s).
3. Hub R17_DIRECTIONAL_EXIT sign lock (Phase 4.2): TURN_BIND -> 1 tick TERRAIN_ARM ([0,0,0]) ->
   TERRAIN_EXIT sign locked once (0.16 m check, TERRAIN_AXIS sync, 0.036 m / -0.05 m near-collision
   hold without sign reversal) -> TERRAIN_CLEAR -> WAIT_NEW_VIEW -> resume, plus 4.0 s timeout.
4. Search clock pause during Hub unlock (TERRAIN_ARM / TERRAIN_EXIT / WAIT_NEW_VIEW) and Active
   Exploration (`SEARCH_SPIN` <-> `EXPLORE_MOVE`, 320 deg / 30 s, 1.1 m / 12 s / 3 s blocked,
   3 cycles, 105 s total, 25 s spin_stuck guard, `explore_phase_change` JSONL).
5. Side Commitment (w_flip = 0.35, 4-tick handback), 610 mm corridor PASS_THROUGH, 2-obstacle
   closed-loop slalom with zero collisions, and VLA_DEV_PHASE4_2 end-to-end verification.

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
    rgb_to_lab,
    score_forward_corridor,
)
from pc.local_planner import (  # noqa: E402
    CLOSE_OBSTACLE_TURN_CLR_M,
    DEFAULT_PRIMITIVES,
    ENTRY_DEBOUNCE_CLEARANCE_M,
    ENTRY_DEBOUNCE_TICKS,
    HANDBACK_HYSTERESIS_TICKS,
    MECANUM_DIAGONAL_PRIMITIVES,
    ROLLING_TURN_MIN_CHECK_DIST_M,
    ROLLING_TURN_MIN_CLEARANCE_M,
    SIDE_COMMIT_FLIP_WEIGHT,
    STANDSTILL_GHOST_MAX_AGE_S,
    STANDSTILL_GHOST_PURGE_S,
    TERRAIN_EXIT_CHECK_DIST_M,
    TERRAIN_EXIT_GUARD_DIST_M,
    TERRAIN_EXIT_HARD_STOP_CLEARANCE_M,
    TERRAIN_EXIT_VX_MM_S,
    LocalPlanner,
)
from pc.mecanum_tracker import (  # noqa: E402
    APOS_ROT_LEFT_ID,
    APOS_ROT_RIGHT_ID,
    EXPLORE_ALIGN_MIN_TURN_RAD,
    EXPLORE_ALIGN_TIMEOUT_S,
    EXPLORE_ALIGN_TOL_RAD,
    EXPLORE_BLOCKED_TIMEOUT_S,
    EXPLORE_MAX_CYCLES,
    EXPLORE_MOVE_MAX_DURATION_S,
    EXPLORE_MOVE_TARGET_DIST_M,
    EXPLORE_NO_PROGRESS_MIN_DIST_M,
    EXPLORE_NO_PROGRESS_TIMEOUT_S,
    SEARCH_FULL_SWEEP_DEG,
    SEARCH_SPIN_CYCLE_TIMEOUT_S,
    SEARCH_SPIN_MRAD_S,
    SEARCH_STUCK_MIN_SWEEP_DEG,
    SEARCH_TIMEOUT_S,
    SEARCH_TOTAL_TIMEOUT_S,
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
from tests.test_phase3 import (  # noqa: E402
    make_corridor_grid,
    make_grid_from_occupied_points,
    make_synthetic_pinhole_camera,
)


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
        self.assertAlmostEqual(SIDE_COMMIT_FLIP_WEIGHT, 1.20, places=6)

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

    def test_turn_bind_terrain_exit_sign_locked_forward_hold_and_clear(self) -> None:
        """Phase 4.2 (reproduces 8271bb): forward sign locked on tick 1; mild obstacle keeps +60;
        hard near obstacle (< -0.05 on 0.036 m guard) holds [0,0,0] and NEVER flips to [-60,0,0].
        """
        self.assertIn("TERRAIN_EXIT", velocity_stream.STATUS)
        self.assertAlmostEqual(velocity_stream.TERRAIN_EXIT_TIMEOUT_S, 5.0, places=6)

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
            axis_sent = False
            mild_front_tested = False
            deep_front_tested = False
            clear_sent = False
            clear_at = 0.0
            terrain_fwd_seen = 0
            terrain_mild_fwd_seen = 0
            terrain_hold_seen = 0
            wait_new_view_seen = 0

            while not done.is_set():
                now = time.monotonic()
                cmds = list(mock_pi.velocity_cmds)
                cur_ticks = tuple(mock_pi.ticks)
                avg_ticks = sum(cur_ticks) / 4.0
                est_x = (avg_ticks / 360.0) * (geo.circumference_mm / 1000.0)

                if not clear_sent:
                    if deep_front_tested:
                        # Deep near-bumper obstacle inside 0.036 m guard (< -0.05 clearance)
                        obs_odom = [(est_x + 0.13, -0.02), (est_x + 0.13, 0.0), (est_x + 0.13, 0.02)]
                        freespace.set_grid_for_test(
                            make_grid_from_occupied_points(
                                [(0.13, -0.02), (0.13, 0.0), (0.13, 0.02)], now=now
                            )
                        )
                    elif mild_front_tested:
                        # Mild obstacle (~0.24 m ahead: would have flipped to -60 in Phase 4.1,
                        # but clearance > -0.05 on 0.036 m guard -> keeps +60!)
                        obs_odom = [(est_x + 0.24, -0.02), (est_x + 0.24, 0.0), (est_x + 0.24, 0.02)]
                        freespace.set_grid_for_test(
                            make_fov_grid_from_world_obstacles(
                                (est_x, 0.0, 0.0), obs_odom, now=now, frame_count=frame
                            )
                        )
                    else:
                        freespace.set_grid_for_test(
                            make_fov_grid_from_world_obstacles(
                                (est_x, 0.0, 0.0), [], now=now, frame_count=frame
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
                    wait_new_view_seen += 1
                elif wait_new_view_seen < 9:
                    # make_grid_from_occupied_points([]) fills observed CELL_FREE down to x=0.13 m so
                    # the close test obstacle is immediately cleared from LocalObstacleMemory!
                    freespace.set_grid_for_test(make_grid_from_occupied_points([], now=now))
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
                    for _, seq_no, vx, vy, wz in cmds[-2:]:
                        if (vx, vy, wz) == (85, 0, 0):
                            if not axis_sent:
                                axis_sent = True
                                mock_pi._emit_line(f"TERRAIN_AXIS,{seq_no},85,0")
                            if not mild_front_tested:
                                terrain_fwd_seen += 1
                            elif not deep_front_tested:
                                terrain_mild_fwd_seen += 1
                        elif deep_front_tested and (vx, vy, wz) == (0, 0, 0):
                            terrain_hold_seen += 1
                    if terrain_fwd_seen >= 2 and not mild_front_tested:
                        mild_front_tested = True
                    if mild_front_tested and terrain_mild_fwd_seen >= 2 and not deep_front_tested:
                        deep_front_tested = True
                    if deep_front_tested and terrain_hold_seen >= 2:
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
        self.assertGreaterEqual(len(exit_ticks), 3)
        for et in exit_ticks:
            self.assertEqual(et["cmd_sent"][1], 0, msg=f"TERRAIN_EXIT must enforce vy == 0: {et}")
            self.assertEqual(et["cmd_sent"][2], 0, msg=f"TERRAIN_EXIT must enforce wz == 0: {et}")
            self.assertGreaterEqual(
                et["cmd_sent"][0],
                0,
                msg=f"Forward-locked TERRAIN_EXIT must NEVER flip negative: {et}",
            )
        self.assertTrue(any(et["cmd_sent"] == [85, 0, 0] for et in exit_ticks), msg="Expected [85, 0, 0]")
        self.assertTrue(
            any(et["cmd_sent"] == [0, 0, 0] for et in exit_ticks),
            msg="Expected safe [0, 0, 0] hold on deep front intrusion (< -0.02 m)",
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

    def test_terrain_exit_timeout_5s_retry_and_lock_timeout_and_stall_watchdog(self) -> None:
        self.assertAlmostEqual(velocity_stream.TERRAIN_EXIT_TIMEOUT_S, 5.0, places=6)
        self.assertEqual(velocity_stream.TERRAIN_EXIT_MAX_RETRIES, 1)
        self.assertIn("TERRAIN_LOCK_TIMEOUT", velocity_stream.BLOCKED_TEXT)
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
            self.assertAlmostEqual(loop.terrain_exit_timeout_s, 5.0, places=6)
            self.assertEqual(loop.terrain_exit_max_retries, 1)
            self.assertAlmostEqual(loop.motion_stall_window_s, 3.5, places=6)

            # Excluded modes (WAIT / WAIT_NEW_VIEW / AI_STOP_CHECK) must never trigger stall watchdog
            loop._check_motion_stall_watchdog((100, 0, 0), (0.0, 0.0, 0.0), "WAIT", 100.0)
            loop._check_motion_stall_watchdog((100, 0, 0), (0.0, 0.0, 0.0), "WAIT", 105.0)
            self.assertEqual(log_buf.getvalue(), "")

            # Active TERRAIN_EXIT command with frozen pose (< 5 mm, < 0.03 rad) for > 3.5 s logs event!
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

        # 2. End-to-end Scenario A: 1st timeout re-arms (`terrain_exit_retry`), then Hub emits TERRAIN_CLEAR -> recovers!
        mock_pi_retry_ok = MockPiProcess(odom_period_s=0.012)
        done_ok = Event()

        def feeder_retry_ok() -> None:
            frame = 1
            bind_emitted = False
            clear_emitted = False
            clear_at = 0.0
            zero_arms_after_bind = 0
            fwd_after_retry = 0
            last_seq = 0
            post_clear_frames = 0

            while not done_ok.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                )
                cmds = list(mock_pi_retry_ok.velocity_cmds)
                if not bind_emitted and len(cmds) >= 2:
                    bind_emitted = True
                    last_seq = cmds[-1][1]
                    mock_pi_retry_ok._emit_line(f"TURN_BIND,{last_seq},RR,456,50")
                elif bind_emitted and not clear_emitted:
                    for _, seq_no, vx, vy, wz in cmds:
                        if seq_no <= last_seq:
                            continue
                        last_seq = seq_no
                        if (vx, vy, wz) == (0, 0, 0):
                            zero_arms_after_bind += 1
                        elif zero_arms_after_bind >= 2 and (vx, vy, wz) == (85, 0, 0):
                            fwd_after_retry += 1
                    if fwd_after_retry >= 2:
                        clear_emitted = True
                        clear_at = time.monotonic()
                        mock_pi_retry_ok._emit_line(f"TERRAIN_CLEAR,{cmds[-1][1]},90,82")

                if not clear_emitted or post_clear_frames < 5:
                    if clear_emitted:
                        post_clear_frames += 1
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"retry_ok_{frame}",
                            frame_seq=frame,
                            capture_mono=max(now - 0.01, clear_at + 0.02) if clear_emitted else (now - 0.02),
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
                            job_id="retry_ok_stop",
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

        t_ok = Thread(target=feeder_retry_ok, daemon=True)
        t_ok.start()
        try:
            with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
                log_ok = velocity_stream._run_stream(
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
                    process_factory=lambda _cmd: mock_pi_retry_ok,
                    loop_kwargs={
                        "period_s": 0.02,
                        "terrain_exit_timeout_s": 0.18,
                    },
                )
                records_ok = read_jsonl(log_ok)
        finally:
            done_ok.set()
            t_ok.join(timeout=1.5)

        retry_ok_events = [r for r in records_ok if r["event"] == "terrain_exit_retry"]
        self.assertEqual(len(retry_ok_events), 1, msg="Expected 1 terrain_exit_retry before TERRAIN_CLEAR")
        self.assertEqual([r for r in records_ok if r["event"] == "terrain_exit_timeout"], [])
        retry_tick = retry_ok_events[0]["tick"]
        post_clear_modes = [
            r["mode"] for r in records_ok if r["event"] == "control_tick" and r["tick"] > retry_tick
        ]
        self.assertIn("TERRAIN_EXIT", post_clear_modes)
        self.assertTrue(any(m.startswith("FOLLOW") for m in post_clear_modes))

        # 3. End-to-end Scenario B (fixes c07c0e / f1bf58 / 52695f): Hub NEVER emits TERRAIN_CLEAR ->
        # re-arms 1x (`terrain_exit_retry`), then terminates cleanly with `TERRAIN_LOCK_TIMEOUT`
        # instead of abandoning Hub into frozen LOCAL_AVOID / SEARCH_SPIN!
        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def feeder() -> None:
            frame = 1
            bind_emitted = False
            while not done.is_set():
                now = time.monotonic()
                # Freeze ticks once bound so motion_stall_watchdog also fires
                if bind_emitted:
                    with mock_pi._lock:
                        mock_pi.ticks = [0, 0, 0, 0]
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                )
                if not bind_emitted and len(mock_pi.velocity_cmds) >= 2:
                    bind_emitted = True
                    mock_pi._emit_line(f"TURN_BIND,{mock_pi.velocity_cmds[-1][1]},RR,456,50")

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
                frame += 1
                time.sleep(0.02)

        t_feed = Thread(target=feeder, daemon=True)
        t_feed.start()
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
                        loop_kwargs={
                            "period_s": 0.02,
                            "terrain_exit_timeout_s": 0.22,
                            "motion_stall_window_s": 0.14,
                        },
                    )
                self.assertIn("TERRAIN_LOCK_TIMEOUT", str(ctx.exception))
                log_files = list(Path(td).glob("velocity_*.jsonl"))
                self.assertEqual(len(log_files), 1)
                records = read_jsonl(log_files[0])
        finally:
            done.set()
            t_feed.join(timeout=1.5)

        retry_events = [r for r in records if r["event"] == "terrain_exit_retry"]
        self.assertEqual(len(retry_events), 1, msg="Expected exactly 1 terrain_exit_retry event")
        self.assertEqual(retry_events[0]["retry"], 1)

        to_events = [r for r in records if r["event"] == "terrain_exit_timeout"]
        self.assertEqual(len(to_events), 1, msg="Expected terrain_exit_timeout JSONL event after retry")
        self.assertEqual(to_events[0]["retries"], 1)

        # Final tick coinciding with terrain_exit_timeout must emit [0, 0, 0] and terminate session
        to_tick_no = to_events[0]["tick"]
        timeout_ticks = [
            r for r in records if r["event"] == "control_tick" and r["tick"] == to_tick_no
        ]
        self.assertEqual(len(timeout_ticks), 1)
        self.assertEqual(timeout_ticks[0]["mode"], "TERRAIN_EXIT")
        self.assertEqual(timeout_ticks[0]["cmd_sent"], [0, 0, 0])
        self.assertEqual(
            [r for r in records if r["event"] == "control_tick" and r["tick"] > to_tick_no],
            [],
            msg="Must NOT release into FOLLOW / LOCAL_AVOID / SEARCH_SPIN without TERRAIN_CLEAR",
        )

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "TERRAIN_LOCK_TIMEOUT")
        self.assertTrue(end_rec["stop_confirmed"])
        self.assertEqual(mock_pi.velocity_cmds[-1][2:5], ZERO)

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
        self.assertEqual(velocity_stream.PC_BUILD, "VLA_DEV_PHASE6_6")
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
        self.assertEqual(start_rec["pc_build"], "VLA_DEV_PHASE6_6")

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


class TestPhase42TerrainSignPauseClockAndExplore(unittest.TestCase):
    def _make_pred(
        self,
        job_id: str,
        *,
        visible: bool | None = False,
        stop: bool = False,
        opos_id: int | None = 0,
        apos_id: int | None = APOS_ROT_LEFT_ID,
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

    def test_phase43_constants_and_terrain_exit_forward_only_sign_matrix(self) -> None:
        self.assertEqual(velocity_stream.PC_BUILD, "VLA_DEV_PHASE6_6")
        self.assertIn("EXPLORE_MOVE", velocity_stream.STATUS)
        self.assertIn("TERRAIN_LOCK_TIMEOUT", velocity_stream.BLOCKED_TEXT)
        self.assertEqual(
            velocity_stream.STATUS["EXPLORE_MOVE"],
            "Đang di chuyển thăm dò sang góc nhìn mới để tìm mục tiêu",
        )
        self.assertEqual(
            velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY,
            ((0.25, 0.0, 0.0), (0.50, 0.0, 0.0), (0.75, 0.0, 0.0), (1.00, 0.0, 0.0)),
        )
        self.assertEqual(TERRAIN_EXIT_VX_MM_S, 85)
        self.assertEqual(velocity_stream.TERRAIN_EXIT_VX_MM_S, 85)
        self.assertAlmostEqual(TERRAIN_EXIT_CHECK_DIST_M, 0.16, places=6)
        self.assertAlmostEqual(TERRAIN_EXIT_GUARD_DIST_M, 0.08, places=6)
        self.assertAlmostEqual(TERRAIN_EXIT_HARD_STOP_CLEARANCE_M, -0.02, places=6)
        self.assertEqual(SEARCH_SPIN_MRAD_S, 300)
        self.assertAlmostEqual(SEARCH_FULL_SWEEP_DEG, 320.0, places=6)
        self.assertAlmostEqual(SEARCH_SPIN_CYCLE_TIMEOUT_S, 30.0, places=6)
        self.assertAlmostEqual(EXPLORE_MOVE_TARGET_DIST_M, 1.6, places=6)
        self.assertAlmostEqual(EXPLORE_MOVE_MAX_DURATION_S, 16.0, places=6)
        self.assertEqual(EXPLORE_MAX_CYCLES, 3)
        self.assertAlmostEqual(SEARCH_TOTAL_TIMEOUT_S, 120.0, places=6)
        self.assertAlmostEqual(EXPLORE_BLOCKED_TIMEOUT_S, 3.0, places=6)
        self.assertAlmostEqual(EXPLORE_NO_PROGRESS_TIMEOUT_S, 4.0, places=6)
        self.assertAlmostEqual(EXPLORE_NO_PROGRESS_MIN_DIST_M, 0.08, places=6)
        self.assertAlmostEqual(SEARCH_TIMEOUT_S, 25.0, places=6)
        self.assertAlmostEqual(SEARCH_STUCK_MIN_SWEEP_DEG, 90.0, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)

        # Phase 4.3 / Phase 6: Obstacle at x = 0.30 m or x = 0.22 m with locked_sign = 0
        # MUST always command forward (+85, 0, 0), NEVER self-select (-85, 0, 0)!
        grid_30cm = make_grid_from_occupied_points([(0.30, 0.0)], now=10.0)
        dec_30 = planner.evaluate_terrain_exit(grid_30cm, now=10.0, locked_sign=0)
        self.assertEqual(dec_30.cmd, (85, 0, 0))
        self.assertEqual(dec_30.chosen_primitive, "terrain_exit_fwd")

        planner.reset()
        grid_mild = make_grid_from_occupied_points([(0.22, 0.0)], now=11.0)  # clr(0.08) > -0.02 m
        for sign in (0, 1):
            dec_fwd_mild = planner.evaluate_terrain_exit(
                grid_mild, now=11.0, check_dist_m=TERRAIN_EXIT_GUARD_DIST_M, locked_sign=sign
            )
            self.assertEqual(dec_fwd_mild.cmd, (85, 0, 0))
            self.assertEqual(dec_fwd_mild.chosen_primitive, "terrain_exit_fwd")

        # Deep near-bumper intrusion (< -0.02 m on 0.08 m guard): holds ZERO ("terrain_exit_hold"), NEVER -85!
        planner.reset()
        grid_deep = make_grid_from_occupied_points([(0.18, 0.0)], now=12.0)  # clr(0.08) ~ -0.06 m < -0.02 m
        dec_unlocked_deep = planner.evaluate_terrain_exit(
            grid_deep, now=12.0, check_dist_m=TERRAIN_EXIT_GUARD_DIST_M, locked_sign=0
        )
        self.assertEqual(dec_unlocked_deep.cmd, (-85, 0, 0))
        self.assertEqual(dec_unlocked_deep.chosen_primitive, "terrain_exit_rev")

        dec_fwd_deep = planner.evaluate_terrain_exit(
            grid_deep, now=12.0, check_dist_m=TERRAIN_EXIT_GUARD_DIST_M, locked_sign=1
        )
        self.assertEqual(dec_fwd_deep.cmd, ZERO)
        self.assertEqual(dec_fwd_deep.chosen_primitive, "terrain_exit_hold")

        # locked_sign = -1 (ONLY when Hub actively sends TERRAIN_AXIS with vx < 0): keeps (-85, 0, 0)
        planner.reset()
        dec_rev_clear = planner.evaluate_terrain_exit(
            make_grid_from_occupied_points([], now=13.0),
            now=13.0,
            check_dist_m=TERRAIN_EXIT_GUARD_DIST_M,
            locked_sign=-1,
        )
        self.assertEqual(dec_rev_clear.cmd, (-85, 0, 0))
        self.assertEqual(dec_rev_clear.chosen_primitive, "terrain_exit_rev")

    def test_terrain_axis_receive_sync_and_reverse_locked_e2e(self) -> None:
        from queue import SimpleQueue

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)

        # 1. Unit check on ControlLoop.receive() for TERRAIN_AXIS / TURN_BIND / TERRAIN_CLEAR
        inbox: SimpleQueue = SimpleQueue()
        mock_unit = MockPiProcess(odom_period_s=0.05)
        try:
            loop = velocity_stream.ControlLoop(
                mock_unit,
                inbox,
                client,
                geo,
                IDENTITY,
                io.StringIO(),
                lambda: None,
                freespace=freespace,
                projection=proj,
            )
            self.assertEqual(loop.terrain_exit_sign, 0)

            inbox.put((1.0, "TURN_BIND,5,RL,456,48"))
            with redirect_stdout(io.StringIO()):
                loop.receive()
            self.assertEqual(loop.terrain_exit_sign, 0)
            self.assertTrue(loop.terrain_exit_active)

            inbox.put((1.1, "TERRAIN_AXIS,6,60,0"))
            with redirect_stdout(io.StringIO()):
                loop.receive()
            self.assertEqual(loop.terrain_exit_sign, 1)

            inbox.put((1.2, "TERRAIN_AXIS,7,-60,0"))
            with redirect_stdout(io.StringIO()):
                loop.receive()
            self.assertEqual(loop.terrain_exit_sign, -1)

            # vx == 0 or malformed line must NOT overwrite or crash
            inbox.put((1.3, "TERRAIN_AXIS,8,0,0"))
            inbox.put((1.4, "TERRAIN_AXIS,bad,not_int"))
            with redirect_stdout(io.StringIO()):
                loop.receive()
            self.assertEqual(loop.terrain_exit_sign, -1)

            inbox.put((1.5, "TERRAIN_CLEAR,9,90,82"))
            with redirect_stdout(io.StringIO()):
                loop.receive()
            self.assertEqual(loop.terrain_exit_sign, 0)
            self.assertFalse(loop.terrain_exit_active)
        finally:
            mock_unit.stdin.close()
            mock_unit.stdout.close()
            mock_unit.kill()

        # 2. End-to-end Phase 4.3 forward default + Hub-driven reverse TERRAIN_AXIS override:
        # Even with obstacle at 0.30 m ahead on decision tick, PC starts forward [+60, 0, 0] (NEVER self-reverses);
        # ONLY after Hub explicitly emits `TERRAIN_AXIS,<seq>,-60,0` does PC switch to [-60, 0, 0] until TERRAIN_CLEAR.
        freespace.set_grid_for_test(make_grid_from_occupied_points([(0.30, 0.0)], now=time.monotonic()))
        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def driver() -> None:
            frame = 1
            bind_sent = False
            neg_axis_sent = False
            clear_sent = False
            clear_at = 0.0
            fwd_before_neg_axis = 0
            rev_after_neg_axis = 0
            last_counted_seq = 0

            while not done.is_set():
                now = time.monotonic()
                cmds = list(mock_pi.velocity_cmds)
                if not clear_sent:
                    pts = [(0.30, -0.02), (0.30, 0.0), (0.30, 0.02)]
                    freespace.set_grid_for_test(make_grid_from_occupied_points(pts, now=now))
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"rev_{frame}",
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
                            job_id="rev_stop",
                            frame_seq=frame,
                            capture_mono=max(now - 0.01, clear_at + 0.02),
                            stop=True,
                            visible=True,
                            opos_id=412,
                            apos_id=1299,
                        ),
                    )
                    break

                if not bind_sent and len(cmds) >= 2:
                    bind_sent = True
                    last_counted_seq = cmds[-1][1]
                    mock_pi._emit_line(f"TURN_BIND,{cmds[-1][1]},FL,456,50")
                elif bind_sent and not clear_sent:
                    for _, seq_no, vx, vy, wz in cmds:
                        if seq_no <= last_counted_seq:
                            continue
                        last_counted_seq = seq_no
                        if not neg_axis_sent and (vx, vy, wz) == (85, 0, 0):
                            fwd_before_neg_axis += 1
                        elif neg_axis_sent and (vx, vy, wz) == (-85, 0, 0):
                            rev_after_neg_axis += 1
                    if fwd_before_neg_axis >= 2 and not neg_axis_sent:
                        neg_axis_sent = True
                        mock_pi._emit_line(f"TERRAIN_AXIS,{cmds[-1][1]},-85,0")
                    if neg_axis_sent and rev_after_neg_axis >= 2:
                        clear_sent = True
                        clear_at = time.monotonic()
                        mock_pi._emit_line(f"TERRAIN_CLEAR,{cmds[-1][1]},90")
                frame += 1
                time.sleep(0.02)

        t_drv = Thread(target=driver, daemon=True)
        t_drv.start()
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
                    loop_kwargs={"period_s": 0.02},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_drv.join(timeout=1.5)

        exit_ticks = [r for r in records if r["event"] == "control_tick" and r["mode"] == "TERRAIN_EXIT"]
        self.assertGreaterEqual(len(exit_ticks), 4)
        self.assertEqual(
            exit_ticks[0]["cmd_sent"],
            [85, 0, 0],
            msg=f"Initial TERRAIN_EXIT tick must ALWAYS command forward [+85,0,0]: {exit_ticks[0]}",
        )
        self.assertTrue(
            any(et["cmd_sent"] == [-85, 0, 0] for et in exit_ticks),
            msg="Expected [-85,0,0] ONLY after Hub explicitly emitted TERRAIN_AXIS,-85,0",
        )

    def test_search_clock_pauses_during_hub_unlock_fixing_ed9a5a(self) -> None:
        """Reproduces ed9a5a: 3.47 s spent in TERRAIN_ARM/EXIT/WAIT_NEW_VIEW must NOT eat search budget."""
        ctrl = InPlaceSearchController()
        self.assertTrue(ctrl.on_prediction(self._make_pred("ed_1", visible=False), current_yaw=0.0, now=100.0))

        # Spin 0.5 s (~7 deg), then Hub unlock holds for 3.5 s (t=100.5 .. 104.0) with slight yaw drift
        yaw = math.radians(7.0)
        ctrl.update_odometry(yaw, now=100.5, pose_xy=(0.0, 0.0))
        swept_before_pause = ctrl.swept_rad

        t = 100.5
        while t <= 104.0 + 1e-9:
            yaw_unlock = yaw + math.radians(4.5) * ((t - 100.5) / 3.5)
            x_unlock = 0.095 * ((t - 100.5) / 3.5)
            ctrl.hold_stall_window(yaw_unlock, now=t, pose_xy=(x_unlock, 0.0))
            ctrl.update_odometry(yaw_unlock, now=t + 0.02, pose_xy=(x_unlock, 0.0))
            t += 0.08

        # Unlock motion must NOT count as search sweep, and clock must shift by ~3.5 s on resume
        self.assertAlmostEqual(ctrl.swept_rad, swept_before_pause, places=6)
        resumed_delta = ctrl.resume_clock(now=104.0)
        self.assertAlmostEqual(resumed_delta, 3.5, places=3)
        self.assertAlmostEqual(ctrl.paused_total_s, 3.5, places=3)

        # Continue spinning at real-robot rate (~13.9 deg/s): at wall t=125.5 (25.5 s wall > 25 s old timeout,
        # 22.0 s effective), robot reaches ~305 deg WITHOUT premature SEARCH_TIMEOUT, then completes 320 deg
        # at wall t=127.0 -> transitions cleanly into EXPLORE_MOVE!
        cur_yaw = yaw + math.radians(4.5)
        wall_t = 104.0
        while wall_t < 128.0 and ctrl.active:
            wall_t += 0.20
            cur_yaw += math.radians(13.9 * 0.20)
            ctrl.update_odometry(cur_yaw, now=wall_t, pose_xy=(0.095, 0.0))
            if abs(wall_t - 125.4) < 0.11:
                self.assertFalse(ctrl.timed_out, msg="Must NOT SEARCH_TIMEOUT at 25.4 s wall time after 3.5 s pause!")

        self.assertFalse(ctrl.timed_out)
        self.assertFalse(ctrl.active)
        self.assertTrue(ctrl.explore_active)
        self.assertEqual(ctrl.phase, "EXPLORE_MOVE")
        transitions = ctrl.pop_transitions()
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0]["from"], "SEARCH_SPIN")
        self.assertEqual(transitions[0]["to"], "EXPLORE_MOVE")
        self.assertEqual(transitions[0]["reason"], "sweep_done")
        self.assertAlmostEqual(transitions[0]["paused_total_s"], 3.5, places=2)

    def test_active_exploration_state_machine_all_transitions_and_timeouts(self) -> None:
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(self._make_pred("ex0", visible=False), current_yaw=0.0, now=0.0)
        self.assertEqual(ctrl.phase, "SEARCH_SPIN")

        # Cycle 0: sweep >= 320 deg -> EXPLORE_MOVE (reason=sweep_done), then >= 1.6 m -> SEARCH_SPIN (cycle=1)
        yaw = 0.0
        t = 0.0
        for _ in range(11):
            yaw += math.radians(30.0)  # 330 deg >= 320 deg
            t += 1.0
            ctrl.update_odometry(yaw, now=t, pose_xy=(0.0, 0.0))
        self.assertTrue(ctrl.explore_active)
        self.assertEqual(ctrl.explore_cycles_done, 0)

        x = 0.0
        for _ in range(17):
            x += 0.10  # 1.7 m >= 1.6 m
            t += 0.5
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.active)
        self.assertFalse(ctrl.explore_active)
        self.assertEqual(ctrl.explore_cycles_done, 1)

        # Cycle 1: spin reaches 30 s cycle timeout (with >= 90 deg swept so not spin_stuck) -> EXPLORE_MOVE,
        # then explore makes steady slow progress (>= 0.08 m per < 4 s) until 16 s max duration -> SEARCH_SPIN (cycle=2)
        for _ in range(6):
            yaw += math.radians(20.0)  # 120 deg >= 90 deg, < 320 deg
            t += 5.1                   # 30.6 s >= 30.0 s
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.explore_active)

        for _ in range(5):
            x += 0.09  # >= 0.08 m per 3.3 s (total 0.45 m < 1.6 m, 16.5 s >= 16.0 s)
            t += 3.3
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.active)
        self.assertEqual(ctrl.explore_cycles_done, 2)

        # Cycle 2: sweep 320 deg -> EXPLORE_MOVE, then continuous LOCAL_BLOCKED:
        # 2.5 s blocked then cleared resets timer; 3.0 s continuous blocked -> SEARCH_SPIN (cycle=3)
        for _ in range(11):
            yaw += math.radians(30.0)
            t += 0.5
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.explore_active)

        self.assertFalse(ctrl.report_explore_blocked(True, now=t))
        self.assertFalse(ctrl.report_explore_blocked(True, now=t + 2.5))
        self.assertFalse(ctrl.report_explore_blocked(False, now=t + 2.6))  # clears block timer!
        self.assertFalse(ctrl.report_explore_blocked(True, now=t + 3.0))
        self.assertFalse(ctrl.report_explore_blocked(True, now=t + 5.9))
        self.assertTrue(ctrl.report_explore_blocked(True, now=t + 6.05))   # >= 3.0 s continuous
        t += 6.05
        self.assertTrue(ctrl.active)
        self.assertEqual(ctrl.explore_cycles_done, 3)

        # Cycle 3 (already completed 3 explore moves == EXPLORE_MAX_CYCLES): finishing spin -> SEARCH_TIMEOUT!
        for _ in range(11):
            yaw += math.radians(30.0)
            t += 0.5
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.timed_out)
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.explore_active)
        reasons = [tr["reason"] for tr in ctrl.pop_transitions()]
        self.assertEqual(
            reasons,
            [
                "sweep_done",
                "dist_reached",
                "spin_cycle_timeout",
                "explore_duration",
                "sweep_done",
                "explore_blocked",
                "max_cycles",
            ],
        )

        # Verify visible=True mid-EXPLORE_MOVE immediately exits to IDLE & resets cycle counter
        ctrl_vis = InPlaceSearchController()
        ctrl_vis.on_prediction(self._make_pred("v0", visible=False), current_yaw=0.0, now=1.0)
        for k in range(11):
            ctrl_vis.update_odometry(math.radians(30.0 * (k + 1)), now=1.5 + 0.2 * k)
        self.assertTrue(ctrl_vis.explore_active)
        self.assertFalse(
            ctrl_vis.on_prediction(
                self._make_pred("v_found", visible=True, opos_id=412), current_yaw=0.2, now=5.0
            )
        )
        self.assertFalse(ctrl_vis.active)
        self.assertFalse(ctrl_vis.explore_active)
        self.assertEqual(ctrl_vis.phase, "IDLE")
        self.assertEqual(ctrl_vis.explore_cycles_done, 0)
        self.assertEqual(ctrl_vis.pop_transitions()[-1]["reason"], "visible")

        # Verify total_timeout_s = 105.0 s terminates even during EXPLORE_MOVE
        ctrl_tot = InPlaceSearchController(total_timeout_s=15.0)
        ctrl_tot.on_prediction(self._make_pred("tot0", visible=False), current_yaw=0.0, now=0.0)
        for k in range(11):
            ctrl_tot.update_odometry(math.radians(30.0 * (k + 1)), now=1.0 * (k + 1))
        self.assertTrue(ctrl_tot.explore_active)
        ctrl_tot.update_odometry(0.0, now=15.1, pose_xy=(0.2, 0.0))
        self.assertTrue(ctrl_tot.timed_out)
        self.assertEqual(ctrl_tot.pop_transitions()[-1]["reason"], "total_timeout")

        # Verify on_stop() during EXPLORE_MOVE cancels explore and allows re-entering search if STOP was unverified
        ctrl_stp = InPlaceSearchController()
        ctrl_stp.on_prediction(self._make_pred("st0", visible=False), current_yaw=0.0, now=0.0)
        for k in range(11):
            ctrl_stp.update_odometry(math.radians(30.0 * (k + 1)), now=0.2 * (k + 1))
        self.assertTrue(ctrl_stp.explore_active)
        ctrl_stp.on_stop()
        self.assertFalse(ctrl_stp.explore_active)
        self.assertFalse(ctrl_stp.sweep_completed)
        self.assertTrue(ctrl_stp.on_prediction(self._make_pred("st_resume", visible=False), current_yaw=0.0, now=4.0))

    def test_explore_move_closed_loop_avoids_obstacles_with_stationary_waypoint_fallback(self) -> None:
        """During EXPLORE_MOVE with near-zero LightNav waypoints, fallback straight goal (0.25..1.00 m)
        cruises at 100-120 mm/s on clear floor and passes through LocalPlanner P2 rollout to smoothly
        avoid cones/table legs for >= 1.6 m with zero collisions.
        """
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        tracker = MecanumTracker()

        # Verify clear-path cruise velocity with Phase 4.3 EXPLORE_FALLBACK_WAYPOINTS_BODY is 100-120 mm/s
        clear_traj = world_trajectory((0.0, 0.0, 0.0), velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY)
        cruise_cmd = tracker.compute(clear_traj, (0.0, 0.0, 0.0), apos_id=None)
        self.assertGreaterEqual(cruise_cmd[0], 100)
        self.assertLessEqual(cruise_cmd[0], 120)
        self.assertEqual(cruise_cmd[1], 0)
        self.assertEqual(cruise_cmd[2], 0)

        ctrl = InPlaceSearchController()
        ctrl.on_prediction(
            self._make_pred("cl0", visible=False, waypoints=((0.02, 0.0, 0.0),)),
            current_yaw=0.0,
            now=0.0,
        )
        for k in range(11):
            ctrl.update_odometry(math.radians(30.0 * (k + 1)), now=0.1 * (k + 1), pose_xy=(0.0, 0.0))
        self.assertTrue(ctrl.explore_active)

        # Cone cluster blocking straight-ahead path during exploration
        cone_obs = [(x, y) for x in (0.48, 0.50, 0.52) for y in (-0.16, -0.10, -0.04, 0.02)]
        pose = (0.0, 0.0, 0.0)
        now = 2.0
        dt = 0.08
        saw_p2_rollout = False

        for step in range(1, 300):
            now += dt
            ctrl.update_odometry(pose[2], now=now, pose_xy=(pose[0], pose[1]))
            if not ctrl.explore_active:
                break
            # Stationary LightNav waypoint (0.02 m < 0.08 m) -> fallback straight-ahead explore trajectory
            explore_traj = world_trajectory(pose, velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY)
            grid = make_fov_grid_from_world_obstacles(pose, cone_obs, now=now, frame_count=step)
            dec = planner.evaluate(explore_traj, pose, grid, now=now)
            self.assertNotEqual(dec.action, "BLOCKED")
            if dec.action == "ROLLOUT" and dec.cmd is not None:
                saw_p2_rollout = True
                cmd = dec.cmd
            else:
                cmd = tracker.compute(explore_traj, pose, apos_id=None)
            pose = integrate_pose(pose, cmd, dt)

            body_obs = _odom_to_body_xy(np.asarray(cone_obs, dtype=np.float64), pose)
            true_clr = twist_clearance(body_obs, planner.footprint, 0.0, 0.0, 0.0)
            self.assertGreaterEqual(true_clr, 0.0, msg=f"Explore collision at step={step}, pose={pose}")

        self.assertTrue(saw_p2_rollout, msg="Expected EXPLORE_MOVE to avoid cone via P2_ROLLOUT")
        self.assertTrue(ctrl.active, msg="Expected transition back to SEARCH_SPIN after >= 1.6 m explore")
        self.assertEqual(ctrl.explore_cycles_done, 1)

    def test_end_to_end_explore_move_cycle_unverified_stop_guard_and_target_recovery(self) -> None:
        """End-to-end _run_stream: SEARCH_SPIN -> EXPLORE_MOVE -> SEARCH_SPIN (logged via
        explore_phase_change), rejects stop=True+visible=False (never AI_STOP), then sees target
        (visible=True) -> FOLLOW -> valid AI_STOP.
        """
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        freespace.set_grid_for_test(make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=time.monotonic()))

        fast_search = InPlaceSearchController(
            spin_cycle_timeout_s=0.18,
            explore_target_dist_m=0.02,
            explore_max_duration_s=0.35,
            search_timeout_s=10.0,
            total_timeout_s=20.0,
        )
        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def driver() -> None:
            frame = 1
            stage = "search_and_explore"
            stage_since = time.monotonic()

            while not done.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                )

                if stage == "search_and_explore":
                    # Stationary invisible waypoints -> tests straight fallback during EXPLORE_MOVE
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"exp_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=False,
                            visible=False,
                            opos_id=0,
                            apos_id=APOS_ROT_LEFT_ID,
                            waypoints=[[0.01, 0.0, 0.0]],
                        ),
                    )
                    if fast_search.explore_cycles_done >= 1 and fast_search.active:
                        stage = "unverified_stop"
                        stage_since = now
                elif stage == "unverified_stop":
                    # stop=True while visible=False MUST NOT trigger AI_STOP!
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="exp_bad_stop",
                            frame_seq=frame,
                            capture_mono=now - 0.01,
                            stop=True,
                            visible=False,
                            opos_id=0,
                            apos_id=1299,
                        ),
                    )
                    if (now - stage_since) >= 0.08:
                        stage = "target_found"
                        stage_since = now
                elif stage == "target_found":
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"exp_vis_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.01,
                            stop=False,
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.30, 0.0, 0.0]],
                        ),
                    )
                    if (now - stage_since) >= 0.10:
                        stage = "valid_stop"
                else:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="exp_final_stop",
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
                    loop_kwargs={"period_s": 0.02, "search_controller": fast_search},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_drv.join(timeout=1.5)

        ticks = [r for r in records if r["event"] == "control_tick"]
        modes = [t["mode"] for t in ticks]
        self.assertIn("SEARCH_SPIN", modes)
        self.assertIn("EXPLORE_MOVE", modes)
        self.assertIn("STOP_UNVERIFIED", modes)
        self.assertIn("FOLLOW", modes)
        self.assertIn(velocity_stream.STATUS["EXPLORE_MOVE"], stdout_buf.getvalue())

        explore_ticks = [t for t in ticks if t["mode"] == "EXPLORE_MOVE"]
        self.assertTrue(any(t["cmd_sent"][0] > 0 for t in explore_ticks), msg="Expected forward motion in EXPLORE_MOVE")

        phase_events = [r for r in records if r["event"] == "explore_phase_change"]
        self.assertTrue(
            any(e["from"] == "SEARCH_SPIN" and e["to"] == "EXPLORE_MOVE" for e in phase_events),
            msg=f"Missing SEARCH_SPIN -> EXPLORE_MOVE event: {phase_events}",
        )
        self.assertTrue(
            any(e["from"] == "EXPLORE_MOVE" and e["to"] == "SEARCH_SPIN" for e in phase_events),
            msg=f"Missing EXPLORE_MOVE -> SEARCH_SPIN event: {phase_events}",
        )

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)

    def test_stop_unverified_preserves_terrain_exit_and_pauses_timeout_fixing_ec795b(self) -> None:
        """Reproduces ec795b ticks 379-413: STOP_UNVERIFIED arriving mid-TERRAIN_EXIT must emit
        immediate ZERO, preserve terrain_exit_active/sign/zero_seq, pause terrain_exit_since so it
        does not time out while held, and resume TERRAIN_EXIT (+60,0,0) until TERRAIN_CLEAR!
        """
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)
        freespace.set_grid_for_test(make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=time.monotonic()))

        mock_pi = MockPiProcess(odom_period_s=0.012)
        done = Event()

        def driver() -> None:
            frame = 1
            stage = "spin_before_bind"
            stage_since = time.monotonic()
            clear_at = 0.0
            fwd_before_hold = 0
            fwd_after_resume = 0
            last_seq = 0

            while not done.is_set():
                now = time.monotonic()
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=now, frame_count=frame)
                )
                cmds = list(mock_pi.velocity_cmds)

                if stage == "spin_before_bind":
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"ec_s0_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=False,
                            visible=False,
                            opos_id=0,
                            apos_id=APOS_ROT_RIGHT_ID,
                            waypoints=[[0.02, 0.0, 0.0]],
                        ),
                    )
                    if len(cmds) >= 3:
                        last_seq = cmds[-1][1]
                        mock_pi._emit_line(f"TURN_BIND,{last_seq},RR,458,48")
                        stage = "terrain_exit_pre_hold"
                elif stage == "terrain_exit_pre_hold":
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"ec_pre_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.02,
                            stop=False,
                            visible=False,
                            opos_id=0,
                            apos_id=APOS_ROT_RIGHT_ID,
                            waypoints=[[0.02, 0.0, 0.0]],
                        ),
                    )
                    for _, seq_no, vx, vy, wz in cmds:
                        if seq_no <= last_seq:
                            continue
                        last_seq = seq_no
                        if (vx, vy, wz) == (85, 0, 0):
                            if fwd_before_hold == 0:
                                mock_pi._emit_line(f"TERRAIN_AXIS,{seq_no},85,0")
                            fwd_before_hold += 1
                    if fwd_before_hold >= 2:
                        stage = "hold_unverified"
                        stage_since = now
                elif stage == "hold_unverified":
                    # Hold STOP_UNVERIFIED for 0.34 s (> terrain_exit_timeout_s = 0.26 s!)
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="ec_unverified_stop",
                            frame_seq=frame,
                            capture_mono=stage_since - 0.01,
                            stop=True,
                            visible=False,
                            opos_id=0,
                            apos_id=1299,
                        ),
                    )
                    if (now - stage_since) >= 0.34:
                        last_seq = cmds[-1][1] if cmds else last_seq
                        stage = "terrain_exit_resumed"
                        stage_since = now
                elif stage == "terrain_exit_resumed":
                    # Fresh non-STOP (visible=False): without fix B, PC would drop into SEARCH_SPIN!
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"ec_res_{frame}",
                            frame_seq=frame,
                            capture_mono=now - 0.01,
                            stop=False,
                            visible=False,
                            opos_id=0,
                            apos_id=APOS_ROT_RIGHT_ID,
                            waypoints=[[0.02, 0.0, 0.0]],
                        ),
                    )
                    for _, seq_no, vx, vy, wz in cmds:
                        if seq_no <= last_seq:
                            continue
                        last_seq = seq_no
                        if (vx, vy, wz) == (85, 0, 0):
                            fwd_after_resume += 1
                    if fwd_after_resume >= 2:
                        clear_at = time.monotonic()
                        mock_pi._emit_line(f"TERRAIN_CLEAR,{cmds[-1][1]},91,84")
                        stage = "post_clear_follow"
                        stage_since = clear_at
                elif stage == "post_clear_follow":
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id=f"ec_vis_{frame}",
                            frame_seq=frame,
                            capture_mono=max(now - 0.01, clear_at + 0.02),
                            stop=False,
                            visible=True,
                            opos_id=412,
                            waypoints=[[0.30, 0.0, 0.0]],
                        ),
                    )
                    if (now - stage_since) >= 0.12:
                        stage = "final_ai_stop"
                else:
                    client.set_snapshot_for_test(
                        now,
                        make_http_state(
                            now,
                            job_id="ec_final_stop",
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

        t_drv = Thread(target=driver, daemon=True)
        t_drv.start()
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
                        "terrain_exit_timeout_s": 0.26,
                    },
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_drv.join(timeout=1.5)

        # Must NOT have timed out or retried during the 0.34 s STOP_UNVERIFIED hold (> 0.26 s timeout)!
        self.assertEqual([r for r in records if r["event"] == "terrain_exit_retry"], [])
        self.assertEqual([r for r in records if r["event"] == "terrain_exit_timeout"], [])

        hold_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "HOLD_UNVERIFIED"
        )
        clear_stop_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "stop_decision" and r["state"] == "CLEARED"
        )
        terrain_clear_idx = next(
            i for i, r in enumerate(records)
            if r["event"] == "relay" and r["line"].startswith("TERRAIN_CLEAR,")
        )

        # During STOP_UNVERIFIED: strictly ZERO velocity under P1_STOP
        held_ticks = [r for r in records[hold_idx:clear_stop_idx] if r["event"] == "control_tick"]
        self.assertGreaterEqual(len(held_ticks), 3)
        for ht in held_ticks:
            self.assertEqual(ht["cmd_sent"], [0, 0, 0])
            self.assertEqual(ht["active_layer"], "P1_STOP")
            self.assertEqual(ht["mode"], "STOP_UNVERIFIED")

        # Immediately after CLEARED and BEFORE TERRAIN_CLEAR: must resume TERRAIN_EXIT [+85, 0, 0], NEVER SEARCH_SPIN!
        resumed_unlock_ticks = [
            r for r in records[clear_stop_idx:terrain_clear_idx] if r["event"] == "control_tick"
        ]
        self.assertGreaterEqual(len(resumed_unlock_ticks), 2)
        for rt in resumed_unlock_ticks:
            self.assertEqual(rt["mode"], "TERRAIN_EXIT")
            self.assertEqual(rt["cmd_sent"], [85, 0, 0])

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)

    def test_explore_no_progress_guard_4s_0_08m_and_terrain_pause_exclusion_fixing_f2a4f5(self) -> None:
        """Reproduces f2a4f5: dithering in EXPLORE_MOVE (< 0.08 m odom distance gain over 4.0 s
        effective time, excluding TERRAIN_* pause duration) transitions early to SEARCH_SPIN with
        reason='explore_no_progress' instead of wasting the full 16.0 s explore budget.
        """
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(self._make_pred("np0", visible=False), current_yaw=0.0, now=0.0)
        yaw = 0.0
        t = 0.0
        for _ in range(11):
            yaw += math.radians(30.0)
            t += 0.2
            ctrl.update_odometry(yaw, now=t, pose_xy=(0.0, 0.0))
        self.assertTrue(ctrl.explore_active)
        ctrl.pop_transitions()

        # First 2.0 s of EXPLORE_MOVE: advances 0.25 m (>= 0.08 m -> resets no-progress anchor at t=4.2, dist=0.25)
        x = 0.0
        for _ in range(5):
            x += 0.05
            t += 0.4
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.explore_active)
        self.assertAlmostEqual(ctrl.explore_dist_m, 0.25, places=6)

        # Dither on sun shadow for 2.0 s effective (gains only 0.03 m < 0.08 m)
        for k in range(5):
            yaw += 0.12 if (k % 2 == 0) else -0.12
            x += 0.006
            t += 0.4
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.explore_active)

        # Inject 3.0 s Hub TERRAIN_EXIT pause mid-dither (with 0.09 m unlock creep that must NOT count!)
        pause_start = t
        ctrl.hold_stall_window(yaw, now=pause_start, pose_xy=(x, 0.0))
        while t < pause_start + 3.0 - 1e-9:
            t += 0.5
            x += 0.015
            ctrl.hold_stall_window(yaw, now=t, pose_xy=(x, 0.0))
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        ctrl.resume_clock(now=t)

        # 1.5 s after resume: effective dither is 3.5 s (< 4.0 s), wall dither is 6.5 s -> must STILL be in EXPLORE_MOVE!
        for k in range(3):
            yaw += 0.10 if (k % 2 == 0) else -0.10
            x += 0.005  # total gain since anchor = 0.03 + 0.015 = 0.045 m < 0.08 m
            t += 0.5
            ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertTrue(ctrl.explore_active, msg="Must exclude 3.0 s TERRAIN_* pause from 4.0 s no-progress window")

        # +0.6 s more (effective dither = 4.1 s >= 4.0 s, gain = 0.05 m < 0.08 m, total explore ~6.1 s << 16.0 s)
        # -> transitions early to SEARCH_SPIN (cycle=1, reason='explore_no_progress')!
        t += 0.6
        x += 0.005
        ctrl.update_odometry(yaw, now=t, pose_xy=(x, 0.0))
        self.assertFalse(ctrl.explore_active)
        self.assertTrue(ctrl.active)
        self.assertEqual(ctrl.phase, "SEARCH_SPIN")
        self.assertEqual(ctrl.explore_cycles_done, 1)

        tr = ctrl.pop_transitions()
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr[0]["from"], "EXPLORE_MOVE")
        self.assertEqual(tr[0]["to"], "SEARCH_SPIN")
        self.assertEqual(tr[0]["reason"], "explore_no_progress")


def _lab_to_srgb_u8(L_val: float, a_val: float, b_val: float) -> tuple[int, int, int]:
    """Invert CIE-Lab (D65) to uint8 sRGB for exact delta_L / iso-chromatic synthetic tests."""
    fy = (L_val + 16.0) / 116.0
    fx = fy + (a_val / 500.0)
    fz = fy - (b_val / 200.0)
    eps = 0.008856
    kappa = 7.787

    def finv(t: float) -> float:
        return t * t * t if (t * t * t > eps) else max(0.0, (t - 16.0 / 116.0) / kappa)

    x = 0.95047 * finv(fx)
    y = 1.00000 * finv(fy)
    z = 1.08883 * finv(fz)
    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    def gamma(c: float) -> int:
        c = max(0.0, min(1.0, c))
        s = 12.92 * c if c <= 0.0031308 else (1.055 * (c ** (1.0 / 2.4)) - 0.055)
        return int(round(max(0.0, min(255.0, 255.0 * s))))

    return (gamma(r_lin), gamma(g_lin), gamma(b_lin))


class TestPhase5ShadowGlareAndExploreAlign(unittest.TestCase):
    def _make_calibrated_projection(self):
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
        return FloorProjection.from_homography_points(p_pts, g_pts), cam_proj

    def _make_pred(
        self,
        job_id: str,
        *,
        visible: bool | None = False,
        stop: bool = False,
        opos_id: int | None = 0,
        apos_id: int | None = APOS_ROT_LEFT_ID,
        waypoints: tuple[tuple[float, float, float], ...] = ((0.02, 0.0, 0.0),),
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

    def test_pure_shadow_and_sun_glare_ignored_while_brown_chair_and_dark_table_legs_detected(self) -> None:
        proj, cam_proj = self._make_calibrated_projection()
        est = LocalFreeSpaceEstimator(proj)
        self.assertAlmostEqual(est.chroma_shadow_threshold, 2.1, places=6)
        self.assertAlmostEqual(est.shadow_max_dark_dl, 38.0, places=6)
        self.assertAlmostEqual(est.glare_max_bright_dl, 45.0, places=6)
        self.assertAlmostEqual(est.min_dark_l_star, 10.0, places=6)
        self.assertEqual(est.min_obstacle_run_px, 5)
        self.assertEqual(est.min_contact_hits, 3)

        # Neutral-warm mid-tone tile floor (L* ~ 62, a* ~ 0.5, b* ~ 4.5) so both -22 shadow & +30 glare fit sRGB
        floor_rgb = _lab_to_srgb_u8(62.0, 0.5, 4.5)
        L0_arr, a0_arr, b0_arr = rgb_to_lab(np.array([[list(floor_rgb)]], dtype=np.uint8))
        L0, a0, b0 = float(L0_arr[0, 0]), float(a0_arr[0, 0]), float(b0_arr[0, 0])

        shadow_rgb = _lab_to_srgb_u8(L0 - 22.0, a0, b0)  # delta_L ~ -22, same chromaticity
        glare_rgb = _lab_to_srgb_u8(L0 + 30.0, a0, b0)   # delta_L ~ +30, same chromaticity

        # 1. Pure floor shadow (delta_L = -22) + bright sun glare patch (delta_L = +30) -> ZERO occupied!
        img_illum = np.full((240, 320, 3), floor_rgb, dtype=np.uint8)
        img_illum[70:125, 40:145, :] = shadow_rgb
        img_illum[65:120, 175:280, :] = glare_rgb
        snap_illum = est.process_rgb(img_illum, timestamp_mono=1.0)
        self.assertEqual(
            snap_illum.occupied_cells,
            0,
            msg=f"Pure shadow (-22 L*) or glare (+30 L*) falsely created {snap_illum.occupied_cells} occupied cells",
        )
        self.assertGreater(snap_illum.free_cells, 1500)

        def draw_standing_object(base_floor: tuple[int, int, int], obj_rgb: tuple[int, int, int]) -> np.ndarray:
            canvas = np.full((240, 320, 3), base_floor, dtype=np.uint8)
            u_l, v_bot = cam_proj(0.65, 0.06, 0.0)
            u_r, _ = cam_proj(0.65, -0.06, 0.0)
            _, v_top = cam_proj(0.65, 0.0, 0.35)
            u0 = max(0, int(min(u_l, u_r) * 0.5))
            u1 = min(319, int(max(u_l, u_r) * 0.5))
            r_bot = min(180, int(v_bot * 0.5))
            r_top = max(0, int(v_top * 0.5))
            canvas[r_top : r_bot + 1, u0 : u1 + 1, :] = obj_rgb
            return canvas

        # 2. Brown chair (distinct chromaticity a*, b*, moderate delta_L within shadow range) -> DETECTED!
        brown_chair_rgb = _lab_to_srgb_u8(L0 - 18.0, a0 + 14.0, b0 + 26.0)
        est_chair = LocalFreeSpaceEstimator(proj)
        snap_chair = est_chair.process_rgb(draw_standing_object(floor_rgb, brown_chair_rgb), timestamp_mono=2.0)
        self.assertGreater(snap_chair.occupied_cells, 0, msg="Brown chair must be detected as CELL_OCCUPIED")

        # 3. Dark achromatic table leg with delta_L = -45 (same chromaticity as bright floor L*~80) -> DETECTED!
        bright_floor_rgb = (200, 196, 188)
        Lb_arr, ab_arr, bb_arr = rgb_to_lab(np.array([[list(bright_floor_rgb)]], dtype=np.uint8))
        dark_leg_dl45_rgb = _lab_to_srgb_u8(float(Lb_arr[0, 0]) - 45.0, float(ab_arr[0, 0]), float(bb_arr[0, 0]))
        est_dl45 = LocalFreeSpaceEstimator(proj)
        snap_dl45 = est_dl45.process_rgb(
            draw_standing_object(bright_floor_rgb, dark_leg_dl45_rgb), timestamp_mono=3.0
        )
        self.assertGreater(
            snap_dl45.occupied_cells,
            0,
            msg="Dark table leg (delta_L = -45, same chromaticity) must be detected as CELL_OCCUPIED",
        )

        # 4. Black table leg with L* < 10 (even on a darker floor where |delta_L| < 38) -> DETECTED!
        mid_dark_floor_rgb = _lab_to_srgb_u8(38.0, 0.0, 2.0)
        black_leg_rgb = _lab_to_srgb_u8(6.0, 0.0, 2.0)  # L* ~ 6 < 10, delta_L ~ -32 > -38
        est_black = LocalFreeSpaceEstimator(proj)
        snap_black = est_black.process_rgb(
            draw_standing_object(mid_dark_floor_rgb, black_leg_rgb), timestamp_mono=4.0
        )
        self.assertGreater(
            snap_black.occupied_cells,
            0,
            msg="Very dark/black table leg (L* < 10) must be detected as CELL_OCCUPIED",
        )

    def test_score_forward_corridor_ranks_open_above_mid_and_penalizes_close_obstacles(self) -> None:
        grid_open = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=1.0)
        score_open, depth_open = score_forward_corridor(grid_open)
        self.assertAlmostEqual(depth_open, 1.80, places=4)
        self.assertGreater(score_open, 1.40)

        mid_wall = [(0.95, y) for y in (-0.20, -0.10, 0.0, 0.10, 0.20)]
        grid_mid = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), mid_wall, now=1.0)
        score_mid, depth_mid = score_forward_corridor(grid_mid)
        self.assertLess(depth_mid, 1.00)
        self.assertGreater(depth_mid, 0.85)
        self.assertLess(score_mid, score_open * 0.65)

        near_wall = [(0.35, y) for y in (-0.15, -0.05, 0.05, 0.15)]
        grid_near = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), near_wall, now=1.0)
        score_near, depth_near = score_forward_corridor(grid_near)
        self.assertLess(depth_near, 0.45)
        self.assertLess(score_near, 0.12)
        self.assertGreater(score_open, score_mid)
        self.assertGreater(score_mid, score_near)

    def test_explore_align_backward_compat_shortest_turn_and_anti_backtrack(self) -> None:
        self.assertAlmostEqual(EXPLORE_ALIGN_TOL_RAD, 0.22, places=6)
        self.assertAlmostEqual(EXPLORE_ALIGN_MIN_TURN_RAD, 0.26, places=6)
        self.assertAlmostEqual(EXPLORE_ALIGN_TIMEOUT_S, 12.0, places=6)
        self.assertEqual(SEARCH_SPIN_MRAD_S, 300)
        self.assertIn("EXPLORE_ALIGN", velocity_stream.STATUS_TEXT)

        # 1. Backward compatibility: no record_heading_openness() -> straight SEARCH_SPIN -> EXPLORE_MOVE
        ctrl_compat = InPlaceSearchController()
        ctrl_compat.on_prediction(self._make_pred("bc0", visible=False), current_yaw=0.0, now=0.0)
        for k in range(1, 12):
            ctrl_compat.update_odometry(math.radians(30.0 * k), now=0.2 * k)
        self.assertFalse(ctrl_compat.active)
        self.assertFalse(ctrl_compat.align_active)
        self.assertTrue(ctrl_compat.explore_active)
        self.assertEqual(ctrl_compat.phase, "EXPLORE_MOVE")

        # 2. With openness samples: picks best corridor, enters EXPLORE_ALIGN, turns shortest way, then EXPLORE_MOVE
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(self._make_pred("al0", visible=False, apos_id=APOS_ROT_LEFT_ID), current_yaw=0.0, now=0.0)
        yaw = 0.0
        t = 0.0
        open_heading = -1.60  # ~ -91.7 deg (open corridor on the right)
        for k in range(1, 12):
            yaw = wrap(math.radians(30.0 * k))
            t += 0.2
            score = 1.72 if abs(wrap(yaw - open_heading)) < 0.35 else 0.18
            ctrl.record_heading_openness(yaw, score, clear_depth_m=1.80 if score > 1.0 else 0.36)
            ctrl.update_odometry(yaw, now=t)

        # At 330 deg CCW, cur_yaw = -30 deg (-0.5236 rad), best_yaw ~ -90 deg (-1.5708 rad) -> CW (-300) is shortest!
        self.assertFalse(ctrl.active)
        self.assertTrue(ctrl.align_active)
        self.assertFalse(ctrl.explore_active)
        self.assertEqual(ctrl.phase, "EXPLORE_ALIGN")
        self.assertIsNotNone(ctrl.align_target_yaw_rad)
        assert ctrl.align_target_yaw_rad is not None
        self.assertLess(abs(wrap(ctrl.align_target_yaw_rad - open_heading)), 0.35)
        self.assertEqual(ctrl.spin_command(), (0, 0, -300))

        snap = ctrl.snapshot(now=t)
        self.assertTrue(snap["align_active"])
        self.assertAlmostEqual(snap["best_corridor_score"], 1.72, places=2)
        self.assertIsNotNone(snap["best_corridor_yaw_rad"])
        self.assertIsNotNone(snap["align_target_yaw_rad"])

        # Incoming visible=False during EXPLORE_ALIGN must NOT restart SEARCH_SPIN
        self.assertFalse(ctrl.on_prediction(self._make_pred("al_inv", visible=False), current_yaw=yaw, now=t + 0.1))
        self.assertTrue(ctrl.align_active)
        self.assertFalse(ctrl.active)

        # Rotate CW into EXPLORE_ALIGN_TOL_RAD -> transitions EXPLORE_ALIGN -> EXPLORE_MOVE
        while ctrl.align_active and t < 10.0:
            yaw = wrap(yaw - 0.18)
            t += 0.2
            ctrl.update_odometry(yaw, now=t)

        self.assertFalse(ctrl.align_active)
        self.assertTrue(ctrl.explore_active)
        self.assertEqual(ctrl.phase, "EXPLORE_MOVE")
        self.assertIsNotNone(ctrl.last_explore_yaw_rad)
        trs = ctrl.pop_transitions()
        self.assertEqual([(e["from"], e["to"], e["reason"]) for e in trs], [
            ("SEARCH_SPIN", "EXPLORE_ALIGN", "sweep_done"),
            ("EXPLORE_ALIGN", "EXPLORE_MOVE", "aligned_open_corridor"),
        ])
        self.assertIn("best_corridor_yaw_rad", trs[0])
        self.assertIn("best_corridor_score", trs[0])

        # 3. Anti-backtrack penalty (0.65x within +-pi/4 around wrap(last_explore_yaw_rad + pi)):
        # Robot previously explored East (last_explore_yaw_rad = 0.0), so West (pi) is backtrack.
        # West has raw score 1.60 (penalized -> 1.04); North (+pi/2) has raw score 1.30 -> North MUST win!
        ctrl_ab = InPlaceSearchController()
        ctrl_ab.on_prediction(self._make_pred("ab0", visible=False), current_yaw=0.0, now=0.0)
        ctrl_ab.last_explore_yaw_rad = 0.0
        t_ab = 0.0
        for k in range(1, 12):
            y_ab = wrap(math.radians(30.0 * k))
            t_ab += 0.2
            if abs(wrap(y_ab - math.pi)) <= 0.32:
                sc = 1.60  # 180-deg backtrack corridor
            elif abs(wrap(y_ab - (math.pi / 2.0))) <= 0.32:
                sc = 1.30  # fresh perpendicular corridor
            else:
                sc = 0.20
            ctrl_ab.record_heading_openness(y_ab, sc, clear_depth_m=1.5)
            ctrl_ab.update_odometry(y_ab, now=t_ab)

        self.assertTrue(ctrl_ab.align_active)
        assert ctrl_ab.align_target_yaw_rad is not None
        self.assertLess(
            abs(wrap(ctrl_ab.align_target_yaw_rad - (math.pi / 2.0))),
            0.35,
            msg=f"Anti-backtrack failed: picked {ctrl_ab.align_target_yaw_rad} instead of +pi/2",
        )

    def test_explore_align_visible_cancel_terrain_pause_and_e2e_stream(self) -> None:
        # 1. Unit check: TERRAIN_* clock pause during EXPLORE_ALIGN excludes pause from 6.0 s align_timeout,
        # and visible=True immediately exits EXPLORE_ALIGN -> IDLE.
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(self._make_pred("p0", visible=False), current_yaw=0.0, now=10.0)
        t = 10.0
        for k in range(1, 12):
            y = wrap(math.radians(30.0 * k))
            t += 0.2
            ctrl.record_heading_openness(y, 1.50 if abs(wrap(y - 1.57)) < 0.30 else 0.20, 1.6)
            ctrl.update_odometry(y, now=t)
        self.assertTrue(ctrl.align_active)
        cur_y = ctrl.last_yaw or 0.0

        # Spend 1.5 s aligning, then pause 13.0 s (> 12.0 s EXPLORE_ALIGN_TIMEOUT_S!) for Hub TERRAIN_EXIT
        t += 1.5
        ctrl.update_odometry(cur_y, now=t)
        self.assertTrue(ctrl.align_active)

        pause_start = t
        while t < pause_start + 13.0 - 1e-9:
            ctrl.hold_stall_window(cur_y, now=t)
            t += 0.5
            ctrl.update_odometry(cur_y, now=t)
        ctrl.resume_clock(now=t)

        # +1.0 s after resume (effective align = 2.5 s < 12.0 s, wall = 15.5 s > 12.0 s): still in EXPLORE_ALIGN!
        t += 1.0
        ctrl.update_odometry(cur_y, now=t)
        self.assertTrue(ctrl.align_active, msg="TERRAIN_* pause must not count toward EXPLORE_ALIGN_TIMEOUT_S")

        # Target becomes visible mid-EXPLORE_ALIGN -> immediate exit to IDLE!
        self.assertFalse(
            ctrl.on_prediction(self._make_pred("p_vis", visible=True, opos_id=512), current_yaw=cur_y, now=t + 0.1)
        )
        self.assertFalse(ctrl.align_active)
        self.assertFalse(ctrl.active)
        self.assertFalse(ctrl.explore_active)
        self.assertEqual(ctrl.phase, "IDLE")
        self.assertEqual(ctrl.pop_transitions()[-1]["from"], "EXPLORE_ALIGN")

        # 2. End-to-end _run_stream: SEARCH_SPIN samples world corridor -> EXPLORE_ALIGN rotates to open
        # corridor (+pi/2) -> pauses safely during TURN_BIND/TERRAIN_EXIT -> finishes align -> EXPLORE_MOVE -> AI_STOP
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        proj = FloorProjection.uncalibrated(half_length_m=geo.body_length_mm / 2000.0)
        freespace = LocalFreeSpaceEstimator(proj)

        # World obstacles at r=0.55 m surround all directions except a narrow North corridor around +pi/2
        world_obs: list[tuple[float, float]] = []
        for ang_deg in range(-180, 180, 6):
            rad = math.radians(ang_deg)
            if abs(wrap(rad - (math.pi / 2.0))) > 0.36:
                world_obs.append((0.55 * math.cos(rad), 0.55 * math.sin(rad)))

        from pc.velocity_geometry import TPR

        class SpinAwareMockPi(MockPiProcess):
            """Extends MockPiProcess so (vx, wz) commands advance TPR-accurate Mecanum encoder ticks."""

            def __init__(self, **kwargs) -> None:
                self._f_ticks = [0.0, 0.0, 0.0, 0.0]
                super().__init__(**kwargs)

            def _read_commands(self) -> None:
                circ_m = geo.circumference_mm / 1000.0
                arm_m = geo.arm_mm / 1000.0
                dt_cmd = 0.065
                try:
                    for raw in self._in_reader:
                        now_m = time.monotonic()
                        line = raw.decode("ascii", errors="replace").strip()
                        if not line:
                            continue
                        with self._lock:
                            self.raw_commands.append((now_m, line))
                        if line.startswith("V,"):
                            parts = line.split(",")
                            seq, vx, vy, wz = (int(v) for v in parts[1:5])
                            with self._lock:
                                self.last_seq = seq
                                self.velocity_cmds.append((now_m, seq, vx, vy, wz))
                                dfwd_m = (vx / 1000.0) * dt_cmd
                                dturn_m = arm_m * (wz / 1000.0) * dt_cmd
                                wheel_m = (
                                    dfwd_m - dturn_m,
                                    dfwd_m + dturn_m,
                                    dfwd_m - dturn_m,
                                    dfwd_m + dturn_m,
                                )
                                for idx in range(4):
                                    self._f_ticks[idx] += wheel_m[idx] * TPR[idx] / circ_m
                                    self.ticks[idx] = round(self._f_ticks[idx])
                            if not self.pause_odom:
                                with self._lock:
                                    tk = tuple(self.ticks)
                                self._emit_line(f"ODOM,{seq},{tk[0]},{tk[1]},{tk[2]},{tk[3]}")
                        elif line == "STOP":
                            self.saw_stop = True
                            if self.confirm_stop:
                                self._emit_line("STOPPED,QUIT")
                            break
                finally:
                    self._done.set()
                    with self._lock:
                        if not self._out_writer.closed:
                            try:
                                self._out_writer.close()
                            except OSError:
                                pass
                    try:
                        self._in_reader.close()
                    except OSError:
                        pass
                    self.returncode = -9 if self._killed else 0

        search_ctrl = InPlaceSearchController(
            explore_target_dist_m=1.6,
            search_timeout_s=15.0,
            total_timeout_s=30.0,
        )
        mock_pi = SpinAwareMockPi(odom_period_s=0.012)
        done = Event()
        odom_est = velocity_stream.Odometry(geo)

        def driver() -> None:
            frame = 1
            bind_injected = False
            clear_injected = False
            clear_at = 0.0
            terrain_fwd_ticks = 0
            last_seq = 0
            explore_move_ticks = 0

            while not done.is_set():
                now_d = time.monotonic()
                with mock_pi._lock:
                    tk = tuple(mock_pi.ticks)
                odom_est.add(now_d, tk)
                cur_pose = odom_est.history[-1][1]
                freespace.set_grid_for_test(
                    make_fov_grid_from_world_obstacles(cur_pose, world_obs, now=now_d, frame_count=frame)
                )
                cmds = list(mock_pi.velocity_cmds)

                if search_ctrl.align_active and not bind_injected and cmds:
                    bind_injected = True
                    last_seq = cmds[-1][1]
                    mock_pi._emit_line(f"TURN_BIND,{last_seq},FL,455,49")
                elif bind_injected and not clear_injected:
                    for _, s_no, vx, vy, wz in cmds:
                        if s_no <= last_seq:
                            continue
                        last_seq = s_no
                        if (vx, vy, wz) == (85, 0, 0):
                            terrain_fwd_ticks += 1
                    if terrain_fwd_ticks >= 2:
                        clear_injected = True
                        clear_at = time.monotonic()
                        mock_pi._emit_line(f"TERRAIN_CLEAR,{cmds[-1][1]},88,80")

                if search_ctrl.explore_active:
                    explore_move_ticks += 1

                if explore_move_ticks < 4:
                    cap_t = max(now_d - 0.01, clear_at + 0.01) if clear_injected else (now_d - 0.01)
                    client.set_snapshot_for_test(
                        now_d,
                        make_http_state(
                            now_d,
                            job_id=f"p5_{frame}",
                            frame_seq=frame,
                            capture_mono=cap_t,
                            stop=False,
                            visible=False,
                            opos_id=0,
                            apos_id=APOS_ROT_LEFT_ID,
                            waypoints=[[0.01, 0.0, 0.0]],
                        ),
                    )
                else:
                    client.set_snapshot_for_test(
                        now_d,
                        make_http_state(
                            now_d,
                            job_id="p5_stop",
                            frame_seq=frame,
                            capture_mono=now_d - 0.01,
                            stop=True,
                            visible=True,
                            opos_id=412,
                            apos_id=1299,
                        ),
                    )
                    break

                frame += 1
                time.sleep(0.015)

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
                    loop_kwargs={"period_s": 0.018, "search_controller": search_ctrl},
                )
                records = read_jsonl(logpath)
        finally:
            done.set()
            t_drv.join(timeout=2.0)

        ticks = [r for r in records if r["event"] == "control_tick"]
        modes = [t["mode"] for t in ticks]
        self.assertIn("SEARCH_SPIN", modes)
        self.assertIn("EXPLORE_ALIGN", modes)
        self.assertIn("TERRAIN_EXIT", modes)
        self.assertIn("EXPLORE_MOVE", modes)
        self.assertIn(velocity_stream.STATUS_TEXT["EXPLORE_ALIGN"], stdout_buf.getvalue())

        phase_events = [r for r in records if r["event"] == "explore_phase_change"]
        self.assertTrue(
            any(e["from"] == "SEARCH_SPIN" and e["to"] == "EXPLORE_ALIGN" for e in phase_events),
            msg=f"Expected SEARCH_SPIN -> EXPLORE_ALIGN transition, got {phase_events}",
        )
        align_to_move = [
            e for e in phase_events
            if e["from"] == "EXPLORE_ALIGN" and e["to"] == "EXPLORE_MOVE" and e["reason"] == "aligned_open_corridor"
        ]
        self.assertEqual(len(align_to_move), 1, msg=f"Expected aligned_open_corridor transition, got {phase_events}")
        # Verify EXPLORE_MOVE began facing the open North corridor (+pi/2 +- 0.40 rad)
        aligned_yaw = float(align_to_move[0]["pose_odom"][2])
        self.assertLess(abs(wrap(aligned_yaw - (math.pi / 2.0))), 0.45)

        end_rec = [r for r in records if r["event"] == "session_end"][-1]
        self.assertEqual(end_rec["reason"], "AI_STOP")
        self.assertEqual(end_rec["nonzero_cmds_after_stop"], 0)


class TestPhase6MecanumDiagonalRollingTurnTerrainAndAlign(unittest.TestCase):
    def _make_pred(
        self,
        job_id: str,
        *,
        visible: bool | None = False,
        stop: bool = False,
        opos_id: int | None = 0,
        apos_id: int | None = APOS_ROT_LEFT_ID,
        waypoints: tuple[tuple[float, float, float], ...] = ((0.02, 0.0, 0.0),),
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

    def test_mecanum_diagonal_primitives_17_bounds_and_default_in_control_loop(self) -> None:
        self.assertEqual(len(DEFAULT_PRIMITIVES), 13)
        self.assertEqual(len(MECANUM_DIAGONAL_PRIMITIVES), 17)
        self.assertEqual(MECANUM_DIAGONAL_PRIMITIVES[:13], DEFAULT_PRIMITIVES)

        diag_prims = [p for p in MECANUM_DIAGONAL_PRIMITIVES if p.name.startswith("diag_")]
        self.assertEqual(
            [p.name for p in diag_prims],
            ["diag_090_l050", "diag_090_r050", "diag_075_l045", "diag_075_r045"],
        )
        for p in MECANUM_DIAGONAL_PRIMITIVES:
            self.assertFalse(
                p.vx_m_s == 0.0 and p.vy_m_s != 0.0,
                msg=f"Pure strafe primitive is forbidden: {p}",
            )
            self.assertLessEqual(abs(p.vy_m_s), 0.055 + 1e-9, msg=f"|vy| exceeds 0.04 m/s: {p}")
            self.assertLessEqual(math.hypot(p.vx_m_s, p.vy_m_s), 0.12 + 1e-9, msg=f"v_norm exceeds 0.12 m/s: {p}")
        for dp in diag_prims:
            self.assertGreater(dp.vx_m_s, abs(dp.vy_m_s))
            self.assertEqual(dp.wz_rad_s, 0.0)

        # ControlLoop initializes LocalPlanner with MECANUM_DIAGONAL_PRIMITIVES by default
        from queue import SimpleQueue

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_unit = MockPiProcess(odom_period_s=0.05)
        try:
            loop = velocity_stream.ControlLoop(
                mock_unit,
                SimpleQueue(),
                client,
                geo,
                IDENTITY,
                io.StringIO(),
                lambda: None,
            )
            self.assertEqual(loop.planner.primitives, MECANUM_DIAGONAL_PRIMITIVES)
        finally:
            mock_unit.stdin.close()
            mock_unit.stdout.close()
            mock_unit.kill()

    def test_shifted_gap_between_two_obstacles_picks_diag_primitive_wz_zero(self) -> None:
        """Gap between two obstacles straight ahead but shifted laterally:
        LocalPlanner(primitives=MECANUM_DIAGONAL_PRIMITIVES) picks diag_* (vy != 0, wz == 0)
        instead of turning in place (turn_*) or swinging wide (arc_*).
        """
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner_l = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)
        planner_r = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)

        # Left-shifted gap (center at y = +0.075 m): right obstacle at y = -0.145 m clips straight path
        # (half_width + cell_radius = 0.1515 + 0.010 = 0.1615 m), left obstacle at y = +0.30 m bounds left side.
        gap_left_obs = [
            (x, -0.145) for x in (0.32, 0.36, 0.40, 0.44, 0.48)
        ] + [
            (x, 0.30) for x in (0.32, 0.36, 0.40, 0.44, 0.48)
        ]
        grid_gap_left = make_grid_from_occupied_points(gap_left_obs, now=1.0)
        # LightNav points forward toward target behind the gap (yaw = 0.0, slight left y = +0.04 m)
        wps_left = [(0.15, 0.01, 0.0), (0.30, 0.025, 0.0), (0.45, 0.04, 0.0)]

        # 2 ticks if mild entry debounce or immediate if < -0.03 m
        dec_l = planner_l.evaluate_local(wps_left, grid_gap_left, now=1.0)
        if not dec_l.rollout_active:
            dec_l = planner_l.evaluate_local(wps_left, grid_gap_left, now=1.08)

        self.assertEqual(dec_l.action, "ROLLOUT")
        self.assertIsNotNone(dec_l.chosen_primitive)
        assert dec_l.chosen_primitive is not None and dec_l.cmd is not None
        self.assertTrue(
            dec_l.chosen_primitive.startswith("diag_"),
            msg=f"Expected diag_* for left-shifted gap, got {dec_l.chosen_primitive} ({dec_l.cmd})",
        )
        self.assertGreater(dec_l.cmd[0], 0)
        self.assertGreater(dec_l.cmd[1], 0)
        self.assertEqual(dec_l.cmd[2], 0)

        # Mirror right-shifted gap (center at y = -0.075 m) -> selects right diag_* (vy < 0, wz == 0)
        gap_right_obs = [(x, -y) for x, y in gap_left_obs]
        grid_gap_right = make_grid_from_occupied_points(gap_right_obs, now=2.0)
        wps_right = [(0.15, -0.01, 0.0), (0.30, -0.025, 0.0), (0.45, -0.04, 0.0)]
        dec_r = planner_r.evaluate_local(wps_right, grid_gap_right, now=2.0)
        if not dec_r.rollout_active:
            dec_r = planner_r.evaluate_local(wps_right, grid_gap_right, now=2.08)

        self.assertEqual(dec_r.action, "ROLLOUT")
        assert dec_r.chosen_primitive is not None and dec_r.cmd is not None
        self.assertTrue(
            dec_r.chosen_primitive.startswith("diag_"),
            msg=f"Expected diag_* for right-shifted gap, got {dec_r.chosen_primitive} ({dec_r.cmd})",
        )
        self.assertGreater(dec_r.cmd[0], 0)
        self.assertLess(dec_r.cmd[1], 0)
        self.assertEqual(dec_r.cmd[2], 0)

    def test_evaluate_rolling_turn_blocks_front_obstacle_within_16cm_lookahead(self) -> None:
        """Fixes 4447e2: obstacle 0.10 m ahead of front bumper (x_body ~ 0.25 m) was previously
        missed by 2.7 cm short check and allowed robot to creep into obstacle; now BLOCKED!
        """
        self.assertAlmostEqual(ROLLING_TURN_MIN_CHECK_DIST_M, 0.16, places=6)
        self.assertAlmostEqual(ROLLING_TURN_MIN_CLEARANCE_M, 0.02, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)
        # Front half_length_m = 0.115 + 0.035 = 0.150 m.
        # Obstacle 0.10 m ahead of front bumper -> x_body = 0.115 + 0.10 = 0.215 m (and also test x_body = 0.28 m).
        for x_obs in (0.10, 0.215, 0.28):
            planner.reset()
            grid_near = make_grid_from_occupied_points([(x_obs, 0.0), (x_obs, 0.02), (x_obs, -0.02)], now=5.0)
            dec = planner.evaluate_rolling_turn(45, 280, grid_near, now=5.0)
            self.assertEqual(
                dec.action,
                "BLOCKED",
                msg=f"evaluate_rolling_turn must BLOCK obstacle at x={x_obs} m, got {dec}",
            )
            self.assertEqual(dec.cmd, ZERO)

        # Far obstacle at x = 0.55 m (> 0.16 m check + 0.15 m half_length + 0.02 m clearance) -> PASS_THROUGH
        planner.reset()
        dec_far = planner.evaluate_rolling_turn(
            45, 280, make_grid_from_occupied_points([(0.55, 0.0)], now=6.0), now=6.0
        )
        self.assertEqual(dec_far.action, "PASS_THROUGH")

    def test_terrain_exit_85mm_s_when_clear_and_hold_zero_within_8cm_nose_guard(self) -> None:
        """Fixes RL stall & bumper ramming in TERRAIN_EXIT: vx=85 mm/s when clear, holds ZERO when
        clr < -0.02 m inside 0.08 m guard zone, never self-reverses.
        """
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)

        dec_clear = planner.evaluate_terrain_exit(make_grid_from_occupied_points([], now=1.0), now=1.0)
        self.assertEqual(dec_clear.cmd, (85, 0, 0))
        self.assertEqual(dec_clear.chosen_primitive, "terrain_exit_fwd")

        # Obstacle right ahead of bumper in 0.08 m guard zone (x = 0.19 m -> clr(0.08) ~ -0.05 m < -0.02 m)
        # Note: in Phase 5 (0.036 m guard, -0.05 m hard stop), x = 0.19 m had clr ~ -0.006 > -0.05 and rammed forward!
        planner.reset()
        grid_nose = make_grid_from_occupied_points([(0.19, 0.0)], now=2.0)
        dec_hold = planner.evaluate_terrain_exit(grid_nose, now=2.0, locked_sign=1)
        self.assertEqual(dec_hold.cmd, ZERO)
        self.assertEqual(dec_hold.chosen_primitive, "terrain_exit_hold")

    def test_explore_align_large_170_deg_turn_completes_in_10_to_11s_without_premature_timeout(self) -> None:
        """Fixes 373256 / 4447e2 / 4f9048: ~170 deg alignment at real-robot ~16 deg/s takes ~10.6 s
        and completes with aligned_open_corridor under EXPLORE_ALIGN_TIMEOUT_S = 12.0 s.
        """
        self.assertAlmostEqual(EXPLORE_ALIGN_TIMEOUT_S, 12.0, places=6)
        ctrl = InPlaceSearchController()
        ctrl.on_prediction(self._make_pred("lg0", visible=False), current_yaw=0.0, now=0.0)

        # Complete 330 deg CCW sweep ending at cur_yaw = -30 deg (-0.5236 rad),
        # while the open corridor was back near +150 deg (+2.6180 rad) -> 180 deg (~170 deg to tol) turn needed!
        target_corridor = math.radians(150.0)
        t = 0.0
        yaw = 0.0
        for k in range(1, 34):
            yaw = wrap(math.radians(10.0 * k))
            t += 0.10
            sc = 1.75 if abs(wrap(yaw - target_corridor)) < 0.05 else 0.15
            ctrl.record_heading_openness(yaw, sc, clear_depth_m=1.8 if sc > 1.0 else 0.35)
            ctrl.update_odometry(yaw, now=t)

        self.assertTrue(ctrl.align_active)
        self.assertEqual(ctrl.phase, "EXPLORE_ALIGN")
        assert ctrl.align_target_yaw_rad is not None
        align_start_t = t

        # Rotate toward target_corridor at realistic ~16.0 deg/s (0.279 rad/s -> ~10.4 s for ~167 deg)
        dt = 0.25
        rate_rad_s = math.radians(16.0)
        while ctrl.align_active and (t - align_start_t) < 13.0:
            cmd = ctrl.spin_command()
            assert cmd is not None
            step_sign = 1.0 if cmd[2] > 0 else -1.0
            yaw = wrap(yaw + step_sign * rate_rad_s * dt)
            t += dt
            ctrl.update_odometry(yaw, now=t)
            if abs((t - align_start_t) - 6.5) < 0.15:
                self.assertTrue(
                    ctrl.align_active,
                    msg="Must NOT abort with align_timeout at 6.5 s during 170-deg alignment!",
                )

        align_elapsed = t - align_start_t
        self.assertGreaterEqual(align_elapsed, 9.8)
        self.assertLess(align_elapsed, 11.5)
        self.assertFalse(ctrl.align_active)
        self.assertTrue(ctrl.explore_active)
        self.assertEqual(ctrl.phase, "EXPLORE_MOVE")
        trs = ctrl.pop_transitions()
        self.assertEqual(trs[-1]["from"], "EXPLORE_ALIGN")
        self.assertEqual(trs[-1]["to"], "EXPLORE_MOVE")
        self.assertEqual(trs[-1]["reason"], "aligned_open_corridor")
        self.assertLessEqual(abs(wrap(yaw - target_corridor)), EXPLORE_ALIGN_TOL_RAD + 1e-6)


class TestPhase61ExploreHeadingLockCloseArcGuardAndSpecularGlare(unittest.TestCase):
    def _make_calibrated_projection(self):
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
        return FloorProjection.from_homography_points(p_pts, g_pts), cam_proj

    def test_explore_move_locks_straight_corridor_heading_and_ignores_phantom_curved_lightnav_waypoints(
        self,
    ) -> None:
        """Fixes 3818ee / 32c304 / c91e43: _build_explore_trajectory() locks to best_corridor_yaw_rad
        (or entry pose[2]) and ignores 60-80 deg curved phantom LightNav trajectories when visible=False.
        """
        from queue import SimpleQueue

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        client = HttpLegacyAdapter(auto_start=False)
        mock_unit = MockPiProcess(odom_period_s=0.05)
        try:
            loop = velocity_stream.ControlLoop(
                mock_unit,
                SimpleQueue(),
                client,
                geo,
                IDENTITY,
                io.StringIO(),
                lambda: None,
            )
            self.assertIsNone(loop.explore_heading_yaw)

            corridor_yaw = math.radians(40.0)
            entry_pose = (0.10, -0.05, math.radians(34.0))
            loop.search_ctrl.explore_active = True
            loop.search_ctrl.best_corridor_yaw_rad = corridor_yaw

            # Inject a 75-deg phantom curved trajectory from LightNav while visible=False
            bend_rad = math.radians(-75.0)
            phantom_wps_body = [
                (0.25 * math.cos(bend_rad), 0.25 * math.sin(bend_rad), bend_rad),
                (0.55 * math.cos(bend_rad), 0.55 * math.sin(bend_rad), bend_rad),
                (0.85 * math.cos(bend_rad), 0.85 * math.sin(bend_rad), bend_rad),
            ]
            loop.trajectory_odom = world_trajectory(entry_pose, phantom_wps_body)

            traj1 = loop._build_explore_trajectory(entry_pose)
            self.assertAlmostEqual(loop.explore_heading_yaw, corridor_yaw, places=6)
            expected1 = world_trajectory(
                (entry_pose[0], entry_pose[1], corridor_yaw),
                velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY,
            )
            self.assertEqual(len(traj1), len(expected1))
            for got_wp, exp_wp in zip(traj1, expected1):
                for g_val, e_val in zip(got_wp, exp_wp):
                    self.assertAlmostEqual(g_val, e_val, places=7)

            # Even after P2 avoidance temporarily deflects robot yaw to +68 deg, trajectory stays
            # straight along the locked corridor_yaw from the robot's updated (x, y)!
            shifted_pose = (0.45, 0.18, math.radians(68.0))
            loop.trajectory_odom = world_trajectory(shifted_pose, phantom_wps_body)
            traj2 = loop._build_explore_trajectory(shifted_pose)
            expected2 = world_trajectory(
                (shifted_pose[0], shifted_pose[1], corridor_yaw),
                velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY,
            )
            for got_wp, exp_wp in zip(traj2, expected2):
                for g_val, e_val in zip(got_wp, exp_wp):
                    self.assertAlmostEqual(g_val, e_val, places=7)

            # Reset clears explore_heading_yaw; if best_corridor_yaw_rad is None, anchors to pose[2]
            loop.reset()
            self.assertIsNone(loop.explore_heading_yaw)
            fallback_pose = (0.20, 0.10, math.radians(-25.0))
            loop.search_ctrl.explore_active = True
            loop.search_ctrl.best_corridor_yaw_rad = None
            loop.trajectory_odom = world_trajectory(fallback_pose, phantom_wps_body)
            traj_fb = loop._build_explore_trajectory(fallback_pose)
            self.assertAlmostEqual(loop.explore_heading_yaw, fallback_pose[2], places=6)
            expected_fb = world_trajectory(fallback_pose, velocity_stream.EXPLORE_FALLBACK_WAYPOINTS_BODY)
            for got_wp, exp_wp in zip(traj_fb, expected_fb):
                for g_val, e_val in zip(got_wp, exp_wp):
                    self.assertAlmostEqual(g_val, e_val, places=7)
        finally:
            mock_unit.stdin.close()
            mock_unit.stdout.close()
            mock_unit.kill()

    def test_near_field_15pct_lamp_glare_on_dark_gray_tiles_trimmed_without_false_obstacles(self) -> None:
        """15% specular lamp reflection inside _near_mask on dark gray tile floor does not pull L_floor
        high or create phantom dark obstacles, while black table legs (L* < 10) & brown chairs are detected.
        """
        proj, cam_proj = self._make_calibrated_projection()
        est = LocalFreeSpaceEstimator(proj)

        dark_tile_rgb = _lab_to_srgb_u8(36.0, 0.0, 1.5)
        shaded_tile_rgb = _lab_to_srgb_u8(16.0, 0.0, 1.5)  # normal dark tile / evening shade (L* ~ 16 >= 10)
        lamp_glare_rgb = _lab_to_srgb_u8(78.0, 0.0, 1.5)   # bright lamp specular reflection (+42 L*)
        L_base_arr, _, _ = rgb_to_lab(np.array([[list(dark_tile_rgb)]], dtype=np.uint8))
        L_base = float(L_base_arr[0, 0])

        def make_glare_floor_image() -> np.ndarray:
            canvas = np.full((240, 320, 3), dark_tile_rgb, dtype=np.uint8)
            # Darker gray tile region further ahead (L* ~ 16: would trigger delta_L < -38 or L < 18 in Phase 6
            # if L_floor were pulled up by specular glare!)
            canvas[65:120, 60:260, :] = shaded_tile_rgb
            near_coords = np.argwhere(est._near_mask)
            n_glare = int(round(0.15 * len(near_coords)))
            glare_px = near_coords[:n_glare]
            canvas[glare_px[:, 0], glare_px[:, 1], :] = lamp_glare_rgb
            return canvas

        img_floor = make_glare_floor_image()
        snap_floor = est.process_rgb(img_floor, timestamp_mono=1.0)
        assert est._mu is not None
        est_floor_l = float(est._mu[0]) / est.l_weight
        self.assertLess(
            abs(est_floor_l - L_base),
            2.0,
            msg=f"15% lamp glare pulled L_floor to {est_floor_l:.2f} (expected ~{L_base:.2f})",
        )
        self.assertEqual(
            snap_floor.occupied_cells,
            0,
            msg=f"False dark-tile obstacles ({snap_floor.occupied_cells} cells) under 15% near-field glare",
        )

        def add_standing_obstacle(base_img: np.ndarray, obj_rgb: tuple[int, int, int]) -> np.ndarray:
            out = base_img.copy()
            u_l, v_bot = cam_proj(0.65, 0.06, 0.0)
            u_r, _ = cam_proj(0.65, -0.06, 0.0)
            _, v_top = cam_proj(0.65, 0.0, 0.35)
            u0 = max(0, int(min(u_l, u_r) * 0.5))
            u1 = min(319, int(max(u_l, u_r) * 0.5))
            r_bot = min(180, int(v_bot * 0.5))
            r_top = max(0, int(v_top * 0.5))
            out[r_top : r_bot + 1, u0 : u1 + 1, :] = obj_rgb
            return out

        # Black table leg (L* ~ 5 < 10, delta_L ~ -31 < -15) -> STILL DETECTED!
        black_leg_rgb = _lab_to_srgb_u8(5.0, 0.0, 1.0)
        est_leg = LocalFreeSpaceEstimator(proj)
        snap_leg = est_leg.process_rgb(add_standing_obstacle(img_floor, black_leg_rgb), timestamp_mono=2.0)
        self.assertGreater(snap_leg.occupied_cells, 0, msg="Black table leg (L* < 10) must be detected")

        # Brown chair (distinct chromaticity d_chroma > 2.1) -> STILL DETECTED!
        brown_chair_rgb = _lab_to_srgb_u8(26.0, 15.0, 25.0)
        est_chair = LocalFreeSpaceEstimator(proj)
        snap_chair = est_chair.process_rgb(add_standing_obstacle(img_floor, brown_chair_rgb), timestamp_mono=3.0)
        self.assertGreater(snap_chair.occupied_cells, 0, msg="Brown chair must be detected")

    def test_close_obstacle_skips_creeping_arc_050_and_prefers_turn_or_diagonal_escape(self) -> None:
        """Fixes 00e474: when native_clr < -0.10 and arc_050_* has clr_look < 0, arc_050_* is skipped so
        planner rotates in place (turn_*) or escapes diagonally (diag_*) instead of creeping into obstacle.
        """
        self.assertAlmostEqual(CLOSE_OBSTACLE_TURN_CLR_M, -0.10, places=6)
        self.assertAlmostEqual(SIDE_COMMIT_FLIP_WEIGHT, 1.20, places=6)

        geo = load_geometry(SRC_ROOT / "robot_geometry.json")

        # 1. Close front obstacle right at x=0.21..0.23 m, y=-0.05..+0.05 m:
        # arc_050_* is collision-free on short 0.6s horizon (+0.0024 m) but crashes on 0.36 m lookahead (clr_look < 0).
        # Planner must skip creeping arc_050_* and choose in-place turn_l280 / turn_r280!
        planner_turn = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)
        close_wide_obs = [
            (x, y)
            for x in (0.21, 0.23)
            for y in (-0.05, -0.01, 0.01, 0.05)
        ]
        grid_close = make_grid_from_occupied_points(close_wide_obs, now=1.0)
        arc_050_l = next(p for p in MECANUM_DIAGONAL_PRIMITIVES if p.name == "arc_050_l320")
        short_clr = twist_clearance(
            grid_close.occupied_xy,
            planner_turn.footprint,
            arc_050_l.vx_m_s * planner_turn.horizon_s,
            0.0,
            arc_050_l.wz_rad_s * planner_turn.horizon_s,
        )
        look_clr = planner_turn._rollout_lookahead_clearance(grid_close.occupied_xy, arc_050_l)
        self.assertGreaterEqual(short_clr, 0.0)
        self.assertLess(look_clr, 0.0)

        dec_turn = planner_turn.evaluate_local([(0.30, 0.02, 0.05)], grid_close, now=1.0)
        assert dec_turn.min_clearance_m is not None and dec_turn.chosen_primitive is not None
        self.assertLess(dec_turn.min_clearance_m, CLOSE_OBSTACLE_TURN_CLR_M)
        self.assertEqual(dec_turn.action, "ROLLOUT")
        self.assertFalse(
            dec_turn.chosen_primitive.startswith("arc_050_"),
            msg=f"Must skip creeping arc_050_*, got {dec_turn.chosen_primitive}",
        )
        self.assertEqual(dec_turn.chosen_primitive, "turn_l280")
        self.assertEqual(dec_turn.cmd, (0, 0, 280))

        # Strong w_flip = 1.20 holds left commitment even if next LightNav waypoint pulls hard right
        dec_commit = planner_turn.evaluate_local([(0.30, -0.18, -0.65)], grid_close, now=1.08)
        self.assertEqual(dec_commit.chosen_primitive, "turn_l280")
        self.assertEqual(planner_turn.avoid_side, 1)

        # 2. Close right-offset obstacle where arc_050_l320 still hits lookahead (< 0) while diag_090_l050
        # clears lookahead cleanly (>= 0): planner escapes via diag_* instead of creeping with arc_050_*!
        planner_diag = LocalPlanner(geo, primitives=MECANUM_DIAGONAL_PRIMITIVES)
        close_offset_obs = [
            (x, y)
            for x in (0.195, 0.22, 0.25)
            for y in (-0.20, -0.17, -0.145)
        ] + [(0.34, 0.30), (0.38, 0.30)]
        grid_diag = make_grid_from_occupied_points(close_offset_obs, now=2.0)
        wps_into_right = [(0.15, -0.05, -0.10), (0.30, -0.12, -0.20)]
        dec_diag = planner_diag.evaluate_local(wps_into_right, grid_diag, now=2.0)
        assert dec_diag.min_clearance_m is not None and dec_diag.chosen_primitive is not None
        self.assertLess(dec_diag.min_clearance_m, CLOSE_OBSTACLE_TURN_CLR_M)
        self.assertFalse(dec_diag.chosen_primitive.startswith("arc_050_"))
        self.assertTrue(
            dec_diag.chosen_primitive.startswith("diag_") or dec_diag.chosen_primitive.startswith("arc_080_"),
            msg=f"Expected clean escape (diag_* or wide arc_080_*), got {dec_diag.chosen_primitive}",
        )




class TestPhase66TerrainExitReverseFallback(unittest.TestCase):
    def test_terrain_exit_reverses_when_front_blocked_and_unlocked_and_holds_when_forward_locked(self) -> None:
        geo = load_geometry(SRC_ROOT / "robot_geometry.json")
        planner = LocalPlanner(geo)
        grid_front_blocked = make_grid_from_occupied_points([(0.16, 0.0)], now=10.0)
        dec_unlocked = planner.evaluate_terrain_exit(
            grid_front_blocked, now=10.0, check_dist_m=TERRAIN_EXIT_GUARD_DIST_M, locked_sign=0
        )
        self.assertEqual(dec_unlocked.cmd, (-85, 0, 0))
        self.assertEqual(dec_unlocked.chosen_primitive, "terrain_exit_rev")

        dec_locked_fwd = planner.evaluate_terrain_exit(
            grid_front_blocked, now=10.2, check_dist_m=TERRAIN_EXIT_GUARD_DIST_M, locked_sign=1
        )
        self.assertEqual(dec_locked_fwd.cmd, ZERO)
        self.assertEqual(dec_locked_fwd.chosen_primitive, "terrain_exit_hold")


if __name__ == "__main__":
    unittest.main(verbosity=2)
