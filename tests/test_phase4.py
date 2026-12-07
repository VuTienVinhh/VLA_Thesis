"""Phase 4 automated unit & mock integration tests.

Covers:
1. LocalObstacleMemory: out-of-FOV / lateral blind-spot retention (TTL = 3.5 s, radius <= 1.2 m)
   preventing reverse right-turn collisions (reproducing 094550 & 094650), plus rear-pass pruning.
2. Free-space clearing when an obstacle disappears in directly observed CELL_FREE floor (no ghost
   obstacles), automatic TTL expiration after 3.5 s, 1.2 m radius bound, and reset() clearing.
3. Side Commitment (avoid_side + w_flip = 0.35) preventing left-right oscillation across intermediate
   straight ticks, and 4-tick handback hysteresis (HANDBACK_HYSTERESIS_TICKS = 4).
4. Closed-loop multi-obstacle slalom (2 staggered obstacles on opposite sides with realistic FOV)
   and regression verification that the 610 mm corridor still PASSES.
5. End-to-end velocity_stream Phase 4 verification (PC_BUILD == "VLA_DEV_PHASE4", memory_cells in
   safety_eval JSONL, P1 AI_STOP immediate zeroing & memory reset, and 7 legacy R22 files removed).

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
from pc.lightnav_client import HttpLegacyAdapter  # noqa: E402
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
    HANDBACK_HYSTERESIS_TICKS,
    SIDE_COMMIT_FLIP_WEIGHT,
    LocalPlanner,
)
from pc.mecanum_tracker import MecanumTracker, ZERO  # noqa: E402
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

        # Step 1 (t=10.0s): Obstacle is visible in FOV -> triggers left avoidance & stores in memory
        pose0 = (0.0, 0.0, 0.0)
        grid0 = make_fov_grid_from_world_obstacles(pose0, right_obs_odom, now=10.0, frame_count=1)
        self.assertGreater(grid0.occupied_cells, 0)

        dec0 = planner.evaluate_local([(0.35, 0.0, 0.0)], grid0, now=10.0, robot_pose=pose0)
        self.assertEqual(dec0.action, "ROLLOUT")
        self.assertIsNotNone(dec0.cmd)
        assert dec0.cmd is not None
        self.assertGreater(dec0.cmd[2], 0, msg="Must steer left (wz > 0) around right-center obstacle")
        self.assertEqual(planner.avoid_side, 1)
        self.assertGreater(dec0.memory_cells, 0)

        # Step 2 (t=11.2s, within 3.5s TTL): Robot avoided left & yawed left to pose=(0.24, 0.12, +0.28).
        # The obstacle at (0.38..0.46, -0.16..-0.02) is now beside the right flank outside the right
        # camera FOV / below the bottom mask (single-frame grid only sees 2 specks ahead at y~0.0).
        pose_blind = (0.24, 0.12, 0.28)
        grid_blind = make_fov_grid_from_world_obstacles(
            pose_blind,
            right_obs_odom,
            now=11.2,
            frame_count=2,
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
        seen_odom_obs = _odom_to_body_xy(grid0.occupied_xy, (0.0, 0.0, 0.0))  # identity at pose0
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
        grid_past = make_fov_grid_from_world_obstacles(pose_past, [], now=12.5, frame_count=3)
        dec_past = planner.evaluate(traj_odom, pose_past, grid_past, now=12.5)
        self.assertEqual(dec_past.memory_cells, 0)

    def test_free_space_clearing_no_ghost_and_ttl_radius_and_reset(self) -> None:
        geo = self._real_geometry()
        mem = LocalObstacleMemory(geo)

        obs_pts = [(0.50, 0.0), (0.50, 0.02), (0.52, 0.0)]
        grid_obs = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), obs_pts, now=20.0, frame_count=1)
        snap1 = mem.update(grid_obs, (0.0, 0.0, 0.0), now=20.0)
        self.assertGreaterEqual(snap1.memory_cells, 2)

        # 1. Obstacle disappears in directly observed CELL_FREE floor -> immediately cleared (no ghost)
        grid_free = make_fov_grid_from_world_obstacles((0.0, 0.0, 0.0), [], now=20.1, frame_count=2)
        self.assertEqual(grid_free.cell_state_at(0.50, 0.0), CELL_FREE)
        snap_cleared = mem.update(grid_free, (0.0, 0.0, 0.0), now=20.1)
        self.assertEqual(snap_cleared.memory_cells, 0)
        self.assertEqual(len(snap_cleared.occupied_xy), 0)

        # 2. Obstacle enters UNKNOWN blind spot -> kept up to TTL=3.5s, evicted right after 3.5s
        snap2 = mem.update(grid_obs, (0.0, 0.0, 0.0), now=30.0)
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
            frame_count=3,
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
        mem.update(grid_obs, (0.0, 0.0, 0.0), now=40.0)
        self.assertGreater(mem.cell_count, 0)
        # Robot at (-0.80, 0, 0) -> obstacle at x_odom=0.50 is 1.30 m away (> 1.2 m)
        snap_far = mem.update(grid_all_unknown, (-0.80, 0.0, 0.0), now=40.2)
        self.assertEqual(snap_far.memory_cells, 0)

        # 4. reset() clears everything immediately
        mem.update(grid_obs, (0.0, 0.0, 0.0), now=50.0)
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
            grid_610 = make_corridor_grid(0.610, y_offset_m=offset)
            dec = planner.evaluate_local(fwd_path, grid_610, now=float(idx))
            self.assertEqual(dec.action, "PASS_THROUGH")
            self.assertTrue(dec.lightnav_safe)
            self.assertFalse(dec.rollout_active)
            self.assertGreater(dec.memory_cells, 0)
            clr = polyline_clearance(fwd_path, grid_610.occupied_xy, fp)
            self.assertGreater(clr, 0.055)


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
        self.assertEqual(velocity_stream.PC_BUILD, "VLA_DEV_PHASE4")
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
        self.assertEqual(start_rec["pc_build"], "VLA_DEV_PHASE4")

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
