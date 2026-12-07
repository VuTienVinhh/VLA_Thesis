"""Short-term odometry-referenced local obstacle memory for Layer P2.

Classical geometry + wheel odometry only (no external AI, no object/color heuristics):
- Stores observed OCCUPIED points in the odom frame (20 mm voxel keyed) with a short
  TTL = 3.5 s and radius <= 1.2 m around the robot to bound wheel-odometry drift.
- Clears stored points that fall inside directly observed CELL_FREE cells of a fresh
  frame (prevents ghost obstacles), while PRESERVING points in CELL_UNKNOWN or outside
  the camera FOV / lateral blind zones until TTL expires or the robot rear clears them.
- Projects retained memory points back into the current robot body frame and merges
  them with the current frame's OCCUPIED points via a 20 mm voxel filter.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .local_freespace import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_SIZE_M,
    GRID_CELLS,
    GRID_X_MIN_M,
    GRID_Y_MIN_M,
    FreeSpaceGrid,
)
from .passage_geometry import SingleMarginFootprint

MEMORY_TTL_S = 3.5
MEMORY_MAX_RADIUS_M = 1.2
MEMORY_VOXEL_M = CELL_SIZE_M  # 20 mm
REAR_CLEAR_BUFFER_M = 0.04    # Extra buffer behind full corner-rotation envelope


@dataclass(frozen=True)
class ObstacleMemorySnapshot:
    """Merged body-frame obstacle points and active memory cell count for one P2 tick."""

    occupied_xy: np.ndarray  # float64 (K, 2) in current robot body frame
    memory_cells: int        # Active 20 mm obstacle voxels currently held in memory


def _body_to_odom_xy(
    local_xy: np.ndarray,
    pose: tuple[float, float, float],
) -> np.ndarray:
    """Transform (N, 2) body-frame points into odom-frame (ox, oy) at `pose`."""
    if local_xy.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    c = math.cos(pyaw)
    s = math.sin(pyaw)
    lx = local_xy[:, 0]
    ly = local_xy[:, 1]
    ox = px + c * lx - s * ly
    oy = py + s * lx + c * ly
    return np.column_stack((ox, oy))


def _odom_to_body_xy(
    odom_xy: np.ndarray,
    pose: tuple[float, float, float],
) -> np.ndarray:
    """Transform (N, 2) odom-frame points into body-frame (lx, ly) at `pose`."""
    if odom_xy.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    c = math.cos(pyaw)
    s = math.sin(pyaw)
    dx = odom_xy[:, 0] - px
    dy = odom_xy[:, 1] - py
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return np.column_stack((lx, ly))


def merge_voxel_20mm(
    primary_xy: np.ndarray,
    secondary_xy: np.ndarray,
    *,
    voxel_m: float = MEMORY_VOXEL_M,
) -> np.ndarray:
    """Merge two (N, 2) body-frame point sets with a 20 mm voxel filter.

    `primary_xy` (current-frame direct observations) claims voxels first so single-frame
    coordinates remain bit-identical; `secondary_xy` fills unseen blind-spot voxels.
    """
    p_empty = primary_xy.size == 0
    s_empty = secondary_xy.size == 0
    if p_empty and s_empty:
        return np.empty((0, 2), dtype=np.float64)
    if s_empty:
        pts = np.asarray(primary_xy, dtype=np.float64).reshape(-1, 2)
    elif p_empty:
        pts = np.asarray(secondary_xy, dtype=np.float64).reshape(-1, 2)
    else:
        pts = np.vstack(
            (
                np.asarray(primary_xy, dtype=np.float64).reshape(-1, 2),
                np.asarray(secondary_xy, dtype=np.float64).reshape(-1, 2),
            )
        )

    inv_v = 1.0 / float(voxel_m)
    vx = np.floor(pts[:, 0] * inv_v).astype(np.int64)
    vy = np.floor(pts[:, 1] * inv_v).astype(np.int64)
    # Pack signed 32-bit voxel coordinates into a single int64 key for fast np.unique
    keys = ((vx + (1 << 29)) << 31) | ((vy + (1 << 29)) & 0x7FFFFFFF)
    _, first_idx = np.unique(keys, return_index=True)
    first_idx.sort()  # Preserve primary-first ordering
    return pts[first_idx]


class LocalObstacleMemory:
    """Short-term odometry-aligned obstacle memory with free-space clearing."""

    def __init__(
        self,
        geometry=None,
        *,
        footprint: SingleMarginFootprint | None = None,
        ttl_s: float = MEMORY_TTL_S,
        max_radius_m: float = MEMORY_MAX_RADIUS_M,
        voxel_m: float = MEMORY_VOXEL_M,
        rear_clear_x_m: float | None = None,
    ) -> None:
        if footprint is not None:
            fp = footprint
        elif geometry is not None:
            fp = SingleMarginFootprint.from_geometry(geometry)
        else:
            fp = SingleMarginFootprint(half_width_m=0.1875, half_length_m=0.1675)

        self.footprint = fp
        self.ttl_s = float(ttl_s)
        self.max_radius_m = float(max_radius_m)
        self.voxel_m = float(voxel_m)
        self.rear_clear_x_m = (
            float(rear_clear_x_m)
            if rear_clear_x_m is not None
            else -(fp.corner_radius_m + fp.cell_radius_m + REAR_CLEAR_BUFFER_M)
        )

        # (ix_odom, iy_odom) -> (ox_m, oy_m, seen_mono)
        self._voxels: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._last_ingest_token: tuple | None = None

    @property
    def cell_count(self) -> int:
        return len(self._voxels)

    def reset(self) -> None:
        """Clear all remembered obstacle voxels (called on STOP or session start)."""
        self._voxels.clear()
        self._last_ingest_token = None

    def _prune_at_pose(
        self,
        robot_pose: tuple[float, float, float],
        now: float,
    ) -> None:
        """Evict expired (> TTL), out-of-radius (> 1.2 m), or rear-passed voxels."""
        if not self._voxels:
            return
        r_sq_max = self.max_radius_m * self.max_radius_m
        rear_cut = self.rear_clear_x_m
        ttl = self.ttl_s

        keys = list(self._voxels.keys())
        vals = np.asarray([self._voxels[k] for k in keys], dtype=np.float64)
        ages = float(now) - vals[:, 2]
        local_xy = _odom_to_body_xy(vals[:, :2], robot_pose)
        r_sq = local_xy[:, 0] * local_xy[:, 0] + local_xy[:, 1] * local_xy[:, 1]

        keep_mask = (ages <= ttl) & (r_sq <= r_sq_max) & (local_xy[:, 0] >= rear_cut)
        if not np.all(keep_mask):
            for k, keep in zip(keys, keep_mask):
                if not keep:
                    self._voxels.pop(k, None)

    def _clear_observed_free_space(
        self,
        grid: FreeSpaceGrid,
        obs_pose: tuple[float, float, float],
    ) -> None:
        """Delete stored voxels that project into directly observed open CELL_FREE cells.

        A 1-cell neighborhood guard around current-frame CELL_OCCUPIED cells prevents
        sub-cell quantization jitter from eroding active obstacle contact edges, while
        vanished obstacles in open floor are cleared immediately.
        """
        if not self._voxels or grid.free_cells == 0:
            return

        occ = grid.grid == CELL_OCCUPIED
        if np.any(occ):
            padded = np.pad(occ, 1, mode="constant", constant_values=False)
            near_occ = (
                padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
                | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
                | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
            )
        else:
            near_occ = occ

        keys = list(self._voxels.keys())
        odom_pts = np.asarray([[self._voxels[k][0], self._voxels[k][1]] for k in keys], dtype=np.float64)
        obs_local = _odom_to_body_xy(odom_pts, obs_pose)

        ix = np.floor((obs_local[:, 0] - GRID_X_MIN_M) / CELL_SIZE_M).astype(np.int64)
        iy = np.floor((obs_local[:, 1] - GRID_Y_MIN_M) / CELL_SIZE_M).astype(np.int64)
        in_bounds = (ix >= 0) & (ix < GRID_CELLS) & (iy >= 0) & (iy >= GRID_CELLS - GRID_CELLS) & (iy < GRID_CELLS)
        if not np.any(in_bounds):
            return

        for idx in np.nonzero(in_bounds)[0]:
            r, c = int(ix[idx]), int(iy[idx])
            if int(grid.grid[r, c]) == CELL_FREE and not bool(near_occ[r, c]):
                self._voxels.pop(keys[idx], None)

    def _insert_occupied(
        self,
        occupied_body_xy: np.ndarray,
        obs_pose: tuple[float, float, float],
        robot_pose: tuple[float, float, float],
        obs_ts: float,
    ) -> None:
        """Project newly observed OCCUPIED cells into odom and store within <= 1.2 m."""
        if occupied_body_xy.size == 0:
            return

        odom_pts = _body_to_odom_xy(occupied_body_xy, obs_pose)
        cur_local = _odom_to_body_xy(odom_pts, robot_pose)
        r_sq = cur_local[:, 0] * cur_local[:, 0] + cur_local[:, 1] * cur_local[:, 1]
        valid = (r_sq <= self.max_radius_m * self.max_radius_m) & (cur_local[:, 0] >= self.rear_clear_x_m)
        if not np.any(valid):
            return

        inv_v = 1.0 / self.voxel_m
        kept_odom = odom_pts[valid]
        vxs = np.floor(kept_odom[:, 0] * inv_v).astype(np.int64)
        vys = np.floor(kept_odom[:, 1] * inv_v).astype(np.int64)
        for i in range(len(kept_odom)):
            self._voxels[(int(vxs[i]), int(vys[i]))] = (
                float(kept_odom[i, 0]),
                float(kept_odom[i, 1]),
                float(obs_ts),
            )

    def update(
        self,
        grid: FreeSpaceGrid | None,
        robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        now: float = 0.0,
        *,
        capture_pose: tuple[float, float, float] | None = None,
    ) -> ObstacleMemorySnapshot:
        """Update obstacle memory and return merged 20 mm body-frame occupied points."""
        now_f = float(now)
        self._prune_at_pose(robot_pose, now_f)

        if grid is None:
            if not self._voxels:
                return ObstacleMemorySnapshot(np.empty((0, 2), dtype=np.float64), 0)
            odom_pts = np.asarray([[v[0], v[1]] for v in self._voxels.values()], dtype=np.float64)
            mem_local = _odom_to_body_xy(odom_pts, robot_pose)
            merged = merge_voxel_20mm(np.empty((0, 2), dtype=np.float64), mem_local, voxel_m=self.voxel_m)
            return ObstacleMemorySnapshot(merged, len(self._voxels))

        obs_pose = capture_pose if capture_pose is not None else robot_pose
        # Use grid.timestamp_mono when aligned with the same clock as `now`, else `now`
        dt_grid = now_f - float(grid.timestamp_mono)
        obs_ts = float(grid.timestamp_mono) if (0.0 <= dt_grid <= self.ttl_s) else now_f

        if not grid.stale:
            if capture_pose is not None:
                # Async camera stream: ingest each distinct camera snapshot once
                token: tuple = ("async", id(grid), grid.timestamp_mono, grid.frame_count)
            else:
                # Direct synchronous call: re-evaluate whenever grid or pose changes
                token = (
                    "sync",
                    id(grid),
                    grid.timestamp_mono,
                    grid.frame_count,
                    round(float(robot_pose[0]), 4),
                    round(float(robot_pose[1]), 4),
                    round(float(robot_pose[2]), 4),
                )
            if token != self._last_ingest_token:
                self._last_ingest_token = token
                self._clear_observed_free_space(grid, obs_pose)
                self._insert_occupied(grid.occupied_xy, obs_pose, robot_pose, obs_ts)

        if self._voxels:
            odom_pts = np.asarray([[v[0], v[1]] for v in self._voxels.values()], dtype=np.float64)
            mem_local = _odom_to_body_xy(odom_pts, robot_pose)
        else:
            mem_local = np.empty((0, 2), dtype=np.float64)

        if grid.stale or grid.occupied_xy.size == 0:
            cur_local = np.empty((0, 2), dtype=np.float64)
        elif obs_pose == robot_pose:
            cur_local = grid.occupied_xy
        else:
            cur_local = _odom_to_body_xy(_body_to_odom_xy(grid.occupied_xy, obs_pose), robot_pose)

        merged = merge_voxel_20mm(cur_local, mem_local, voxel_m=self.voxel_m)
        return ObstacleMemorySnapshot(merged, len(self._voxels))
