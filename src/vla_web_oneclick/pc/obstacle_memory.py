"""Short-term odometry-referenced local obstacle memory for Layer P2.

Classical geometry + wheel odometry only (no external AI, no object/color heuristics):
- Promotes observed OCCUPIED voxels into long-term odom memory (20 mm voxel keyed,
  TTL = 3.5 s, radius <= 1.2 m) ONLY when confirmed across 2 consecutive fresh camera
  frames within a 1-voxel (3x3) neighborhood, blocking 1-frame floor noise from turning
  into 3.5 s ghosts while keeping current-frame points active with zero latency.
- Clears stored points that fall inside directly observed CELL_FREE cells of a fresh
  frame (prevents ghost obstacles), while PRESERVING points in CELL_UNKNOWN or outside
  the camera FOV / lateral blind zones until TTL expires or the robot rear clears them.
- Supports targeted TTL shortening (`purge_older_than`) when stuck in `standstill`
  with an empty live camera view (`occupied_cells == 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .local_freespace import (
    CELL_FREE,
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

        # Long-term confirmed memory: (ix_odom, iy_odom) -> (ox_m, oy_m, seen_mono)
        self._voxels: dict[tuple[int, int], tuple[float, float, float]] = {}
        # 1-frame candidate buffer from the immediately preceding fresh camera frame
        self._pending_voxels: dict[tuple[int, int], tuple[float, float]] = {}
        self._pending_ts: float | None = None
        self._last_ingest_token: tuple | None = None

    @property
    def cell_count(self) -> int:
        return len(self._voxels)

    def reset(self) -> None:
        """Clear all remembered and pending obstacle voxels (called on STOP or session start)."""
        self._voxels.clear()
        self._pending_voxels.clear()
        self._pending_ts = None
        self._last_ingest_token = None

    def purge_older_than(self, now: float, max_age_s: float = 1.2) -> int:
        """Evict remembered voxels older than `max_age_s` (used to clear ghosts during standstill)."""
        cutoff = float(max_age_s)
        now_f = float(now)
        if self._pending_ts is not None and (now_f - self._pending_ts) > cutoff:
            self._pending_voxels.clear()
            self._pending_ts = None
        if not self._voxels:
            return 0
        stale_keys = [k for k, v in self._voxels.items() if (now_f - v[2]) > cutoff]
        for k in stale_keys:
            self._voxels.pop(k, None)
        return len(stale_keys)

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
        """Delete stored voxels that project into interior directly observed CELL_FREE floor.

        Requiring a full 3x3 CELL_FREE neighborhood around (r, c) prevents sub-cell (<=10 mm)
        quantization jitter from eroding active obstacle edges (adjacent to CELL_OCCUPIED) or
        lateral/near FOV boundary corners (adjacent to CELL_UNKNOWN), while vanished obstacles
        in open floor are cleared immediately.
        """
        if not self._voxels or grid.free_cells == 0:
            return

        is_free = grid.grid == CELL_FREE
        padded_free = np.pad(is_free, 1, mode="constant", constant_values=False)
        interior_free = (
            padded_free[:-2, :-2] & padded_free[:-2, 1:-1] & padded_free[:-2, 2:]
            & padded_free[1:-1, :-2] & padded_free[1:-1, 1:-1] & padded_free[1:-1, 2:]
            & padded_free[2:, :-2] & padded_free[2:, 1:-1] & padded_free[2:, 2:]
        )

        keys = list(self._voxels.keys())
        odom_pts = np.asarray([[self._voxels[k][0], self._voxels[k][1]] for k in keys], dtype=np.float64)
        obs_local = _odom_to_body_xy(odom_pts, obs_pose)

        ix = np.floor((obs_local[:, 0] - GRID_X_MIN_M) / CELL_SIZE_M).astype(np.int64)
        iy = np.floor((obs_local[:, 1] - GRID_Y_MIN_M) / CELL_SIZE_M).astype(np.int64)
        in_bounds = (ix >= 0) & (ix < GRID_CELLS) & (iy >= 0) & (iy < GRID_CELLS)
        if not np.any(in_bounds):
            return

        for idx in np.nonzero(in_bounds)[0]:
            r, c = int(ix[idx]), int(iy[idx])
            if bool(interior_free[r, c]):
                self._voxels.pop(keys[idx], None)

    def _insert_occupied(
        self,
        occupied_body_xy: np.ndarray,
        obs_pose: tuple[float, float, float],
        robot_pose: tuple[float, float, float],
        obs_ts: float,
    ) -> None:
        """Promote newly observed OCCUPIED cells into 3.5 s odom memory only if seen across
        2 consecutive fresh camera frames (1-voxel 3x3 neighborhood tolerance for odom drift).
        """
        ts_f = float(obs_ts)
        if occupied_body_xy.size == 0:
            self._pending_voxels.clear()
            self._pending_ts = ts_f
            return

        odom_pts = _body_to_odom_xy(occupied_body_xy, obs_pose)
        cur_local = _odom_to_body_xy(odom_pts, robot_pose)
        r_sq = cur_local[:, 0] * cur_local[:, 0] + cur_local[:, 1] * cur_local[:, 1]
        valid = (r_sq <= self.max_radius_m * self.max_radius_m) & (cur_local[:, 0] >= self.rear_clear_x_m)
        if not np.any(valid):
            self._pending_voxels.clear()
            self._pending_ts = ts_f
            return

        inv_v = 1.0 / self.voxel_m
        kept_odom = odom_pts[valid]
        vxs = np.floor(kept_odom[:, 0] * inv_v).astype(np.int64)
        vys = np.floor(kept_odom[:, 1] * inv_v).astype(np.int64)

        frame_voxels: dict[tuple[int, int], tuple[float, float]] = {}
        for i in range(len(kept_odom)):
            frame_voxels[(int(vxs[i]), int(vys[i]))] = (
                float(kept_odom[i, 0]),
                float(kept_odom[i, 1]),
            )

        prev_confirmed = set(self._voxels.keys())
        pending_fresh = (
            bool(self._pending_voxels)
            and self._pending_ts is not None
            and (-1e-6 <= (ts_f - self._pending_ts) <= self.ttl_s)
        )
        prev_pending = set(self._pending_voxels.keys()) if pending_fresh else set()

        if prev_confirmed or prev_pending:
            for (kx, ky), (ox, oy) in frame_voxels.items():
                matched = False
                for dx in (-1, 0, 1):
                    nx = kx + dx
                    for dy in (-1, 0, 1):
                        nk = (nx, ky + dy)
                        if nk in prev_confirmed or nk in prev_pending:
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    self._voxels[(kx, ky)] = (ox, oy, ts_f)

        self._pending_voxels = frame_voxels
        self._pending_ts = ts_f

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
            # Ingest each distinct camera frame snapshot at most once (even when P2 ticks faster than camera FPS)
            token: tuple = (id(grid), grid.timestamp_mono, grid.frame_count)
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
