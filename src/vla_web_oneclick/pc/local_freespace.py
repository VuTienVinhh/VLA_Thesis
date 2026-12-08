"""Self-supervised 3-state (FREE / OCCUPIED / UNKNOWN) local free-space estimator.

Classical computer vision only (pure NumPy + PIL):
- No external AI models.
- No hardcoded floor or object colors.
- CIE-Lab (de-weighted L* for shadow tolerance + chromaticity a*, b*) + Sobel gradient
  + adaptive near-field floor model (EMA) + bottom-up column raycast onto a 2.0m x 2.0m
  (20 mm resolution, 100 x 100) robot-frame occupancy grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from threading import Event, Lock, Thread
import time
from typing import Sequence
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .floor_projection import FloorProjection

# 3-state cell codes
CELL_UNKNOWN = 0
CELL_FREE = 1
CELL_OCCUPIED = 2

# Local robot-frame grid specification (ARCHITECTURE.md §3.1)
GRID_SIZE_M = 2.0
CELL_SIZE_M = 0.02
GRID_CELLS = 100  # 2.0 m / 0.02 m
GRID_X_MIN_M = 0.0
GRID_X_MAX_M = 2.0
GRID_Y_MIN_M = -1.0
GRID_Y_MAX_M = 1.0

# Working image resolution (2x sharper than legacy 160x120)
WORK_WIDTH = 320
WORK_HEIGHT = 240

# Default live camera endpoints (8785 proxy first, Pi MJPEG fallback)
DEFAULT_CAMERA_URLS: tuple[str, ...] = (
    "http://127.0.0.1:8785/frame.jpg",
    "http://192.168.1.45:8080/frame.jpg",
)


@dataclass(frozen=True)
class FreeSpaceGrid:
    """Immutable snapshot of the 2.0m x 2.0m local 3-state occupancy grid."""

    grid: np.ndarray                      # uint8 (100, 100): 0=UNKNOWN, 1=FREE, 2=OCCUPIED
    occupied_xy: np.ndarray               # float64 (M, 2): robot-frame (x_fwd_m, y_left_m) centers
    occupied_cells: int
    free_cells: int
    unknown_cells: int
    free_ratio: float
    unknown_ratio: float
    timestamp_mono: float
    frame_count: int
    calibration_mode: str
    stale: bool = False

    def cell_state_at(self, x_m: float, y_m: float) -> int:
        ix = int(math.floor((x_m - GRID_X_MIN_M) / CELL_SIZE_M))
        iy = int(math.floor((y_m - GRID_Y_MIN_M) / CELL_SIZE_M))
        if 0 <= ix < GRID_CELLS and 0 <= iy < GRID_CELLS:
            return int(self.grid[ix, iy])
        return CELL_UNKNOWN


def rgb_to_lab(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8 RGB image (H, W, 3) to CIE-Lab (L*, a*, b*) using pure NumPy."""
    rgb = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    # Exact sRGB transfer function
    lin = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))

    # Linear RGB -> CIE XYZ (D65 reference white)
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 7.787
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), kappa * x + (16.0 / 116.0))
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), kappa * y + (16.0 / 116.0))
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), kappa * z + (16.0 / 116.0))

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return L, a, b_ch


def sobel_magnitude(channel: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude |nabla I| on a 2D float image."""
    p = np.pad(channel, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    return np.hypot(gx, gy)


def default_chassis_mask(width: int = WORK_WIDTH, height: int = WORK_HEIGHT) -> np.ndarray:
    """Static boolean mask (True = chassis/Control Hub/wires excluded from raycast)."""
    mask = np.zeros((height, width), dtype=bool)
    # Exclude bottom 23% containing ORC Control Hub + wire bundle (v >= 370 on 640x480)
    bottom_cut = int(round(height * 0.77))
    mask[bottom_cut:, :] = True
    return mask


def score_forward_corridor(grid: FreeSpaceGrid) -> tuple[float, float]:
    """Score forward corridor openness in 0.20 <= x <= 1.80 m, |y| <= 0.25 m.

    Returns `(openness_score, clear_depth_m)` rounded to 4 decimals.
    """
    xs = GRID_X_MIN_M + (np.arange(GRID_CELLS, dtype=np.float64) + 0.5) * CELL_SIZE_M
    ys = GRID_Y_MIN_M + (np.arange(GRID_CELLS, dtype=np.float64) + 0.5) * CELL_SIZE_M
    x_mask = (xs >= 0.20 - 1e-9) & (xs <= 1.80 + 1e-9)
    y_mask = np.abs(ys) <= 0.25 + 1e-9

    band = grid.grid[np.ix_(x_mask, y_mask)]
    total_cells = int(band.size)
    if total_cells <= 0:
        return (0.0, 0.0)

    occ_rows = np.any(band == CELL_OCCUPIED, axis=1)
    if np.any(occ_rows):
        band_xs = xs[x_mask]
        clear_depth_m = float(np.min(band_xs[occ_rows]))
    else:
        clear_depth_m = 1.80

    free_cells = int(np.count_nonzero(band == CELL_FREE))
    free_cone_ratio = float(free_cells) / float(total_cells)
    openness_score = clear_depth_m * (0.4 + 0.6 * free_cone_ratio)
    if clear_depth_m < 0.45:
        openness_score *= 0.25
    return (round(openness_score, 4), round(clear_depth_m, 4))


class LocalFreeSpaceEstimator:
    """Background MJPEG reader + self-supervised 3-state floor free-space estimator."""

    def __init__(
        self,
        projection: FloorProjection,
        *,
        camera_urls: Sequence[str] = DEFAULT_CAMERA_URLS,
        work_size: tuple[int, int] = (WORK_WIDTH, WORK_HEIGHT),
        chassis_mask: np.ndarray | None = None,
        l_weight: float = 0.22,
        sigma_floor: tuple[float, float, float] = (4.5, 4.0, 4.0),
        maha_threshold: float = 3.5,
        edge_threshold: float = 20.0,
        chroma_shadow_threshold: float = 2.1,
        shadow_max_dark_dl: float = 38.0,
        glare_max_bright_dl: float = 45.0,
        min_dark_l_star: float = 10.0,
        min_obstacle_run_px: int = 5,
        min_contact_hits: int = 3,
        ema_alpha: float = 0.15,
        poll_period_s: float = 0.12,
        http_timeout_s: float = 0.35,
        max_grid_age_s: float = 1.5,
    ) -> None:
        self.projection = projection
        self.camera_urls = tuple(camera_urls)
        self.work_w = int(work_size[0])
        self.work_h = int(work_size[1])
        self.chassis_mask = (
            np.asarray(chassis_mask, dtype=bool)
            if chassis_mask is not None
            else default_chassis_mask(self.work_w, self.work_h)
        )
        if self.chassis_mask.shape != (self.work_h, self.work_w):
            raise ValueError("chassis_mask shape must match (work_h, work_w)")

        self.l_weight = float(l_weight)
        self.var_floor = np.asarray([s * s for s in sigma_floor], dtype=np.float64)
        self.maha_threshold = float(maha_threshold)
        self.edge_threshold = float(edge_threshold)
        self.chroma_shadow_threshold = float(chroma_shadow_threshold)
        self.shadow_max_dark_dl = float(shadow_max_dark_dl)
        self.glare_max_bright_dl = float(glare_max_bright_dl)
        self.min_dark_l_star = float(min_dark_l_star)
        self.min_obstacle_run_px = max(2, int(min_obstacle_run_px))
        self.min_contact_hits = max(1, int(min_contact_hits))
        self.ema_alpha = float(ema_alpha)
        self.poll_period_s = float(poll_period_s)
        self.http_timeout_s = float(http_timeout_s)
        self.max_grid_age_s = float(max_grid_age_s)

        # Adaptive near-field floor model state (mean & covariance in [w_L*L*, a*, b*])
        self._mu: np.ndarray | None = None
        self._cov: np.ndarray | None = None
        self._miss_adapt_count: int = 0
        self._frame_count: int = 0

        # Precompute pixel -> floor projection lookup tables once for speed
        uu, vv = np.meshgrid(
            np.arange(self.work_w, dtype=np.float64) + 0.5,
            np.arange(self.work_h, dtype=np.float64) + 0.5,
        )
        gx, gy, gvalid = self.projection.pixels_to_ground(
            uu, vv, img_w=self.work_w, img_h=self.work_h
        )
        in_grid = (
            gvalid
            & (~self.chassis_mask)
            & (gx >= 0.18)
            & (gx < GRID_X_MAX_M)
            & (gy >= GRID_Y_MIN_M)
            & (gy < GRID_Y_MAX_M)
        )
        self._gx = gx
        self._gy = gy
        self._valid = in_grid
        self._ix = np.clip(np.floor((gx - GRID_X_MIN_M) / CELL_SIZE_M).astype(np.int32), 0, GRID_CELLS - 1)
        self._iy = np.clip(np.floor((gy - GRID_Y_MIN_M) / CELL_SIZE_M).astype(np.int32), 0, GRID_CELLS - 1)

        # Near-field sampling region for self-supervised floor modeling
        near_proj = in_grid & (gx >= 0.30) & (gx <= 0.80) & (np.abs(gy) <= 0.30)
        if int(np.count_nonzero(near_proj)) >= 120:
            self._near_mask = near_proj
        else:
            fallback = np.zeros((self.work_h, self.work_w), dtype=bool)
            r0, r1 = int(self.work_h * 0.58), int(self.work_h * 0.76)
            c0, c1 = int(self.work_w * 0.25), int(self.work_w * 0.75)
            fallback[r0:r1, c0:c1] = True
            self._near_mask = fallback & (~self.chassis_mask)

        # Background reader state
        self._lock = Lock()
        self._latest: FreeSpaceGrid | None = None
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._active_url_idx: int = 0

    def reset_model(self) -> None:
        """Reset adaptive floor statistics (e.g. between sessions)."""
        with self._lock:
            self._mu = None
            self._cov = None
            self._miss_adapt_count = 0

    def start(self) -> None:
        """Start the background camera polling thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = Thread(target=self._poll_loop, name="local_freespace", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the background polling thread cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def latest_grid(self, now: float | None = None) -> FreeSpaceGrid | None:
        """Return the latest 3-state FreeSpaceGrid (or None if no frame received yet)."""
        with self._lock:
            snap = self._latest
        if snap is None:
            return None
        t = time.monotonic() if now is None else float(now)
        if (t - snap.timestamp_mono) > self.max_grid_age_s:
            return FreeSpaceGrid(
                grid=snap.grid,
                occupied_xy=snap.occupied_xy,
                occupied_cells=snap.occupied_cells,
                free_cells=snap.free_cells,
                unknown_cells=snap.unknown_cells,
                free_ratio=snap.free_ratio,
                unknown_ratio=snap.unknown_ratio,
                timestamp_mono=snap.timestamp_mono,
                frame_count=snap.frame_count,
                calibration_mode=snap.calibration_mode,
                stale=True,
            )
        return snap

    def set_grid_for_test(self, grid: FreeSpaceGrid) -> None:
        """Inject a deterministic FreeSpaceGrid snapshot for unit/integration testing."""
        with self._lock:
            self._latest = grid

    def _fetch_jpeg_frame(self) -> np.ndarray | None:
        if not self.camera_urls:
            return None
        n_urls = len(self.camera_urls)
        for offset in range(n_urls):
            idx = (self._active_url_idx + offset) % n_urls
            url = self.camera_urls[idx]
            try:
                req = Request(url, headers={"Cache-Control": "no-cache"})
                with urlopen(req, timeout=self.http_timeout_s) as resp:
                    raw = resp.read()
                img = Image.open(BytesIO(raw)).convert("RGB")
                if img.size != (self.work_w, self.work_h):
                    img = img.resize((self.work_w, self.work_h), Image.Resampling.BILINEAR)
                self._active_url_idx = idx
                return np.asarray(img, dtype=np.uint8)
            except Exception:
                continue
        return None

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            rgb = self._fetch_jpeg_frame()
            if rgb is not None:
                try:
                    snap = self.process_rgb(rgb, timestamp_mono=t0)
                    with self._lock:
                        self._latest = snap
                except Exception:
                    pass
            elapsed = time.monotonic() - t0
            wait_s = max(0.01, self.poll_period_s - elapsed)
            self._stop_event.wait(wait_s)

    def _update_floor_model(self, feat: np.ndarray, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Update self-supervised near-field floor (mu, cov_inv) via robust median + slow EMA."""
        low_grad = self._near_mask & (grad < self.edge_threshold * 0.75)
        samples = feat[low_grad]
        if len(samples) < 40:
            samples = feat[self._near_mask]

        if len(samples) >= 40:
            l_cap = float(np.percentile(samples[:, 0], 80.0))
            trimmed = samples[samples[:, 0] <= l_cap + 1e-9]
            if len(trimmed) >= 20:
                samples = trimmed

        if len(samples) >= 20:
            med = np.median(samples, axis=0)
            mad = np.median(np.abs(samples - med), axis=0)
            band = np.maximum(2.5 * 1.4826 * mad, np.sqrt(self.var_floor) * 1.2)
            inliers = samples[np.all(np.abs(samples - med) <= band, axis=1)]
            if len(inliers) < 16:
                inliers = samples
            mu_frame = np.mean(inliers, axis=0)
            centered = inliers - mu_frame
            cov_frame = (centered.T @ centered) / max(1, len(inliers) - 1)
            cov_frame = cov_frame + np.diag(self.var_floor)

            if self._mu is None or self._cov is None:
                self._mu = mu_frame
                self._cov = cov_frame
                self._miss_adapt_count = 0
            else:
                # Reject sudden near-field occlusion spikes unless sustained across >=6 frames
                cov_inv_prev = np.linalg.inv(self._cov)
                diff = mu_frame - self._mu
                shift = math.sqrt(max(0.0, float(diff @ cov_inv_prev @ diff)))
                if shift <= 2.2:
                    a = self.ema_alpha
                    self._mu = (1.0 - a) * self._mu + a * mu_frame
                    self._cov = (1.0 - a) * self._cov + a * cov_frame
                    self._miss_adapt_count = 0
                else:
                    self._miss_adapt_count += 1
                    if self._miss_adapt_count >= 6:
                        self._mu = mu_frame
                        self._cov = cov_frame
                        self._miss_adapt_count = 0

        if self._mu is None or self._cov is None:
            # Degenerate empty mask fallback
            self._mu = np.mean(feat.reshape(-1, 3), axis=0)
            self._cov = np.diag(self.var_floor)

        cov_reg = self._cov + np.diag(self.var_floor * 0.25)
        return self._mu, np.linalg.inv(cov_reg)

    def process_rgb(
        self,
        rgb: np.ndarray,
        *,
        timestamp_mono: float | None = None,
    ) -> FreeSpaceGrid:
        """Estimate the 3-state 2.0m x 2.0m local occupancy grid from one RGB image."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (H, W, 3)")
        if rgb.shape[0] != self.work_h or rgb.shape[1] != self.work_w:
            img = Image.fromarray(rgb.astype(np.uint8)).resize(
                (self.work_w, self.work_h), Image.Resampling.BILINEAR
            )
            rgb = np.asarray(img, dtype=np.uint8)

        ts = time.monotonic() if timestamp_mono is None else float(timestamp_mono)
        L, a, b_ch = rgb_to_lab(rgb)
        grad_l = sobel_magnitude(L)
        grad_chroma = np.hypot(sobel_magnitude(a), sobel_magnitude(b_ch))

        # Feature vector per pixel: [w_L * L*, a*, b*] (shadow-tolerant, color-agnostic)
        feat = np.stack((self.l_weight * L, a, b_ch), axis=-1).astype(np.float64)
        mu, cov_inv = self._update_floor_model(feat, grad_l)

        diff = feat - mu.reshape(1, 1, 3)
        # Vectorized Mahalanobis distance squared: sum_ij diff_i * cov_inv_ij * diff_j
        maha_sq = np.einsum("hwc,cd,hwd->hw", diff, cov_inv, diff)
        d_maha = np.sqrt(np.maximum(maha_sq, 0.0))

        # 2D chromaticity Mahalanobis distance on (a*, b*) marginal covariance cov_reg[1:, 1:]
        assert self._cov is not None
        cov_reg = self._cov + np.diag(self.var_floor * 0.25)
        cov_chroma_inv = np.linalg.inv(cov_reg[1:, 1:])
        diff_chroma = diff[:, :, 1:]
        chroma_sq = np.einsum("hwc,cd,hwd->hw", diff_chroma, cov_chroma_inv, diff_chroma)
        d_chroma = np.sqrt(np.maximum(chroma_sq, 0.0))

        floor_l = float(mu[0]) / max(self.l_weight, 1e-6)
        delta_L = L - floor_l
        pure_illum_shift = (
            (d_chroma <= self.chroma_shadow_threshold)
            & (delta_L >= -self.shadow_max_dark_dl)
            & (delta_L <= self.glare_max_bright_dl)
            & (L >= self.min_dark_l_star)
        )
        # Dark/black obstacles (e.g. black table legs) remain detected even when achromatic
        dark_obstacle = (delta_L < -self.shadow_max_dark_dl) | (
            (L < self.min_dark_l_star) & (delta_L < -15.0)
        )

        # Non-floor evidence: color/luminance anomaly, chroma boundary, or strong luminance edge
        # accompanied by non-trivial appearance shift (suppressing pure floor shadows & sun glare).
        color_anom = ((d_maha > self.maha_threshold) | dark_obstacle) & (~pure_illum_shift)
        edge_anom = (grad_chroma > 8.0) | (
            (grad_l > self.edge_threshold)
            & ((d_maha > self.maha_threshold * 0.72) | dark_obstacle)
            & (~pure_illum_shift)
        )
        non_floor = (color_anom | edge_anom) & (~self.chassis_mask)

        # Vectorized bottom-up column raycast (flip vertically so r=0 is bottom row)
        nf_up = non_floor[::-1, :]
        valid_up = self._valid[::-1, :]
        ix_up = self._ix[::-1, :]
        iy_up = self._iy[::-1, :]

        k = self.min_obstacle_run_px
        H = self.work_h
        # Build sustained vertical run of k consecutive non-floor pixels starting at r
        run_k = np.ones((H, self.work_w), dtype=bool)
        for shift in range(k):
            end = H - shift
            run_k[:end, :] &= nf_up[shift:, :]
            if shift > 0:
                run_k[end:, :] = False
        # Require contact pixel r itself to project validly onto the floor grid
        hit_candidates = run_k & valid_up

        has_hit = np.any(hit_candidates, axis=0)
        first_hit_r = np.argmax(hit_candidates, axis=0)
        effective_stop_r = np.where(has_hit, first_hit_r, H)

        row_idx = np.arange(H, dtype=np.int32)[:, None]
        below_hit = row_idx < effective_stop_r[None, :]
        free_px = valid_up & below_hit & (~nf_up)

        grid = np.full((GRID_CELLS, GRID_CELLS), CELL_UNKNOWN, dtype=np.uint8)

        # Mark FREE cells observed along unbroken floor rays
        if np.any(free_px):
            grid[ix_up[free_px], iy_up[free_px]] = CELL_FREE

        # Collect bottom contact hits for OCCUPIED cells (filter 1-pixel noise specks)
        if np.any(has_hit):
            hit_cols = np.nonzero(has_hit)[0]
            hit_rows = first_hit_r[hit_cols]
            occ_ix = ix_up[hit_rows, hit_cols]
            occ_iy = iy_up[hit_rows, hit_cols]

            # Count contact column hits per cell and 3x3 neighborhood support
            hit_counts = np.zeros((GRID_CELLS, GRID_CELLS), dtype=np.int32)
            np.add.at(hit_counts, (occ_ix, occ_iy), 1)
            # Also count adjacent hits so a narrow obstacle straddling a cell boundary isn't dropped
            padded = np.pad(hit_counts, 1, mode="constant")
            local_support = (
                padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
            )
            occ_mask = (hit_counts >= 1) & (local_support >= self.min_contact_hits)
            grid[occ_mask] = CELL_OCCUPIED

        occ_indices = np.argwhere(grid == CELL_OCCUPIED)
        if len(occ_indices) > 0:
            occ_xy = np.column_stack(
                (
                    GRID_X_MIN_M + (occ_indices[:, 0].astype(np.float64) + 0.5) * CELL_SIZE_M,
                    GRID_Y_MIN_M + (occ_indices[:, 1].astype(np.float64) + 0.5) * CELL_SIZE_M,
                )
            )
        else:
            occ_xy = np.empty((0, 2), dtype=np.float64)

        total = float(GRID_CELLS * GRID_CELLS)
        occ_count = int(len(occ_indices))
        free_count = int(np.count_nonzero(grid == CELL_FREE))
        unk_count = int(GRID_CELLS * GRID_CELLS - occ_count - free_count)
        self._frame_count += 1

        return FreeSpaceGrid(
            grid=grid,
            occupied_xy=occ_xy,
            occupied_cells=occ_count,
            free_cells=free_count,
            unknown_cells=unk_count,
            free_ratio=round(free_count / total, 4),
            unknown_ratio=round(unk_count / total, 4),
            timestamp_mono=ts,
            frame_count=self._frame_count,
            calibration_mode=self.projection.mode,
            stale=False,
        )
