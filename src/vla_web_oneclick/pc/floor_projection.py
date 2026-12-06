"""Ground-plane projection supporting 2D Homography, 3-mark fallback, and safe uncalibrated mode.

Coordinate convention (robot body frame, meters):
- Origin (0, 0): center of the Mecanum chassis on the floor plane.
- +x: forward ahead of the robot.
- +y: left of the robot.
- Image pixels (u, v): top-left origin, canonical size 640x480 (scaled automatically for other sizes).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HOMOGRAPHY_CONFIG = "floor_homography.json"
LEGACY_3MARK_CONFIG = "floor_camera_r21.json"

CANONICAL_WIDTH = 640
CANONICAL_HEIGHT = 480

# Conservative defaults for legacy 3-mark / uncalibrated fallback (160x120 coordinates).
DEFAULT_FOCAL_160 = 94.0
DEFAULT_CX_160 = 80.0
DEFAULT_HORIZON_160 = 51.0
DEFAULT_GROUND_SCALE_160 = 14.0
DEFAULT_CAMERA_FORWARD_M = 0.10
DEFAULT_HALF_LENGTH_M = 0.1325

DEFAULT_Z_MAX_CALIBRATED_M = 1.60
DEFAULT_Z_MAX_UNCALIBRATED_M = 1.10
DEFAULT_X_MIN_M = 0.05
DEFAULT_Y_ABS_MAX_M = 1.50
MAX_CALIBRATION_REPROJ_ERR_MM = 15.0


def _is_finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for numerical stability in DLT."""
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    dists = np.hypot(shifted[:, 0], shifted[:, 1])
    mean_dist = float(np.mean(dists))
    if not math.isfinite(mean_dist) or mean_dist < 1e-9:
        raise ValueError("Calibration points are degenerate (coincident).")
    scale = math.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.column_stack((pts, np.ones(len(pts), dtype=np.float64)))
    norm_h = (T @ pts_h.T).T
    return norm_h[:, :2], T


def _check_non_collinear(pts: np.ndarray, tol: float = 1e-6) -> None:
    centered = pts - np.mean(pts, axis=0)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    if len(s) < 2 or s[0] < tol or (s[1] / s[0]) < 1e-3:
        raise ValueError("Calibration points are nearly collinear; spread points across floor x and y.")


def compute_homography_dlt(
    pixel_points: Sequence[tuple[float, float]],
    ground_points: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, float, float]:
    """Compute 2D homography H: (u, v, 1) -> (x_m, y_m, 1) via normalized DLT.

    Returns:
        (H, rms_reproj_err_mm, max_reproj_err_mm)
    """
    if len(pixel_points) != len(ground_points) or len(pixel_points) < 4:
        raise ValueError("2D Homography requires at least 4 (u, v) <-> (x_m, y_m) correspondences.")

    src = np.asarray(pixel_points, dtype=np.float64)
    dst = np.asarray(ground_points, dtype=np.float64)
    if src.shape[1] != 2 or dst.shape[1] != 2:
        raise ValueError("Points must be Nx2 arrays.")
    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Calibration points must contain only finite numbers.")

    _check_non_collinear(src)
    _check_non_collinear(dst)

    src_n, T_s = _normalize_points_2d(src)
    dst_n, T_d = _normalize_points_2d(dst)

    n = len(src)
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        u, v = src_n[i, 0], src_n[i, 1]
        x, y = dst_n[i, 0], dst_n[i, 1]
        A[2 * i] = [-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y]

    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_d) @ H_norm @ T_s

    if abs(float(H[2, 2])) > 1e-12:
        H = H / float(H[2, 2])
    if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("Degenerate homography matrix; check correspondence geometry.")

    # Orient H so all calibration points have positive projective denominator w.
    src_h = np.column_stack((src, np.ones(n, dtype=np.float64)))
    proj = (H @ src_h.T).T
    if float(np.mean(proj[:, 2])) < 0.0:
        H = -H
        proj = -proj
    if np.any(proj[:, 2] <= 1e-6):
        raise ValueError("Homography horizon crosses calibration points; check point ordering.")

    pred_xy = proj[:, :2] / proj[:, 2:3]
    errs_mm = 1000.0 * np.hypot(pred_xy[:, 0] - dst[:, 0], pred_xy[:, 1] - dst[:, 1])
    rms_mm = float(math.sqrt(float(np.mean(errs_mm * errs_mm))))
    max_mm = float(np.max(errs_mm))
    return H, rms_mm, max_mm


@dataclass(frozen=True)
class ThreeMarkParams:
    """Parameters for backward-compatible 3-mark vertical floor calibration."""

    horizon_160: float
    scale_160: float
    bias_m: float
    half_length_m: float
    fx_160: float = DEFAULT_FOCAL_160
    cx_160: float = DEFAULT_CX_160
    camera_forward_m: float = DEFAULT_CAMERA_FORWARD_M
    valid_rows_160: tuple[float, float] = ()


def fit_three_mark_params(
    marks: Sequence[tuple[float, float]],
    half_length_m: float = DEFAULT_HALF_LENGTH_M,
    *,
    fx_160: float = DEFAULT_FOCAL_160,
    cx_160: float = DEFAULT_CX_160,
    camera_forward_m: float = DEFAULT_CAMERA_FORWARD_M,
) -> ThreeMarkParams:
    """Fit legacy 3-mark calibration from 3 (v_640, distance_from_bumper_cm) marks."""
    if len(marks) != 3:
        raise ValueError("Can 3 vach san o khoang cach khac nhau.")
    (v1, d1), (v2, d2), (v3, d3) = [(float(v) / 4.0, float(cm) / 100.0) for v, cm in marks]
    if (
        not all(math.isfinite(n) for n in (v1, v2, v3, d1, d2, d3))
        or not (109.0 > v1 > v2 + 2.0 and v2 > v3 + 2.0 and v3 > 25.0)
        or not (0.05 <= d1 < d2 - 0.08 and d2 < d3 - 0.15 and d3 <= 2.0)
    ):
        raise ValueError("Thu tu vach sai hoac qua gan nhau. Chon vach gan truoc.")
    q = ((d2 - d1) / (d3 - d2)) * ((v2 - v3) / (v1 - v2))
    if not 0.0 < q < 1.0:
        raise ValueError("Vi tri vach khong phu hop phep chieu mat san.")
    horizon = (v3 - q * v1) / (1.0 - q)
    scale = (d2 - d1) * (v1 - horizon) * (v2 - horizon) / (v1 - v2)
    bias = d1 - scale / (v1 - horizon) + half_length_m - camera_forward_m
    if not (-5.0 < horizon < v3 - 2.0) or not (1.5 < scale < 65.0) or abs(bias) > 0.45:
        raise ValueError("Phep chieu khong hop ly. Kiem tra vach va don vi cm.")
    return ThreeMarkParams(
        horizon_160=horizon,
        scale_160=scale,
        bias_m=bias,
        half_length_m=half_length_m,
        fx_160=float(fx_160),
        cx_160=float(cx_160),
        camera_forward_m=float(camera_forward_m),
        valid_rows_160=(v3, v1),
    )


class FloorProjection:
    """Unified pixel <-> ground-plane projection supporting homography, 3-mark, and fallback."""

    def __init__(
        self,
        *,
        mode: str = "uncalibrated",
        homography: np.ndarray | None = None,
        three_mark: ThreeMarkParams | None = None,
        reproj_err_mm: float | None = None,
        max_err_mm: float | None = None,
        z_max_m: float | None = None,
        x_min_m: float = DEFAULT_X_MIN_M,
        y_abs_max_m: float = DEFAULT_Y_ABS_MAX_M,
        canonical_size: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT),
        source_path: str | None = None,
    ) -> None:
        if mode not in ("homography", "3mark", "uncalibrated"):
            raise ValueError(f"Unsupported FloorProjection mode: {mode}")
        self.mode = mode
        self.calibrated = mode in ("homography", "3mark")
        self.reproj_err_mm = None if reproj_err_mm is None else round(float(reproj_err_mm), 3)
        self.max_err_mm = None if max_err_mm is None else round(float(max_err_mm), 3)
        self.canonical_width = int(canonical_size[0])
        self.canonical_height = int(canonical_size[1])
        self.x_min_m = float(x_min_m)
        self.y_abs_max_m = float(y_abs_max_m)
        self.source_path = source_path

        if z_max_m is not None:
            self.z_max_m = float(z_max_m)
        elif self.calibrated:
            self.z_max_m = DEFAULT_Z_MAX_CALIBRATED_M
        else:
            self.z_max_m = DEFAULT_Z_MAX_UNCALIBRATED_M

        self.H: np.ndarray | None = None
        self.H_inv: np.ndarray | None = None
        self.three_mark: ThreeMarkParams | None = None

        if mode == "homography":
            if homography is None:
                raise ValueError("homography matrix is required for homography mode.")
            H = np.asarray(homography, dtype=np.float64)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)):
                raise ValueError("homography must be a finite 3x3 matrix.")
            self.H = H
            self.H_inv = np.linalg.inv(H)
        else:
            self.three_mark = three_mark or ThreeMarkParams(
                horizon_160=DEFAULT_HORIZON_160,
                scale_160=DEFAULT_GROUND_SCALE_160,
                bias_m=0.0,
                half_length_m=DEFAULT_HALF_LENGTH_M,
            )

    @classmethod
    def from_homography_points(
        cls,
        pixel_points: Sequence[tuple[float, float]],
        ground_points: Sequence[tuple[float, float]],
        *,
        max_reproj_err_mm: float = MAX_CALIBRATION_REPROJ_ERR_MM,
        z_max_m: float = DEFAULT_Z_MAX_CALIBRATED_M,
        canonical_size: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT),
        source_path: str | None = None,
    ) -> "FloorProjection":
        H, rms_mm, max_mm = compute_homography_dlt(pixel_points, ground_points)
        if max_reproj_err_mm is not None and rms_mm > float(max_reproj_err_mm):
            raise ValueError(
                f"Homography reprojection error {rms_mm:.2f} mm exceeds limit {max_reproj_err_mm:.1f} mm."
            )
        return cls(
            mode="homography",
            homography=H,
            reproj_err_mm=rms_mm,
            max_err_mm=max_mm,
            z_max_m=z_max_m,
            canonical_size=canonical_size,
            source_path=source_path,
        )

    @classmethod
    def from_homography_dict(
        cls,
        payload: dict[str, Any],
        *,
        max_reproj_err_mm: float = MAX_CALIBRATION_REPROJ_ERR_MM,
        source_path: str | None = None,
    ) -> "FloorProjection":
        size_raw = payload.get("image_size", [CANONICAL_WIDTH, CANONICAL_HEIGHT])
        canonical_size = (int(size_raw[0]), int(size_raw[1]))
        z_max_m = float(payload.get("z_max_m", DEFAULT_Z_MAX_CALIBRATED_M))

        raw_points = payload.get("points")
        if isinstance(raw_points, list) and len(raw_points) >= 4:
            pixel_pts: list[tuple[float, float]] = []
            ground_pts: list[tuple[float, float]] = []
            for item in raw_points:
                if isinstance(item, dict):
                    u = float(item["u"])
                    v = float(item["v"])
                    if "x_m" in item and "y_m" in item:
                        x_m, y_m = float(item["x_m"]), float(item["y_m"])
                    elif "x_cm" in item and "y_cm" in item:
                        x_m, y_m = float(item["x_cm"]) / 100.0, float(item["y_cm"]) / 100.0
                    else:
                        raise ValueError("Point dict must contain (x_m, y_m) or (x_cm, y_cm).")
                elif isinstance(item, (list, tuple)) and len(item) == 4:
                    u, v, x_m, y_m = (float(val) for val in item)
                else:
                    raise ValueError("Invalid point entry in floor_homography.json.")
                pixel_pts.append((u, v))
                ground_pts.append((x_m, y_m))
            return cls.from_homography_points(
                pixel_pts,
                ground_pts,
                max_reproj_err_mm=max_reproj_err_mm,
                z_max_m=z_max_m,
                canonical_size=canonical_size,
                source_path=source_path,
            )

        H_raw = payload.get("H_img_to_ground") or payload.get("homography")
        if H_raw is None:
            raise ValueError("floor_homography.json must define >=4 'points' or 'H_img_to_ground'.")
        reproj = payload.get("reproj_err_mm")
        max_err = payload.get("max_err_mm")
        return cls(
            mode="homography",
            homography=np.asarray(H_raw, dtype=np.float64),
            reproj_err_mm=float(reproj) if _is_finite(reproj) else None,
            max_err_mm=float(max_err) if _is_finite(max_err) else None,
            z_max_m=z_max_m,
            canonical_size=canonical_size,
            source_path=source_path,
        )

    @classmethod
    def from_three_marks(
        cls,
        marks: Sequence[tuple[float, float]],
        half_length_m: float = DEFAULT_HALF_LENGTH_M,
        *,
        fx_160: float = DEFAULT_FOCAL_160,
        cx_160: float = DEFAULT_CX_160,
        camera_forward_m: float = DEFAULT_CAMERA_FORWARD_M,
        z_max_m: float = DEFAULT_Z_MAX_CALIBRATED_M,
        source_path: str | None = None,
    ) -> "FloorProjection":
        params = fit_three_mark_params(
            marks,
            half_length_m=half_length_m,
            fx_160=fx_160,
            cx_160=cx_160,
            camera_forward_m=camera_forward_m,
        )
        return cls(
            mode="3mark",
            three_mark=params,
            reproj_err_mm=0.0,
            max_err_mm=0.0,
            z_max_m=z_max_m,
            source_path=source_path,
        )

    @classmethod
    def uncalibrated(
        cls,
        half_length_m: float = DEFAULT_HALF_LENGTH_M,
        *,
        z_max_m: float = DEFAULT_Z_MAX_UNCALIBRATED_M,
    ) -> "FloorProjection":
        return cls(
            mode="uncalibrated",
            three_mark=ThreeMarkParams(
                horizon_160=DEFAULT_HORIZON_160,
                scale_160=DEFAULT_GROUND_SCALE_160,
                bias_m=0.0,
                half_length_m=float(half_length_m),
            ),
            reproj_err_mm=None,
            z_max_m=z_max_m,
        )

    def calibration_info(self) -> dict[str, Any]:
        """Metadata payload for session_start JSONL logging."""
        return {
            "mode": self.mode,
            "reproj_err_mm": self.reproj_err_mm,
            "calibrated": self.calibrated,
            "z_max_m": round(self.z_max_m, 3),
        }

    def pixel_to_ground(
        self,
        u: float,
        v: float,
        *,
        img_w: int = CANONICAL_WIDTH,
        img_h: int = CANONICAL_HEIGHT,
    ) -> tuple[float, float] | None:
        """Project one image pixel (u, v) onto the robot-frame ground plane (x_fwd_m, y_left_m)."""
        u_c = float(u) * (self.canonical_width / float(img_w))
        v_c = float(v) * (self.canonical_height / float(img_h))

        if self.mode == "homography":
            assert self.H is not None
            w = self.H[2, 0] * u_c + self.H[2, 1] * v_c + self.H[2, 2]
            if w <= 1e-6:
                return None
            x = (self.H[0, 0] * u_c + self.H[0, 1] * v_c + self.H[0, 2]) / w
            y = (self.H[1, 0] * u_c + self.H[1, 1] * v_c + self.H[1, 2]) / w
            if not (math.isfinite(x) and math.isfinite(y)):
                return None
            if not (self.x_min_m <= x <= self.z_max_m and abs(y) <= self.y_abs_max_m):
                return None
            return (float(x), float(y))

        assert self.three_mark is not None
        p = self.three_mark
        col_160 = u_c / 4.0
        row_160 = v_c / 4.0
        denom = row_160 - p.horizon_160
        if denom <= 1.0:
            return None
        z = p.scale_160 / denom + p.bias_m
        if not (0.04 <= z <= 2.5):
            return None
        x = z + p.camera_forward_m
        y = (p.cx_160 - col_160) * z / p.fx_160
        if not (self.x_min_m <= x <= self.z_max_m and abs(y) <= self.y_abs_max_m):
            return None
        return (float(x), float(y))

    def pixels_to_ground(
        self,
        u: np.ndarray,
        v: np.ndarray,
        *,
        img_w: int = CANONICAL_WIDTH,
        img_h: int = CANONICAL_HEIGHT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized pixel -> ground projection returning (x_m, y_m, valid_mask)."""
        u_c = np.asarray(u, dtype=np.float64) * (self.canonical_width / float(img_w))
        v_c = np.asarray(v, dtype=np.float64) * (self.canonical_height / float(img_h))

        if self.mode == "homography":
            assert self.H is not None
            w = self.H[2, 0] * u_c + self.H[2, 1] * v_c + self.H[2, 2]
            valid = w > 1e-6
            safe_w = np.where(valid, w, 1.0)
            x = (self.H[0, 0] * u_c + self.H[0, 1] * v_c + self.H[0, 2]) / safe_w
            y = (self.H[1, 0] * u_c + self.H[1, 1] * v_c + self.H[1, 2]) / safe_w
            valid = (
                valid
                & np.isfinite(x)
                & np.isfinite(y)
                & (x >= self.x_min_m)
                & (x <= self.z_max_m)
                & (np.abs(y) <= self.y_abs_max_m)
            )
            return x, y, valid

        assert self.three_mark is not None
        p = self.three_mark
        col_160 = u_c / 4.0
        row_160 = v_c / 4.0
        denom = row_160 - p.horizon_160
        valid = denom > 1.0
        safe_denom = np.where(valid, denom, 1.0)
        z = p.scale_160 / safe_denom + p.bias_m
        valid = valid & (z >= 0.04) & (z <= 2.5)
        x = z + p.camera_forward_m
        y = (p.cx_160 - col_160) * z / p.fx_160
        valid = (
            valid
            & np.isfinite(x)
            & np.isfinite(y)
            & (x >= self.x_min_m)
            & (x <= self.z_max_m)
            & (np.abs(y) <= self.y_abs_max_m)
        )
        return x, y, valid

    def ground_to_pixel(
        self,
        x_m: float,
        y_m: float,
        *,
        img_w: int = CANONICAL_WIDTH,
        img_h: int = CANONICAL_HEIGHT,
    ) -> tuple[float, float] | None:
        """Inverse projection from robot-frame ground point (x_m, y_m) to image pixel (u, v)."""
        sx = float(img_w) / self.canonical_width
        sy = float(img_h) / self.canonical_height

        if self.mode == "homography":
            assert self.H_inv is not None
            w = self.H_inv[2, 0] * x_m + self.H_inv[2, 1] * y_m + self.H_inv[2, 2]
            if abs(w) <= 1e-9:
                return None
            u_c = (self.H_inv[0, 0] * x_m + self.H_inv[0, 1] * y_m + self.H_inv[0, 2]) / w
            v_c = (self.H_inv[1, 0] * x_m + self.H_inv[1, 1] * y_m + self.H_inv[1, 2]) / w
            if not (math.isfinite(u_c) and math.isfinite(v_c)):
                return None
            return (float(u_c * sx), float(v_c * sy))

        assert self.three_mark is not None
        p = self.three_mark
        z = float(x_m) - p.camera_forward_m
        if z <= max(0.025, p.bias_m + 0.025):
            return None
        row_160 = p.horizon_160 + p.scale_160 / (z - p.bias_m)
        col_160 = p.cx_160 - p.fx_160 * float(y_m) / z
        return (float(col_160 * 4.0 * sx), float(row_160 * 4.0 * sy))

    def depth_160(self, row_160: float) -> float:
        """Backward-compatible longitudinal depth estimate for a 160x120 image row."""
        if self.mode == "homography":
            pt = self.pixel_to_ground(
                self.canonical_width * 0.5,
                row_160 * (self.canonical_height / 120.0),
                img_w=self.canonical_width,
                img_h=self.canonical_height,
            )
            if pt is None:
                return self.z_max_m
            return max(0.06, min(2.5, pt[0] - DEFAULT_CAMERA_FORWARD_M))
        assert self.three_mark is not None
        p = self.three_mark
        return max(0.06, min(2.5, p.scale_160 / max(1.0, row_160 - p.horizon_160) + p.bias_m))


def load_floor_projection(
    config_dir: Path | str,
    *,
    half_length_m: float = DEFAULT_HALF_LENGTH_M,
    max_reproj_err_mm: float = MAX_CALIBRATION_REPROJ_ERR_MM,
) -> FloorProjection:
    """Load floor projection with strict priority: homography -> 3mark -> uncalibrated fallback.

    Never writes or fabricates calibration files on disk.
    """
    base = Path(config_dir)
    homo_path = base / HOMOGRAPHY_CONFIG
    if homo_path.is_file():
        payload = json.loads(homo_path.read_text(encoding="utf-8-sig"))
        return FloorProjection.from_homography_dict(
            payload,
            max_reproj_err_mm=max_reproj_err_mm,
            source_path=str(homo_path),
        )

    mark_path = base / LEGACY_3MARK_CONFIG
    if mark_path.is_file():
        payload = json.loads(mark_path.read_text(encoding="utf-8-sig"))
        marks = payload.get("marks")
        if marks is not None:
            return FloorProjection.from_three_marks(
                marks,
                half_length_m=float(payload.get("half_length_m", half_length_m)),
                fx_160=float(payload.get("fx_160", DEFAULT_FOCAL_160)),
                cx_160=float(payload.get("cx_160", DEFAULT_CX_160)),
                camera_forward_m=float(payload.get("camera_forward_m", DEFAULT_CAMERA_FORWARD_M)),
                source_path=str(mark_path),
            )

    return FloorProjection.uncalibrated(half_length_m=half_length_m)
