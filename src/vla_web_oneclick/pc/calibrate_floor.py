"""Interactive & CLI floor calibration tool supporting 2D Homography (>=4 pts) and legacy 3-mark."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Sequence
from urllib.request import urlopen

from PIL import Image

from .floor_projection import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    HOMOGRAPHY_CONFIG,
    LEGACY_3MARK_CONFIG,
    MAX_CALIBRATION_REPROJ_ERR_MM,
    FloorProjection,
    compute_homography_dlt,
    fit_three_mark_params,
)
from .velocity_geometry import load_geometry

DEFAULT_FRAME_URLS = (
    "http://127.0.0.1:8785/frame.jpg",
    "http://192.168.1.45:8080/frame.jpg",
)

# Default 6 floor reference marks (x_fwd_cm, y_left_cm) from robot center.
DEFAULT_HOMOGRAPHY_TARGETS_CM: tuple[tuple[float, float], ...] = (
    (40.0, 20.0),
    (40.0, -20.0),
    (80.0, 30.0),
    (80.0, -30.0),
    (120.0, 30.0),
    (120.0, -30.0),
)


def fetch_calibration_frame(url: str | None = None, timeout_s: float = 4.0) -> Image.Image:
    """Fetch one 640x480 RGB image from the live camera endpoint."""
    urls = (url,) if url else DEFAULT_FRAME_URLS
    last_err: Exception | None = None
    for candidate in urls:
        try:
            with urlopen(candidate, timeout=timeout_s) as response:
                img = Image.open(BytesIO(response.read())).convert("RGB")
            if img.size != (CANONICAL_WIDTH, CANONICAL_HEIGHT):
                raise ValueError(
                    f"Can anh camera goc {CANONICAL_WIDTH} x {CANONICAL_HEIGHT}, nhan {img.size}."
                )
            return img
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Khong doc duoc anh tu camera ({urls}): {last_err}")


def _atomic_write_json(target_path: Path, payload: dict) -> None:
    staged: str | None = None
    try:
        with NamedTemporaryFile("w", dir=target_path.parent, encoding="utf-8", delete=False) as f:
            staged = f.name
            json.dump(payload, f, indent=2)
            f.write("\n")
        os.replace(staged, target_path)
    finally:
        if staged:
            Path(staged).unlink(missing_ok=True)


def parse_xy_cm_list(raw_targets: Sequence[str]) -> list[tuple[float, float]]:
    """Parse 'x_cm,y_cm' strings (robot center frame, +x forward, +y left)."""
    targets: list[tuple[float, float]] = []
    for token in raw_targets:
        parts = token.split(",")
        if len(parts) != 2:
            raise ValueError(f"Dinh dang toa do moc phai la 'x_cm,y_cm', nhan: {token!r}")
        targets.append((float(parts[0]), float(parts[1])))
    if len(targets) < 4:
        raise ValueError("Can it nhat 4 diem moc tren san de tinh 2D Homography.")
    return targets


def parse_cli_homography_points(raw_points: Sequence[str]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Parse 'u,v,x_cm,y_cm' CLI entries into pixel_points and ground_points (meters)."""
    pixel_pts: list[tuple[float, float]] = []
    ground_pts: list[tuple[float, float]] = []
    for token in raw_points:
        parts = token.split(",")
        if len(parts) != 4:
            raise ValueError(f"Dinh dang --points phai la 'u,v,x_cm,y_cm', nhan: {token!r}")
        u, v, x_cm, y_cm = (float(p) for p in parts)
        pixel_pts.append((u, v))
        ground_pts.append((x_cm / 100.0, y_cm / 100.0))
    if len(pixel_pts) < 4:
        raise ValueError("Can it nhat 4 diem moc trong --points.")
    return pixel_pts, ground_pts


def click_homography_points(
    targets_cm: Sequence[tuple[float, float]],
    *,
    frame_url: str | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Open a 640x480 tkinter window to click >=4 floor reference points."""
    import tkinter as tk
    from PIL import ImageTk

    img = fetch_calibration_frame(frame_url)
    win = tk.Tk()
    win.title("LightNav - Hieu chuan 2D Homography mat san (640x480)")
    label = tk.Label(win)
    label.pack()
    canvas = tk.Canvas(win, width=CANONICAL_WIDTH, height=CANONICAL_HEIGHT, highlightthickness=0)
    canvas.pack()
    photo = ImageTk.PhotoImage(img)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    # Draw subtle center crosshair guide
    canvas.create_line(320, 0, 320, 480, fill="cyan", dash=(4, 8))

    pixel_pts: list[tuple[float, float]] = []
    ground_pts: list[tuple[float, float]] = [(x / 100.0, y / 100.0) for x, y in targets_cm]
    markers: list[int] = []

    def prompt() -> None:
        idx = len(pixel_pts)
        x_cm, y_cm = targets_cm[idx]
        side = "trai" if y_cm > 0 else ("phai" if y_cm < 0 else "tam")
        label.configure(
            text=(
                f"Diem {idx + 1}/{len(targets_cm)}: Bam moc x={x_cm:g} cm truoc tam xe, "
                f"y={y_cm:g} cm ({side}). [Chuot phai: Hoan tac]"
            )
        )

    def pick(event) -> None:
        u, v = float(event.x), float(event.y)
        pixel_pts.append((u, v))
        r = 5
        m1 = canvas.create_oval(u - r, v - r, u + r, v + r, outline="yellow", width=2)
        m2 = canvas.create_text(u + 10, v - 8, text=str(len(pixel_pts)), fill="yellow")
        markers.extend((m1, m2))
        if len(pixel_pts) == len(targets_cm):
            win.destroy()
        else:
            prompt()

    def undo(_event) -> None:
        if not pixel_pts:
            return
        pixel_pts.pop()
        for _ in range(2):
            if markers:
                canvas.delete(markers.pop())
        prompt()

    prompt()
    canvas.bind("<Button-1>", pick)
    canvas.bind("<Button-3>", undo)
    win.mainloop()

    if len(pixel_pts) != len(targets_cm):
        raise ValueError(f"Chua chon du {len(targets_cm)} diem moc.")
    return pixel_pts, ground_pts


def click_rows_3mark(distances_cm: Sequence[float], *, frame_url: str | None = None) -> list[float]:
    """Legacy 3-mark tkinter picker on 640x480 image."""
    import tkinter as tk
    from PIL import ImageTk

    img = fetch_calibration_frame(frame_url)
    win = tk.Tk()
    win.title("LightNav - Hieu chuan mat san (3-mark)")
    label = tk.Label(win)
    label.pack()
    canvas = tk.Canvas(win, width=CANONICAL_WIDTH, height=CANONICAL_HEIGHT, highlightthickness=0)
    canvas.pack()
    photo = ImageTk.PhotoImage(img)
    canvas.create_image(0, 0, image=photo, anchor="nw")
    rows: list[float] = []

    def prompt() -> None:
        label.configure(text=f"Bam giua vach {distances_cm[len(rows)]:g} cm, tren duong tam xe.")

    def pick(event) -> None:
        if abs(event.x - 320) > 60:
            label.configure(text="Chon phan vach trong hai duong giua anh.")
            return
        rows.append(float(event.y))
        if len(rows) == 3:
            win.destroy()
        else:
            canvas.create_line(260, event.y, 380, event.y, fill="yellow")
            prompt()

    for x in (260, 380):
        canvas.create_line(x, 0, x, 480, fill="cyan", dash=(4, 8))
    prompt()
    canvas.bind("<Button-1>", pick)
    win.mainloop()
    if len(rows) != 3:
        raise ValueError("Chua chon du ba vach.")
    return rows


def calibrate_homography(
    output_dir: Path,
    pixel_points: Sequence[tuple[float, float]],
    ground_points: Sequence[tuple[float, float]],
    *,
    max_reproj_err_mm: float = MAX_CALIBRATION_REPROJ_ERR_MM,
) -> tuple[Path, FloorProjection]:
    """Compute DLT homography, verify reprojection error, and write floor_homography.json."""
    H, rms_mm, max_mm = compute_homography_dlt(pixel_points, ground_points)
    proj = FloorProjection.from_homography_points(
        pixel_points,
        ground_points,
        max_reproj_err_mm=max_reproj_err_mm,
    )
    payload = {
        "mode": "homography",
        "image_size": [CANONICAL_WIDTH, CANONICAL_HEIGHT],
        "points": [
            {
                "u": round(float(u), 2),
                "v": round(float(v), 2),
                "x_m": round(float(x), 4),
                "y_m": round(float(y), 4),
            }
            for (u, v), (x, y) in zip(pixel_points, ground_points)
        ],
        "H_img_to_ground": [[float(c) for c in row] for row in H.tolist()],
        "reproj_err_mm": round(rms_mm, 3),
        "max_err_mm": round(max_mm, 3),
        "z_max_m": proj.z_max_m,
    }
    target = Path(output_dir) / HOMOGRAPHY_CONFIG
    _atomic_write_json(target, payload)
    return target, proj


def calibrate_three_mark(
    output_dir: Path,
    marks: Sequence[tuple[float, float]],
    half_length_m: float,
) -> Path:
    """Validate and save legacy 3-mark calibration to floor_camera_r21.json."""
    fit_three_mark_params(marks, half_length_m=half_length_m)
    target = Path(output_dir) / LEGACY_3MARK_CONFIG
    _atomic_write_json(
        target,
        {
            "marks": [[float(v), float(cm)] for v, cm in marks],
            "half_length_m": round(float(half_length_m), 4),
        },
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("homography", "3mark"),
        default="homography",
        help="Che do hieu chuan: 'homography' (mac dinh, >=4 diem) hoac '3mark' (R21 cu).",
    )
    parser.add_argument("--url", default=None, help="URL anh 640x480 (mac dinh thu 8785 roi 8080).")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Danh sach toa do moc 'x_cm,y_cm' cho che do homography (mac dinh 6 diem 40..120 cm).",
    )
    parser.add_argument(
        "--points",
        nargs="+",
        default=None,
        help="Truyen truc tiep >=4 diem 'u,v,x_cm,y_cm' khong can cua so bam chuot.",
    )
    parser.add_argument(
        "--max-err-mm",
        type=float,
        default=MAX_CALIBRATION_REPROJ_ERR_MM,
        help="Nguong sai so reprojection toi da (mm).",
    )
    # Legacy 3-mark options
    parser.add_argument("--cm", type=float, nargs=3, default=(15.0, 40.0, 80.0))
    parser.add_argument("--rows", type=float, nargs=3, help="Hang pixel cua 3 vach tren anh 640x480.")
    args = parser.parse_args()

    web_dir = Path(__file__).resolve().parents[1]

    if args.mode == "homography":
        if args.points:
            pixel_pts, ground_pts = parse_cli_homography_points(args.points)
        else:
            targets_cm = (
                parse_xy_cm_list(args.targets) if args.targets else list(DEFAULT_HOMOGRAPHY_TARGETS_CM)
            )
            pixel_pts, ground_pts = click_homography_points(targets_cm, frame_url=args.url)
        target, proj = calibrate_homography(
            web_dir,
            pixel_pts,
            ground_pts,
            max_reproj_err_mm=args.max_err_mm,
        )
        print(
            f"FLOOR_HOMOGRAPHY_CALIBRATED {target} "
            f"reproj_err_mm={proj.reproj_err_mm} max_err_mm={proj.max_err_mm}"
        )
        return

    geo = load_geometry(web_dir / "robot_geometry.json")
    half_length_m = geo.body_length_mm / 2000.0
    rows = list(args.rows) if args.rows else click_rows_3mark(args.cm, frame_url=args.url)
    marks = list(zip(rows, args.cm))
    target = calibrate_three_mark(web_dir, marks, half_length_m)
    print("FLOOR_CALIBRATED", target)


if __name__ == "__main__":
    main()
