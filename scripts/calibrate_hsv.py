#!/usr/bin/env python3
"""Interactive HSV threshold calibration tool for KASA_EKRAN_ROI payment verification.

Usage:
    python scripts/calibrate_hsv.py --source 0 --config configs/config.yaml
    python scripts/calibrate_hsv.py --source path/to/video.mp4 --config configs/config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import yaml

WINDOW_NAME = "HSV Payment Screen Calibration"
TARGET_ROI_NAME = "KASA_EKRAN_ROI"
MIN_DISPLAY_WIDTH = 360


class _FlowList(list):
    """List subclass serialized in YAML flow style (e.g. [35, 80, 80])."""


class _ConfigDumper(yaml.SafeDumper):
    """YAML dumper that keeps coordinate pairs and HSV triplets compact."""


def _represent_flow_list(dumper: yaml.SafeDumper, data: _FlowList) -> yaml.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


_ConfigDumper.add_representer(_FlowList, _represent_flow_list)


def parse_source(source: str) -> tuple[int | str, bool]:
    """Parse CLI --source into (value, is_camera)."""
    stripped = source.strip()
    if stripped.isdigit():
        return int(stripped), True
    return stripped, False


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration mapping from disk."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(data).__name__}")
    return data


def _format_for_dump(data: dict[str, Any]) -> dict[str, Any]:
    """Prepare config dict so ROI points and HSV lists serialize cleanly."""
    out = dict(data)
    if isinstance(out.get("rois"), dict):
        formatted_rois: dict[str, Any] = {}
        for name, pts in out["rois"].items():
            if isinstance(pts, list):
                formatted_rois[name] = [
                    _FlowList([int(round(p[0])), int(round(p[1]))])
                    if isinstance(p, (list, tuple)) and len(p) == 2
                    else p
                    for p in pts
                ]
            else:
                formatted_rois[name] = pts
        out["rois"] = formatted_rois

    if isinstance(out.get("payment"), dict):
        payment = dict(out["payment"])
        for key in ("hsv_lower", "hsv_upper"):
            if isinstance(payment.get(key), (list, tuple)):
                payment[key] = _FlowList([int(v) for v in payment[key]])
        out["payment"] = payment
    return out


def save_hsv_to_config(
    config_path: Path,
    hsv_lower: list[int],
    hsv_upper: list[int],
) -> None:
    """Update only payment.hsv_lower and payment.hsv_upper in the YAML config."""
    data = load_yaml_config(config_path)
    payment = dict(data["payment"]) if isinstance(data.get("payment"), dict) else {}
    payment["hsv_lower"] = [int(v) for v in hsv_lower]
    payment["hsv_upper"] = [int(v) for v in hsv_upper]
    data["payment"] = payment

    formatted = _format_for_dump(data)
    with config_path.open("w", encoding="utf-8") as f:
        yaml.dump(
            formatted,
            f,
            Dumper=_ConfigDumper,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def load_calibration_params(
    config_data: dict[str, Any],
) -> tuple[np.ndarray, list[int], list[int], float]:
    """Extract KASA_EKRAN_ROI polygon and payment HSV settings from config."""
    rois = config_data.get("rois")
    if not isinstance(rois, dict) or TARGET_ROI_NAME not in rois:
        raise ValueError(f"Missing {TARGET_ROI_NAME!r} in config['rois'].")

    raw_pts = rois[TARGET_ROI_NAME]
    if not isinstance(raw_pts, list) or len(raw_pts) < 3:
        raise ValueError(f"{TARGET_ROI_NAME} must have at least 3 vertices.")

    polygon = np.array(
        [[int(round(float(pt[0]))), int(round(float(pt[1])))] for pt in raw_pts],
        dtype=np.int32,
    )

    payment = config_data.get("payment")
    if not isinstance(payment, dict):
        raise ValueError("Missing 'payment' section in config.")

    raw_lower = payment.get("hsv_lower", [35, 80, 80])
    raw_upper = payment.get("hsv_upper", [85, 255, 255])
    if len(raw_lower) != 3 or len(raw_upper) != 3:
        raise ValueError("payment.hsv_lower and payment.hsv_upper must each contain 3 integers.")

    hsv_lower = [
        max(0, min(179, int(raw_lower[0]))),
        max(0, min(255, int(raw_lower[1]))),
        max(0, min(255, int(raw_lower[2]))),
    ]
    hsv_upper = [
        max(0, min(179, int(raw_upper[0]))),
        max(0, min(255, int(raw_upper[1]))),
        max(0, min(255, int(raw_upper[2]))),
    ]
    green_ratio_threshold = float(payment.get("green_ratio_threshold", 0.15))
    return polygon, hsv_lower, hsv_upper, green_ratio_threshold


def prepare_roi_geometry(
    polygon: np.ndarray,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int, np.ndarray, np.ndarray, int]:
    """Compute clamped bounding rect, shifted polygon, binary mask, and pixel area."""
    frame_h, frame_w = frame_shape[:2]
    x, y, w, h = cv2.boundingRect(polygon)

    x1 = max(0, min(frame_w - 1, x))
    y1 = max(0, min(frame_h - 1, y))
    x2 = max(x1 + 1, min(frame_w, x + w))
    y2 = max(y1 + 1, min(frame_h, y + h))

    crop_w = x2 - x1
    crop_h = y2 - y1

    shifted_poly = polygon.copy()
    shifted_poly[:, 0] = np.clip(shifted_poly[:, 0] - x1, 0, crop_w - 1)
    shifted_poly[:, 1] = np.clip(shifted_poly[:, 1] - y1, 0, crop_h - 1)

    poly_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [shifted_poly], 255)
    poly_area = int(cv2.countNonZero(poly_mask))

    return x1, y1, x2, y2, shifted_poly, poly_mask, poly_area


def _noop(_val: int) -> None:
    return None


def create_trackbars(window_name: str, hsv_lower: list[int], hsv_upper: list[int]) -> None:
    """Create the 6 OpenCV HSV trackbars initialized from config."""
    cv2.createTrackbar("H_min", window_name, hsv_lower[0], 179, _noop)
    cv2.createTrackbar("H_max", window_name, hsv_upper[0], 179, _noop)
    cv2.createTrackbar("S_min", window_name, hsv_lower[1], 255, _noop)
    cv2.createTrackbar("S_max", window_name, hsv_upper[1], 255, _noop)
    cv2.createTrackbar("V_min", window_name, hsv_lower[2], 255, _noop)
    cv2.createTrackbar("V_max", window_name, hsv_upper[2], 255, _noop)


def read_trackbars(window_name: str) -> tuple[list[int], list[int]]:
    """Read current [H_min, S_min, V_min] and [H_max, S_max, V_max] from trackbars."""
    h_min = cv2.getTrackbarPos("H_min", window_name)
    h_max = cv2.getTrackbarPos("H_max", window_name)
    s_min = cv2.getTrackbarPos("S_min", window_name)
    s_max = cv2.getTrackbarPos("S_max", window_name)
    v_min = cv2.getTrackbarPos("V_min", window_name)
    v_max = cv2.getTrackbarPos("V_max", window_name)
    return [h_min, s_min, v_min], [h_max, s_max, v_max]


def build_display_frame(
    crop_bgr: np.ndarray,
    shifted_poly: np.ndarray,
    poly_mask: np.ndarray,
    clean_mask: np.ndarray,
    green_ratio: float,
    green_ratio_threshold: float,
    hsv_lower: list[int],
    hsv_upper: list[int],
    status_message: str,
    status_color: tuple[int, int, int],
) -> np.ndarray:
    """Compose side-by-side ROI and binary mask preview with HUD overlay."""
    # Dim pixels outside the polygon on the ROI preview
    roi_vis = crop_bgr.copy()
    outside = poly_mask == 0
    roi_vis[outside] = (roi_vis[outside].astype(np.float32) * 0.25).astype(np.uint8)
    cv2.polylines(roi_vis, [shifted_poly], isClosed=True, color=(0, 220, 80), thickness=2)

    mask_vis = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)
    cv2.polylines(mask_vis, [shifted_poly], isClosed=True, color=(0, 220, 80), thickness=1)

    # Upscale small crops for comfortable viewing
    h, w = roi_vis.shape[:2]
    if w < MIN_DISPLAY_WIDTH:
        scale = MIN_DISPLAY_WIDTH / float(w)
        new_size = (int(round(w * scale)), max(1, int(round(h * scale))))
        roi_vis = cv2.resize(roi_vis, new_size, interpolation=cv2.INTER_NEAREST)
        mask_vis = cv2.resize(mask_vis, new_size, interpolation=cv2.INTER_NEAREST)

    # Add panel titles
    cv2.putText(roi_vis, "KASA_EKRAN_ROI", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(mask_vis, "Binary Mask (Morph Open)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2, cv2.LINE_AA)

    combined = np.hstack([roi_vis, mask_vis])
    total_w = combined.shape[1]

    # Top HUD banner
    hud_h = 84 if status_message else 60
    hud = np.full((hud_h, total_w, 3), 24, dtype=np.uint8)

    pct = green_ratio * 100.0
    thresh_pct = green_ratio_threshold * 100.0
    triggered = green_ratio >= green_ratio_threshold
    ratio_color = (80, 255, 120) if triggered else (200, 220, 255)
    status_tag = "PASS" if triggered else "BELOW"

    line1 = (
        f"green_ratio: {pct:5.2f}% (threshold: {thresh_pct:.1f}% [{status_tag}])  |  "
        f"Lower: {hsv_lower}  Upper: {hsv_upper}"
    )
    line2 = "Controls: Adjust trackbars  |  s: Save to config  |  q / ESC: Quit"

    cv2.putText(hud, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ratio_color, 1, cv2.LINE_AA)
    cv2.putText(hud, line2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    if status_message:
        cv2.putText(hud, status_message, (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_color, 1, cv2.LINE_AA)

    return np.vstack([hud, combined])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive OpenCV HSV trackbar tool to calibrate payment.hsv_lower "
            "and payment.hsv_upper on KASA_EKRAN_ROI."
        )
    )
    parser.add_argument(
        "--source",
        default="0",
        help='Video file path or camera index (default: "0").',
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help='Path to YAML config file (default: "configs/config.yaml").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    try:
        config_data = load_yaml_config(config_path)
        polygon, init_lower, init_upper, green_ratio_threshold = load_calibration_params(config_data)
    except Exception as exc:
        print(f"[ERROR] Failed to load config {config_path}: {exc}", file=sys.stderr)
        return 1

    source, is_camera = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source!r}", file=sys.stderr)
        return 1

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        print(f"[ERROR] Could not read initial frame from source: {args.source!r}", file=sys.stderr)
        return 1

    x1, y1, x2, y2, shifted_poly, poly_mask, poly_area = prepare_roi_geometry(
        polygon, first_frame.shape
    )
    if poly_area == 0:
        cap.release()
        print(f"[ERROR] {TARGET_ROI_NAME} has zero area inside frame bounds.", file=sys.stderr)
        return 1

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    create_trackbars(WINDOW_NAME, init_lower, init_upper)

    status_message = ""
    status_color: tuple[int, int, int] = (80, 255, 120)
    frame = first_frame

    try:
        while True:
            hsv_lower, hsv_upper = read_trackbars(WINDOW_NAME)
            crop = frame[y1:y2, x1:x2]
            hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            if any(lo > hi for lo, hi in zip(hsv_lower, hsv_upper)):
                clean_mask = np.zeros_like(poly_mask)
                green_ratio = 0.0
                warn_msg = "Invalid range: ensure H_min<=H_max, S_min<=S_max, V_min<=V_max"
                display_status = status_message or warn_msg
                display_color = status_color if status_message else (80, 140, 255)
            else:
                raw_mask = cv2.inRange(
                    hsv_crop,
                    np.array(hsv_lower, dtype=np.uint8),
                    np.array(hsv_upper, dtype=np.uint8),
                )
                masked = cv2.bitwise_and(raw_mask, poly_mask)
                clean_mask = cv2.morphologyEx(masked, cv2.MORPH_OPEN, morph_kernel)
                green_ratio = float(cv2.countNonZero(clean_mask)) / float(poly_area)
                display_status = status_message
                display_color = status_color

            preview = build_display_frame(
                crop_bgr=crop,
                shifted_poly=shifted_poly,
                poly_mask=poly_mask,
                clean_mask=clean_mask,
                green_ratio=green_ratio,
                green_ratio_threshold=green_ratio_threshold,
                hsv_lower=hsv_lower,
                hsv_upper=hsv_upper,
                status_message=display_status,
                status_color=display_color,
            )
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("s"):
                if any(lo > hi for lo, hi in zip(hsv_lower, hsv_upper)):
                    status_message = "Save failed: lower HSV bound cannot exceed upper bound."
                    status_color = (80, 80, 255)
                    print(f"[ERROR] {status_message}", file=sys.stderr)
                else:
                    save_hsv_to_config(config_path, hsv_lower, hsv_upper)
                    status_message = f"Saved HSV lower={hsv_lower}, upper={hsv_upper} to {config_path}"
                    status_color = (80, 255, 120)
                    print(f"[OK] {status_message}")

            ret, next_frame = cap.read()
            if not ret or next_frame is None:
                if not is_camera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, next_frame = cap.read()
                if ret and next_frame is not None:
                    frame = next_frame
            else:
                frame = next_frame
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
