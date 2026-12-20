#!/usr/bin/env python3
"""Interactive ROI polygon calibration tool for shoplifting detection.

Usage:
    python scripts/calibrate_zones.py --source 0 --config configs/config.yaml
    python scripts/calibrate_zones.py --source path/to/video.mp4 --config configs/config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import yaml

ROI_ORDER: tuple[str, ...] = (
    "RAF_ROI",
    "KASA_MUSTERI_ROI",
    "KASA_EKRAN_ROI",
    "CIKIS_ROI",
)

# Distinct BGR colors for each ROI
ROI_COLORS: dict[str, tuple[int, int, int]] = {
    "RAF_ROI": (255, 180, 0),          # Cyan-Blue
    "KASA_MUSTERI_ROI": (0, 215, 255), # Gold/Yellow
    "KASA_EKRAN_ROI": (0, 220, 80),    # Green
    "CIKIS_ROI": (60, 60, 255),        # Red
}

WINDOW_NAME = "ROI Zone Calibration"


class _FlowList(list):
    """List subclass serialized in YAML flow style (e.g. [100, 150])."""


class _ConfigDumper(yaml.SafeDumper):
    """YAML dumper that keeps coordinate pairs and HSV triplets compact."""


def _represent_flow_list(dumper: yaml.SafeDumper, data: _FlowList) -> yaml.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


_ConfigDumper.add_representer(_FlowList, _represent_flow_list)


def parse_source(source: str) -> int | str:
    """Parse CLI --source into a camera index (int) or video path (str)."""
    stripped = source.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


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


def save_rois_to_config(
    config_path: Path,
    updated_rois: dict[str, list[list[int]]],
) -> None:
    """Update only the `rois` section of the YAML config while preserving all other keys."""
    data = load_yaml_config(config_path)
    existing_rois = data.get("rois")
    merged_rois: dict[str, Any] = dict(existing_rois) if isinstance(existing_rois, dict) else {}
    for roi_name, pts in updated_rois.items():
        merged_rois[roi_name] = [[int(x), int(y)] for x, y in pts]
    data["rois"] = merged_rois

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


def extract_existing_rois(config_data: dict[str, Any]) -> dict[str, list[list[int]]]:
    """Extract existing ROI polygons as [[int, int], ...] from config data."""
    raw_rois = config_data.get("rois")
    result: dict[str, list[list[int]]] = {name: [] for name in ROI_ORDER}
    if not isinstance(raw_rois, dict):
        return result
    for name in ROI_ORDER:
        pts = raw_rois.get(name)
        if isinstance(pts, list):
            parsed: list[list[int]] = []
            for pt in pts:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    parsed.append([int(round(float(pt[0]))), int(round(float(pt[1])))])
            result[name] = parsed
    return result


class ZoneCalibrator:
    """Interactive OpenCV state machine for drawing and saving ROI polygons."""

    def __init__(
        self,
        frame: np.ndarray,
        config_path: Path,
        existing_rois: dict[str, list[list[int]]],
    ) -> None:
        self.base_frame = frame
        self.frame_h, self.frame_w = frame.shape[:2]
        self.config_path = config_path
        self.existing_rois = existing_rois
        self.drawn_rois: dict[str, list[list[int]]] = {name: [] for name in ROI_ORDER}
        self.active_idx: int = 0
        self.status_message: str = ""
        self.status_color: tuple[int, int, int] = (200, 255, 200)

    @property
    def active_roi(self) -> str:
        return ROI_ORDER[self.active_idx]

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            clamped_x = max(0, min(self.frame_w - 1, int(x)))
            clamped_y = max(0, min(self.frame_h - 1, int(y)))
            self.drawn_rois[self.active_roi].append([clamped_x, clamped_y])
            self.status_message = ""

    def next_roi(self) -> None:
        self.active_idx = (self.active_idx + 1) % len(ROI_ORDER)
        self.status_message = ""

    def reset_current(self) -> None:
        self.drawn_rois[self.active_roi] = []
        self.status_message = f"Reset {self.active_roi} (will keep existing if left empty)"
        self.status_color = (180, 220, 255)

    def resolve_and_validate_rois(self) -> tuple[dict[str, list[list[int]]] | None, str]:
        """Validate all ROIs have >= 3 vertices, falling back to existing if untouched."""
        resolved: dict[str, list[list[int]]] = {}
        invalid: list[str] = []

        for name in ROI_ORDER:
            drawn = self.drawn_rois[name]
            existing = self.existing_rois.get(name, [])
            if len(drawn) >= 3:
                resolved[name] = drawn
            elif len(drawn) == 0 and len(existing) >= 3:
                resolved[name] = existing
            else:
                invalid.append(f"{name} ({len(drawn)} pts)")

        if invalid:
            return None, f"Need >= 3 vertices for: {', '.join(invalid)}"
        return resolved, ""

    def save(self) -> bool:
        resolved, error = self.resolve_and_validate_rois()
        if resolved is None:
            self.status_message = f"Save failed: {error}"
            self.status_color = (80, 80, 255)
            print(f"[ERROR] {self.status_message}", file=sys.stderr)
            return False

        save_rois_to_config(self.config_path, resolved)
        # Update existing baseline to newly saved ROIs
        self.existing_rois = {k: [list(p) for p in v] for k, v in resolved.items()}
        self.status_message = f"Saved all 4 ROIs to {self.config_path}"
        self.status_color = (80, 255, 120)
        print(f"[OK] {self.status_message}")
        return True

    def render(self) -> np.ndarray:
        canvas = self.base_frame.copy()
        overlay = canvas.copy()

        for name in ROI_ORDER:
            color = ROI_COLORS[name]
            is_active = name == self.active_roi
            drawn = self.drawn_rois[name]
            existing = self.existing_rois.get(name, [])

            if drawn:
                pts_np = np.array(drawn, dtype=np.int32)
                if len(drawn) >= 3:
                    cv2.fillPoly(overlay, [pts_np], color)
                    cv2.polylines(canvas, [pts_np], isClosed=True, color=color, thickness=3 if is_active else 2)
                elif len(drawn) == 2:
                    cv2.polylines(canvas, [pts_np], isClosed=False, color=color, thickness=3 if is_active else 2)

                for idx, (px, py) in enumerate(drawn):
                    cv2.circle(canvas, (px, py), 5 if is_active else 4, color, -1)
                    cv2.circle(canvas, (px, py), 6 if is_active else 5, (255, 255, 255), 1)
                    cv2.putText(
                        canvas,
                        str(idx + 1),
                        (px + 6, py - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

                centroid = pts_np.mean(axis=0).astype(int)
                label = f"{name} ({len(drawn)})"
                self._draw_label(canvas, label, (int(centroid[0]), int(centroid[1])), color)

            elif len(existing) >= 3:
                # Show existing ROI dimly as a reference
                pts_np = np.array(existing, dtype=np.int32)
                dim_color = tuple(int(c * 0.55) for c in color)
                cv2.polylines(canvas, [pts_np], isClosed=True, color=dim_color, thickness=2 if is_active else 1)
                centroid = pts_np.mean(axis=0).astype(int)
                label = f"{name} (existing)"
                self._draw_label(canvas, label, (int(centroid[0]), int(centroid[1])), dim_color)

        # Blend filled polygons onto canvas
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

        # Draw HUD bar at top
        hud_height = 82 if self.status_message else 58
        hud_bg = canvas.copy()
        cv2.rectangle(hud_bg, (0, 0), (self.frame_w, hud_height), (20, 20, 20), -1)
        cv2.addWeighted(hud_bg, 0.78, canvas, 0.22, 0, canvas)

        active_color = ROI_COLORS[self.active_roi]
        active_pts = len(self.drawn_rois[self.active_roi])
        existing_pts = len(self.existing_rois.get(self.active_roi, []))
        header = (
            f"Active [{self.active_idx + 1}/{len(ROI_ORDER)}]: {self.active_roi}  |  "
            f"Drawn vertices: {active_pts} (existing: {existing_pts})"
        )
        controls = "L-Click: Add vertex  |  n: Next ROI  |  r: Reset current  |  s: Save  |  q/ESC: Quit"

        cv2.putText(
            canvas,
            header,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            active_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            controls,
            (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if self.status_message:
            cv2.putText(
                canvas,
                self.status_message,
                (12, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                self.status_color,
                1,
                cv2.LINE_AA,
            )

        return canvas

    @staticmethod
    def _draw_label(
        img: np.ndarray,
        text: str,
        org: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x = max(4, min(img.shape[1] - tw - 8, org[0] - tw // 2))
        y = max(th + 8, min(img.shape[0] - baseline - 4, org[1]))
        cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), (15, 15, 15), -1)
        cv2.putText(
            img,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive OpenCV tool to calibrate RAF_ROI, KASA_MUSTERI_ROI, "
            "KASA_EKRAN_ROI, and CIKIS_ROI polygons and save them to config.yaml."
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
    except Exception as exc:
        print(f"[ERROR] Failed to load config {config_path}: {exc}", file=sys.stderr)
        return 1

    existing_rois = extract_existing_rois(config_data)
    source = parse_source(args.source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {args.source!r}", file=sys.stderr)
        return 1

    ret, first_frame = cap.read()
    cap.release()
    if not ret or first_frame is None:
        print(f"[ERROR] Could not read first frame from source: {args.source!r}", file=sys.stderr)
        return 1

    calibrator = ZoneCalibrator(first_frame, config_path, existing_rois)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, calibrator.on_mouse)

    try:
        while True:
            display = calibrator.render()
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("n"):
                calibrator.next_roi()
            elif key == ord("r"):
                calibrator.reset_current()
            elif key == ord("s"):
                calibrator.save()
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
