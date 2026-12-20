"""End-to-end shoplifting detection pipeline with HUD rendering and alarm logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import DetectorProtocol, SceneDetector
from .fsm import ShopliftingFSM
from .payment_detector import PaymentDetector
from .schemas import (
    AlarmEvent,
    Detection,
    PersonState,
    SystemConfig,
    TrackedPerson,
)

# BGR color palette for ROI overlays
ROI_COLORS: dict[str, tuple[int, int, int]] = {
    "RAF_ROI": (255, 190, 0),          # Cyan-blue
    "KASA_MUSTERI_ROI": (255, 120, 180),  # Magenta-violet
    "KASA_EKRAN_ROI": (0, 220, 120),   # Green
    "CIKIS_ROI": (60, 60, 255),        # Red
}

# BGR color palette for person states
STATE_COLORS: dict[PersonState, tuple[int, int, int]] = {
    PersonState.IDLE: (190, 160, 130),     # Cool gray-blue
    PersonState.CARRYING: (0, 165, 255),   # Orange
    PersonState.PAID: (0, 200, 0),         # Green
    PersonState.ALARM: (0, 0, 255),        # Red
}

PRODUCT_COLOR: tuple[int, int, int] = (0, 255, 255)  # Yellow


@dataclass(frozen=True)
class FrameResult:
    """Outputs produced by ShopliftingPipeline for a single video frame."""

    frame_index: int
    timestamp_sec: float
    annotated_frame: np.ndarray
    persons: list[TrackedPerson]
    products: list[Detection]
    states: dict[int, PersonState]
    alarms: list[AlarmEvent]
    payment_confirmed: bool
    green_ratio: float
    payment_streak: int


class ShopliftingPipeline:
    """Orchestrates SceneDetector -> PaymentDetector -> ShopliftingFSM + HUD + alarm logging."""

    def __init__(
        self,
        config: SystemConfig,
        detector: DetectorProtocol | None = None,
        payment_detector: PaymentDetector | None = None,
        fsm: ShopliftingFSM | None = None,
        alarms_dir: str | Path = "outputs/alarms",
    ) -> None:
        self._config = config
        self._detector: DetectorProtocol = (
            detector if detector is not None else SceneDetector(config)
        )
        self._payment_detector = (
            payment_detector if payment_detector is not None else PaymentDetector(config)
        )
        self._fsm = fsm if fsm is not None else ShopliftingFSM(config)
        self._alarms_dir = Path(alarms_dir)
        self._events_log_path = self._alarms_dir / "events.jsonl"

    @property
    def alarms_dir(self) -> Path:
        return self._alarms_dir

    @property
    def events_log_path(self) -> Path:
        return self._events_log_path

    def _draw_rois(self, canvas: np.ndarray) -> None:
        overlay = canvas.copy()
        for roi_name, polygon in self._config.rois.items():
            pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
            color = ROI_COLORS.get(roi_name, (200, 200, 200))
            cv2.fillPoly(overlay, [pts], color)

        cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0.0, dst=canvas)

        for roi_name, polygon in self._config.rois.items():
            pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
            color = ROI_COLORS.get(roi_name, (200, 200, 200))
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
            label_x = int(pts[:, 0].min()) + 4
            label_y = max(18, int(pts[:, 1].min()) + 18)
            cv2.putText(
                canvas,
                roi_name,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_detections(
        self,
        canvas: np.ndarray,
        persons: list[TrackedPerson],
        products: list[Detection],
        states: dict[int, PersonState],
    ) -> None:
        # Draw product detections in yellow
        for product in products:
            x1, y1, x2, y2 = (
                int(round(product.bbox.x1)),
                int(round(product.bbox.y1)),
                int(round(product.bbox.x2)),
                int(round(product.bbox.y2)),
            )
            cv2.rectangle(canvas, (x1, y1), (x2, y2), PRODUCT_COLOR, 2)
            label = f"{product.class_name} {product.confidence:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                PRODUCT_COLOR,
                2,
                cv2.LINE_AA,
            )

        # Draw tracked persons colored by FSM state
        for person in persons:
            state = states.get(person.track_id, PersonState.IDLE)
            color = STATE_COLORS.get(state, (190, 160, 130))
            x1, y1, x2, y2 = (
                int(round(person.bbox.x1)),
                int(round(person.bbox.y1)),
                int(round(person.bbox.x2)),
                int(round(person.bbox.y2)),
            )
            thickness = 3 if state in (PersonState.CARRYING, PersonState.ALARM) else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            label = f"ID:{person.track_id} | {state.value}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            top = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, top - th - 8), (x1 + tw + 8, top), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, top - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Foot anchor indicator (used for KASA_MUSTERI_ROI and CIKIS_ROI checks)
            bx, by = person.bbox.bottom_center
            cv2.circle(canvas, (int(round(bx)), int(round(by))), 4, color, -1)

    def _draw_status_hud(
        self,
        canvas: np.ndarray,
        frame_index: int,
        payment_confirmed: bool,
        green_ratio: float,
        payment_streak: int,
        states: dict[int, PersonState],
    ) -> None:
        height, width = canvas.shape[:2]

        # Compact payment status panel in the top-right corner
        panel_w = 270
        panel_h = 68
        px1 = max(10, width - panel_w - 12)
        py1 = 12
        px2 = px1 + panel_w
        py2 = py1 + panel_h

        cv2.rectangle(canvas, (px1, py1), (px2, py2), (25, 25, 25), -1)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), (100, 100, 100), 1)

        req_frames = self._config.payment.consecutive_frames
        status_text = (
            f"POS GREEN: {green_ratio * 100.0:5.1f}%  [{payment_streak}/{req_frames}]"
        )
        text_color = (0, 230, 0) if payment_confirmed else (230, 230, 230)
        cv2.putText(
            canvas,
            status_text,
            (px1 + 10, py1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
            cv2.LINE_AA,
        )

        # Progress bar for green ratio
        bar_x1 = px1 + 10
        bar_y1 = py1 + 36
        bar_w = panel_w - 20
        bar_h = 12
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (60, 60, 60), -1)
        fill_w = int(round(bar_w * min(1.0, max(0.0, green_ratio))))
        bar_color = (0, 220, 0) if green_ratio >= self._config.payment.green_ratio_threshold else (0, 180, 220)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + bar_h), bar_color, -1)

        # Threshold marker tick
        thresh_x = bar_x1 + int(round(bar_w * self._config.payment.green_ratio_threshold))
        cv2.line(canvas, (thresh_x, bar_y1 - 2), (thresh_x, bar_y1 + bar_h + 2), (255, 255, 255), 1)

        mode_text = f"MODE: {self._config.model_mode} | F:{frame_index}"
        cv2.putText(
            canvas,
            mode_text,
            (px1 + 10, py1 + 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Prominent red alarm banner when any track is in ALARM state
        alarm_ids = sorted(tid for tid, st in states.items() if st == PersonState.ALARM)
        if alarm_ids:
            banner_h = 46
            by1 = max(0, height - banner_h)
            cv2.rectangle(canvas, (0, by1), (width, height), (0, 0, 210), -1)
            ids_str = ", ".join(str(tid) for tid in alarm_ids)
            banner_text = f"ALARM! UNPAID EXIT DETECTED (ID: {ids_str})"
            cv2.putText(
                canvas,
                banner_text,
                (18, height - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def _record_alarm(self, event: AlarmEvent, annotated_frame: np.ndarray) -> Path:
        self._alarms_dir.mkdir(parents=True, exist_ok=True)
        image_name = f"alarm_id{event.track_id}_f{event.frame_index:06d}.jpg"
        image_path = self._alarms_dir / image_name
        cv2.imwrite(str(image_path), annotated_frame)

        record = {
            "track_id": event.track_id,
            "frame_index": event.frame_index,
            "timestamp_sec": round(event.timestamp_sec, 4),
            "reason": event.reason,
            "person_bbox": [
                event.person_bbox.x1,
                event.person_bbox.y1,
                event.person_bbox.x2,
                event.person_bbox.y2,
            ],
            "evidence_image": str(image_path),
        }
        with self._events_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return image_path

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> FrameResult:
        """Process a single BGR frame through detection, payment check, FSM, HUD, and alarm logging."""
        persons, products = self._detector.detect_and_track(frame_bgr)
        payment_confirmed, green_ratio, streak = self._payment_detector.update(frame_bgr)
        states, new_alarms = self._fsm.update(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            persons=persons,
            products=products,
            payment_confirmed=payment_confirmed,
        )

        canvas = frame_bgr.copy()
        self._draw_rois(canvas)
        self._draw_detections(canvas, persons, products, states)
        self._draw_status_hud(
            canvas=canvas,
            frame_index=frame_index,
            payment_confirmed=payment_confirmed,
            green_ratio=green_ratio,
            payment_streak=streak,
            states=states,
        )

        for event in new_alarms:
            self._record_alarm(event, canvas)

        return FrameResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            annotated_frame=canvas,
            persons=persons,
            products=products,
            states=states,
            alarms=new_alarms,
            payment_confirmed=payment_confirmed,
            green_ratio=green_ratio,
            payment_streak=streak,
        )

    def run(
        self,
        source: str | int,
        save_video: str | Path | None = None,
        headless: bool = False,
    ) -> list[AlarmEvent]:
        """Run the pipeline on a video file path or camera index."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source!r}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or np.isnan(fps):
            fps = 30.0

        writer: cv2.VideoWriter | None = None
        all_alarms: list[AlarmEvent] = []
        frame_index = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if save_video is not None and writer is None:
                    out_path = Path(save_video)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

                timestamp_sec = frame_index / fps
                result = self.process_frame(frame, frame_index, timestamp_sec)
                all_alarms.extend(result.alarms)

                if writer is not None:
                    writer.write(result.annotated_frame)

                if not headless:
                    cv2.imshow("Shoplifting Detection", result.annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                frame_index += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if not headless:
                cv2.destroyAllWindows()

        return all_alarms
