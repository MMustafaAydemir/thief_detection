"""End-to-end smoke test for ShopliftingPipeline using a synthetic 10-frame video."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.pipeline import ShopliftingPipeline
from src.schemas import BBox, Detection, SystemConfig, TrackedPerson


class _MockShopliftingDetector:
    """Deterministic mock detector simulating a shelf pickup, concealment, and unpaid exit."""

    def __init__(self) -> None:
        self._frame_idx = 0

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[TrackedPerson], list[Detection]]:
        idx = self._frame_idx
        self._frame_idx += 1

        # Frames 0-2: Person #1 at RAF_ROI picking up the product
        if idx < 3:
            person = TrackedPerson(
                track_id=1,
                bbox=BBox(200.0, 200.0, 320.0, 520.0),
                confidence=0.92,
            )
            product = Detection(
                bbox=BBox(250.0, 300.0, 290.0, 380.0),
                confidence=0.88,
                class_name="bottle",
            )
            return [person], [product]

        # Frames 3-6: Person #1 walks through aisle with product concealed (not detected)
        if idx < 7:
            person = TrackedPerson(
                track_id=1,
                bbox=BBox(460.0 + (idx - 3) * 10.0, 220.0, 540.0 + (idx - 3) * 10.0, 540.0),
                confidence=0.91,
            )
            return [person], []

        # Frames 7-9: Person #1 enters CIKIS_ROI without paying -> ALARM on frame 7 only
        person = TrackedPerson(
            track_id=1,
            bbox=BBox(1130.0, 300.0, 1250.0, 650.0),
            confidence=0.93,
        )
        return [person], []


def _create_synthetic_video(path: Path, num_frames: int = 10) -> None:
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test video"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            cv2.putText(
                frame,
                f"Synthetic Frame {i}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()


def test_pipeline_end_to_end_smoke_alarm_evidence(tmp_path: Path) -> None:
    """Run ShopliftingPipeline on a 10-frame synthetic video and verify alarm evidence + JSONL."""
    config = SystemConfig.from_yaml("configs/config.yaml")

    video_path = tmp_path / "synthetic_input.mp4"
    output_video_path = tmp_path / "annotated_output.mp4"
    alarms_dir = tmp_path / "alarms"
    _create_synthetic_video(video_path, num_frames=10)

    pipeline = ShopliftingPipeline(
        config=config,
        detector=_MockShopliftingDetector(),
        alarms_dir=alarms_dir,
    )
    alarms = pipeline.run(
        source=str(video_path),
        save_video=output_video_path,
        headless=True,
    )

    # Exactly 1 alarm should be triggered on frame 7 (no duplicates on frames 8-9)
    assert len(alarms) == 1
    assert alarms[0].track_id == 1
    assert alarms[0].frame_index == 7

    # Evidence JPEG image must exist and be readable
    evidence_jpgs = list(alarms_dir.glob("*.jpg"))
    assert len(evidence_jpgs) == 1
    evidence_img = cv2.imread(str(evidence_jpgs[0]))
    assert evidence_img is not None
    assert evidence_img.shape == (720, 1280, 3)

    # events.jsonl must contain 1 valid JSON line matching the alarm
    events_file = alarms_dir / "events.jsonl"
    assert events_file.is_file()
    lines = [line for line in events_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1

    record = json.loads(lines[0])
    assert record["track_id"] == 1
    assert record["frame_index"] == 7
    assert record["person_bbox"] == [1130.0, 300.0, 1250.0, 650.0]
    assert Path(record["evidence_image"]).is_file()

    # Annotated demo video must also have been written
    assert output_video_path.is_file()
    assert output_video_path.stat().st_size > 0
