"""Unit test for scripts/evaluate_scenarios.py using a synthetic manifest and mock pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.evaluate_scenarios import ScenarioSpec, evaluate_manifest
from src.pipeline import ShopliftingPipeline
from src.schemas import BBox, Detection, SystemConfig, TrackedPerson


class _MockScenarioDetector:
    """Mock detector that simulates either a normal checkout or an unpaid exit."""

    def __init__(self, should_steal: bool) -> None:
        self._should_steal = should_steal
        self._idx = 0

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[TrackedPerson], list[Detection]]:
        idx = self._idx
        self._idx += 1

        if not self._should_steal:
            # Normal shopper walks through aisle and exits without picking up any product
            if idx < 4:
                return [TrackedPerson(1, BBox(460.0, 200.0, 540.0, 520.0), 0.9)], []
            return [TrackedPerson(1, BBox(1130.0, 300.0, 1250.0, 650.0), 0.9)], []

        # Shoplifter picks up product at shelf, conceals it, and exits without paying
        if idx < 2:
            return (
                [TrackedPerson(1, BBox(200.0, 200.0, 320.0, 520.0), 0.92)],
                [Detection(BBox(250.0, 300.0, 290.0, 380.0), 0.88, "bottle")],
            )
        if idx < 4:
            return [TrackedPerson(1, BBox(480.0, 220.0, 560.0, 540.0), 0.91)], []
        return [TrackedPerson(1, BBox(1130.0, 300.0, 1250.0, 650.0), 0.93)], []


def _write_dummy_video(path: Path, num_frames: int = 6) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (1280, 720))
    assert writer.isOpened()
    try:
        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        for _ in range(num_frames):
            writer.write(frame)
    finally:
        writer.release()


def test_evaluate_scenarios_generates_markdown_report(tmp_path: Path) -> None:
    """Verify evaluate_manifest computes TP/TN/FPR/FPS and writes evaluation_report.md."""
    normal_video = tmp_path / "normal_case.mp4"
    theft_video = tmp_path / "theft_case.mp4"
    _write_dummy_video(normal_video, num_frames=6)
    _write_dummy_video(theft_video, num_frames=6)

    manifest_path = tmp_path / "manifest.json"
    manifest_data = [
        {"name": "normal_1", "video": "normal_case.mp4", "alarm": False},
        {"name": "theft_1", "video": "theft_case.mp4", "alarm": True},
    ]
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    config = SystemConfig.from_yaml("configs/config.yaml")
    report_path = tmp_path / "evaluation_report.md"
    alarms_dir = tmp_path / "eval_alarms"

    def _mock_factory(
        scenario: ScenarioSpec,
        cfg: SystemConfig,
        out_dir: Path,
    ) -> ShopliftingPipeline:
        return ShopliftingPipeline(
            config=cfg,
            detector=_MockScenarioDetector(should_steal=scenario.expected_alarm),
            alarms_dir=out_dir / scenario.name,
        )

    summary = evaluate_manifest(
        manifest_path=manifest_path,
        config=config,
        report_path=report_path,
        alarms_dir=alarms_dir,
        pipeline_factory=_mock_factory,
    )

    assert summary["total_scenarios"] == 2
    assert summary["tp"] == 1
    assert summary["tn"] == 1
    assert summary["fp"] == 0
    assert summary["fn"] == 0
    assert summary["fpr"] == 0.0
    assert summary["avg_fps"] > 0.0
    assert summary["avg_decision_time_sec"] > 0.0

    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Doğru Alarm (TP)" in report_text
    assert "Yanlış Alarm (FP)" in report_text
    assert "Kaçırılan Hırsızlık (FN)" in report_text
    assert "Doğru Normal (TN)" in report_text
    assert "Yanlış Pozitif Oranı (FPR)" in report_text
    assert "Ortalama FPS" in report_text
    assert "Ortalama Karar Süresi" in report_text
    assert "normal_1" in report_text
    assert "theft_1" in report_text
