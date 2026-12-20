"""Scenario-based batch evaluation script generating a Markdown evaluation report."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

# Ensure repository root is importable when invoked as `python scripts/evaluate_scenarios.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import ShopliftingPipeline
from src.schemas import SystemConfig


@dataclass(frozen=True)
class ScenarioSpec:
    """Single labeled evaluation scenario entry from manifest.json."""

    name: str
    video_path: Path
    expected_alarm: bool


@dataclass(frozen=True)
class ScenarioResult:
    """Measured outcome of running one scenario through ShopliftingPipeline."""

    name: str
    video_path: Path
    expected_alarm: bool
    predicted_alarm: bool
    outcome: str  # TP, FP, FN, TN
    alarm_count: int
    frame_count: int
    elapsed_sec: float
    fps: float
    decision_time_sec: float


PipelineFactory = Callable[[ScenarioSpec, SystemConfig, Path], ShopliftingPipeline]


def load_manifest(manifest_path: str | Path) -> list[ScenarioSpec]:
    """Load scenario specifications from a JSON manifest file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "scenarios" in raw:
        entries = raw["scenarios"]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(
            "manifest.json must be a JSON list or an object containing a 'scenarios' list."
        )

    scenarios: list[ScenarioSpec] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict) or "video" not in entry or "alarm" not in entry:
            raise ValueError(
                f"Invalid manifest entry at index {idx}: expected keys 'video' and 'alarm'."
            )
        raw_video = Path(str(entry["video"]))
        video_path = raw_video if raw_video.is_file() else (path.parent / raw_video)
        name = str(entry.get("name") or raw_video.stem or f"scenario_{idx + 1}")
        scenarios.append(
            ScenarioSpec(
                name=name,
                video_path=video_path,
                expected_alarm=bool(entry["alarm"]),
            )
        )
    return scenarios


def _count_video_frames(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0:
            return count
        total = 0
        while cap.read()[0]:
            total += 1
        return total
    finally:
        cap.release()


def _classify_outcome(expected: bool, predicted: bool) -> str:
    if expected and predicted:
        return "TP"
    if not expected and predicted:
        return "FP"
    if expected and not predicted:
        return "FN"
    return "TN"


def _default_pipeline_factory(
    scenario: ScenarioSpec,
    config: SystemConfig,
    alarms_dir: Path,
) -> ShopliftingPipeline:
    return ShopliftingPipeline(
        config=config,
        alarms_dir=alarms_dir / scenario.name,
    )


def _render_markdown_report(
    results: list[ScenarioResult],
    summary: dict[str, Any],
    manifest_path: Path,
    config: SystemConfig,
) -> str:
    lines: list[str] = [
        "# Senaryo Bazlı Değerlendirme Raporu",
        "",
        f"- **Manifest:** `{manifest_path}`",
        f"- **Model Modu:** `{config.model_mode}`",
        f"- **Toplam Senaryo:** {summary['total_scenarios']}",
        "",
        "## Özet Metrikler",
        "",
        "| Metrik | Değer |",
        "| --- | ---: |",
        f"| Doğru Alarm (TP) | {summary['tp']} |",
        f"| Yanlış Alarm (FP) | {summary['fp']} |",
        f"| Kaçırılan Hırsızlık (FN) | {summary['fn']} |",
        f"| Doğru Normal (TN) | {summary['tn']} |",
        f"| Yanlış Pozitif Oranı (FPR) | {summary['fpr']:.2%} |",
        f"| Kesinlik (Precision) | {summary['precision']:.2%} |",
        f"| Duyarlılık (Recall) | {summary['recall']:.2%} |",
        f"| Ortalama FPS | {summary['avg_fps']:.2f} |",
        f"| Ortalama Karar Süresi (sn) | {summary['avg_decision_time_sec']:.3f} |",
        "",
        "## Senaryo Detayları",
        "",
        "| Senaryo | Video | Beklenen | Tahmin | Sonuç | Kare | FPS | Karar Süresi (sn) | Alarm Sayısı |",
        "| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        exp_str = "ALARM" if r.expected_alarm else "NORMAL"
        pred_str = "ALARM" if r.predicted_alarm else "NORMAL"
        lines.append(
            f"| {r.name} | `{r.video_path.name}` | {exp_str} | {pred_str} | **{r.outcome}** "
            f"| {r.frame_count} | {r.fps:.2f} | {r.decision_time_sec:.3f} | {r.alarm_count} |"
        )

    lines.append("")
    return "\n".join(lines)


def evaluate_manifest(
    manifest_path: str | Path,
    config: SystemConfig,
    report_path: str | Path = "outputs/evaluation_report.md",
    alarms_dir: str | Path = "outputs/alarms/eval",
    pipeline_factory: PipelineFactory | None = None,
) -> dict[str, Any]:
    """Run all scenarios in manifest_path headless and write a Markdown report."""
    manifest = Path(manifest_path)
    scenarios = load_manifest(manifest)
    factory = pipeline_factory or _default_pipeline_factory
    alarms_root = Path(alarms_dir)

    results: list[ScenarioResult] = []
    for scenario in scenarios:
        if not scenario.video_path.is_file():
            raise FileNotFoundError(
                f"Video not found for scenario {scenario.name!r}: {scenario.video_path}"
            )

        frame_count = _count_video_frames(scenario.video_path)
        pipeline = factory(scenario, config, alarms_root)

        t0 = time.perf_counter()
        alarms = pipeline.run(source=str(scenario.video_path), headless=True)
        elapsed = max(time.perf_counter() - t0, 1e-9)

        predicted = len(alarms) > 0
        outcome = _classify_outcome(scenario.expected_alarm, predicted)
        fps = frame_count / elapsed if frame_count > 0 else 0.0
        decision_time = alarms[0].timestamp_sec if alarms else elapsed

        results.append(
            ScenarioResult(
                name=scenario.name,
                video_path=scenario.video_path,
                expected_alarm=scenario.expected_alarm,
                predicted_alarm=predicted,
                outcome=outcome,
                alarm_count=len(alarms),
                frame_count=frame_count,
                elapsed_sec=elapsed,
                fps=fps,
                decision_time_sec=decision_time,
            )
        )

    tp = sum(1 for r in results if r.outcome == "TP")
    fp = sum(1 for r in results if r.outcome == "FP")
    fn = sum(1 for r in results if r.outcome == "FN")
    tn = sum(1 for r in results if r.outcome == "TN")

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    total_frames = sum(r.frame_count for r in results)
    total_elapsed = sum(r.elapsed_sec for r in results)
    avg_fps = total_frames / total_elapsed if total_elapsed > 0 else 0.0
    avg_decision_time = (
        sum(r.decision_time_sec for r in results) / len(results) if results else 0.0
    )

    summary: dict[str, Any] = {
        "total_scenarios": len(results),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "avg_fps": avg_fps,
        "avg_decision_time_sec": avg_decision_time,
        "report_path": str(report_path),
    }

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_md = _render_markdown_report(results, summary, manifest, config)
    report_file.write_text(report_md, encoding="utf-8")

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate labeled shoplifting/normal test videos from a manifest.json "
            "using ShopliftingPipeline in headless mode and generate a Markdown report."
        )
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help='Path to evaluation manifest JSON (e.g., "data/eval/manifest.json").',
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help='Path to system config YAML (default: "configs/config.yaml").',
    )
    parser.add_argument(
        "--report",
        type=str,
        default="outputs/evaluation_report.md",
        help='Output Markdown report path (default: "outputs/evaluation_report.md").',
    )
    parser.add_argument(
        "--alarms-dir",
        type=str,
        default="outputs/alarms/eval",
        help='Directory for alarm artifacts during evaluation (default: "outputs/alarms/eval").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = SystemConfig.from_yaml(args.config)
    summary = evaluate_manifest(
        manifest_path=args.manifest,
        config=config,
        report_path=args.report,
        alarms_dir=args.alarms_dir,
    )
    print(
        f"Evaluation complete ({summary['total_scenarios']} scenarios): "
        f"TP={summary['tp']}, FP={summary['fp']}, FN={summary['fn']}, TN={summary['tn']}, "
        f"FPR={summary['fpr']:.2%}, Avg FPS={summary['avg_fps']:.2f}\n"
        f"Report saved -> {summary['report_path']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
