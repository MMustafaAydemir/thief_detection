"""CLI entry point for the retail shoplifting detection pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pipeline import ShopliftingPipeline
from src.schemas import SystemConfig


def _parse_source(raw_source: str) -> int | str:
    """Convert numeric camera indices (e.g. '0') to int; keep paths/URLs as str."""
    stripped = raw_source.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run end-to-end retail shoplifting detection "
            "(SceneDetector -> PaymentDetector -> ShopliftingFSM)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help='Path to YAML configuration file (default: "configs/config.yaml").',
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help='Video file path or camera index (default: "0").',
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help='Optional output path to save annotated video (e.g., "outputs/demo.mp4").',
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening an OpenCV GUI window.",
    )
    parser.add_argument(
        "--alarms-dir",
        type=str,
        default="outputs/alarms",
        help='Directory to store alarm evidence images and events.jsonl (default: "outputs/alarms").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = SystemConfig.from_yaml(config_path)
    source = _parse_source(args.source)

    pipeline = ShopliftingPipeline(
        config=config,
        alarms_dir=args.alarms_dir,
    )
    alarms = pipeline.run(
        source=source,
        save_video=args.save_video,
        headless=args.headless,
    )

    print(
        f"Pipeline finished. Mode={config.model_mode}, "
        f"Alarms triggered={len(alarms)}, Alarms dir={args.alarms_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
