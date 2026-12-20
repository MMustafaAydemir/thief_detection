#!/usr/bin/env python3
"""Extract sharp, labeling-ready frames from a product video."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class ExtractionStats:
    """Summary counters for a frame extraction run."""

    total_frames: int
    sampled_frames: int
    filtered_blurry: int
    saved_frames: int
    output_dir: Path


def compute_sharpness(frame: cv2.typing.MatLike) -> float:
    """Compute Laplacian variance sharpness score for a BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(
    video_path: Path,
    output_dir: Path,
    every_n: int = 5,
    min_sharpness: float = 100.0,
    prefix: str | None = None,
    jpg_quality: int = 95,
) -> ExtractionStats:
    """Extract sharp frames sampled every N frames from a video file."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not video_path.is_file():
        raise ValueError(f"Video path is not a file: {video_path}")
    if every_n < 1:
        raise ValueError(f"--every-n must be >= 1, got {every_n}")
    if min_sharpness < 0.0:
        raise ValueError(f"--min-sharpness must be >= 0.0, got {min_sharpness}")
    if not 1 <= jpg_quality <= 100:
        raise ValueError(f"--jpg-quality must be between 1 and 100, got {jpg_quality}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video file: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = prefix if prefix else video_path.stem

    total_frames = 0
    sampled_frames = 0
    filtered_blurry = 0
    saved_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if total_frames % every_n == 0:
                sampled_frames += 1
                sharpness = compute_sharpness(frame)
                if sharpness >= min_sharpness:
                    saved_frames += 1
                    out_path = output_dir / f"{file_prefix}_{saved_frames:06d}.jpg"
                    written = cv2.imwrite(
                        str(out_path),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, jpg_quality],
                    )
                    if not written:
                        raise RuntimeError(f"Failed to write frame to: {out_path}")
                else:
                    filtered_blurry += 1

            total_frames += 1
    finally:
        cap.release()

    return ExtractionStats(
        total_frames=total_frames,
        sampled_frames=sampled_frames,
        filtered_blurry=filtered_blurry,
        saved_frames=saved_frames,
        output_dir=output_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract sharp, labeling-ready JPEG frames from a video by sampling "
            "every N-th frame and filtering blurry frames using Laplacian variance."
        )
    )
    parser.add_argument(
        "--video",
        required=True,
        type=Path,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output",
        default=Path("data/raw_frames"),
        type=Path,
        help='Output directory for saved .jpg frames (default: "data/raw_frames").',
    )
    parser.add_argument(
        "--every-n",
        default=5,
        type=int,
        help="Sample every N-th frame, must be >= 1 (default: 5).",
    )
    parser.add_argument(
        "--min-sharpness",
        default=100.0,
        type=float,
        help="Minimum Laplacian variance sharpness threshold (default: 100.0).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        type=str,
        help="Filename prefix for saved frames (default: input video filename stem).",
    )
    parser.add_argument(
        "--jpg-quality",
        default=95,
        type=int,
        help="JPEG encoding quality from 1 to 100 (default: 95).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.every_n < 1:
        parser.error("--every-n must be >= 1")
    if args.min_sharpness < 0.0:
        parser.error("--min-sharpness must be >= 0.0")
    if not 1 <= args.jpg_quality <= 100:
        parser.error("--jpg-quality must be between 1 and 100")

    try:
        stats = extract_frames(
            video_path=args.video,
            output_dir=args.output,
            every_n=args.every_n,
            min_sharpness=args.min_sharpness,
            prefix=args.prefix,
            jpg_quality=args.jpg_quality,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Frame extraction complete:")
    print(f"  Total frames read:        {stats.total_frames}")
    print(f"  Sampled frames:           {stats.sampled_frames}")
    print(f"  Filtered (blurry) frames: {stats.filtered_blurry}")
    print(f"  Saved frames:             {stats.saved_frames}")
    print(f"  Output directory:         {stats.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
