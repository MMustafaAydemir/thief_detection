"""Acquire, normalize, validate, and hash real internet test videos for E2E evaluation.

Downloads open-access real-world clips via `/usr/bin/yt-dlp` (with Wikimedia
Commons / Internet Archive / direct HTTP fallbacks), normalizes them via
`/usr/bin/ffmpeg` to H.264 `.mp4` (`<= 1280x720`, even dimensions, 5-30s),
enforces an Admission Gate (`cv2.VideoCapture`, `frame_count >= 60`, `fps > 0`,
`min(width, height) >= 360`), writes per-video calibrated ROIs & payment
settings to `data/test_videos/manifest.json`, and builds the 100%-frame
anti-leakage index `data/test_videos/leakage_hashes.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


@dataclass(frozen=True)
class VideoSpec:
    """Specification for a real internet test video clip and its calibrated scene ROIs."""

    name: str
    scenario_type: str
    source_type: str  # "ytdlp" | "wikimedia" | "http"
    source_url: str
    source_id: str
    title: str
    start_sec: float
    duration_sec: float
    expected_alarm: bool
    rois: dict[str, list[list[int]]]
    payment: dict[str, Any] | None = None
    fsm: dict[str, Any] | None = None


DEFAULT_VIDEO_SPECS: list[VideoSpec] = [
    VideoSpec(
        name="cola_shelf_pickup",
        scenario_type="shelf_pickup",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=34L4r7zxiw8",
        source_id="yt:34L4r7zxiw8",
        title="Rotoshelf 90 demo Coke (retail beverage cooler Coca-Cola can pickup)",
        start_sec=0.0,
        duration_sec=16.0,
        expected_alarm=False,
        rois={
            "RAF_ROI": [[85, 30], [320, 30], [320, 560], [85, 560]],
            "KASA_MUSTERI_ROI": [[250, 420], [355, 420], [355, 620], [250, 620]],
            "KASA_EKRAN_ROI": [[320, 200], [358, 200], [358, 300], [320, 300]],
            "CIKIS_ROI": [[310, 450], [358, 450], [358, 624], [310, 624]],
        },
    ),
    VideoSpec(
        name="cola_in_hand",
        scenario_type="in_hand",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=kB_scbUE0h4",
        source_id="yt:kB_scbUE0h4",
        title="Coca-Cola Can Held in Hand (occlusion & in-hand carry)",
        start_sec=3.0,
        duration_sec=9.0,
        expected_alarm=False,
        rois={
            "RAF_ROI": [[280, 150], [580, 150], [580, 560], [280, 560]],
            "KASA_MUSTERI_ROI": [[620, 400], [820, 400], [820, 710], [620, 710]],
            "KASA_EKRAN_ROI": [[820, 250], [940, 250], [940, 400], [820, 400]],
            "CIKIS_ROI": [[840, 580], [958, 580], [958, 718], [840, 718]],
        },
    ),
    VideoSpec(
        name="checkout_paid",
        scenario_type="checkout_paid",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=xHd8r8l74nU",
        source_id="yt:xHd8r8l74nU",
        title="Supermarket Cashier Checkout Counter (POS green indicator confirmation)",
        start_sec=0.0,
        duration_sec=18.0,
        expected_alarm=False,
        rois={
            "RAF_ROI": [[20, 150], [360, 150], [360, 680], [20, 680]],
            "KASA_MUSTERI_ROI": [[120, 320], [820, 320], [820, 718], [120, 718]],
            "KASA_EKRAN_ROI": [[835, 545], [1075, 545], [1075, 635], [835, 635]],
            "CIKIS_ROI": [[1120, 200], [1278, 200], [1278, 718], [1120, 718]],
        },
        payment={
            "hsv_lower": [35, 40, 80],
            "hsv_upper": [85, 255, 255],
            "green_ratio_threshold": 0.025,
            "consecutive_frames": 10,
        },
    ),
    VideoSpec(
        name="unpaid_exit_cctv",
        scenario_type="hard_negative",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=HuZf0ppXQDg",
        source_id="yt:HuZf0ppXQDg",
        title="Convenience Store CCTV Shopper Carrying Non-Cola White Bottle Past Cooler (hard negative)",
        start_sec=0.0,
        duration_sec=22.0,
        expected_alarm=False,
        rois={
            "RAF_ROI": [[0, 20], [250, 20], [250, 470], [0, 470]],
            "KASA_MUSTERI_ROI": [[550, 180], [720, 180], [720, 380], [550, 380]],
            "KASA_EKRAN_ROI": [[725, 180], [830, 180], [830, 280], [725, 280]],
            "CIKIS_ROI": [[180, 330], [480, 330], [480, 478], [180, 478]],
        },
    ),
    VideoSpec(
        name="cola_unpaid_exit",
        scenario_type="unpaid_exit",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=A45sjUX7mp0",
        source_id="yt:A45sjUX7mp0",
        title="Person Carrying Red Coca-Cola Can From Vending Machine Past Unpaid Exit",
        start_sec=37.0,
        duration_sec=5.2,
        expected_alarm=True,
        rois={
            "RAF_ROI": [[75, 320], [500, 320], [500, 620], [75, 620]],
            "KASA_MUSTERI_ROI": [[780, 420], [1020, 420], [1020, 710], [780, 710]],
            "KASA_EKRAN_ROI": [[1040, 260], [1240, 260], [1240, 420], [1040, 420]],
            "CIKIS_ROI": [[0, 625], [80, 625], [80, 720], [0, 720]],
        },
    ),
    VideoSpec(
        name="hard_neg_juice_cans",
        scenario_type="hard_negative",
        source_type="ytdlp",
        source_url="https://www.youtube.com/watch?v=E6-4s06t3wE",
        source_id="yt:E6-4s06t3wE",
        title="Multi-Product Retail Beverage Cans (non-cola sparkling juice cans)",
        start_sec=5.0,
        duration_sec=16.0,
        expected_alarm=False,
        rois={
            "RAF_ROI": [[600, 100], [1260, 100], [1260, 710], [600, 710]],
            "KASA_MUSTERI_ROI": [[200, 300], [580, 300], [580, 700], [200, 700]],
            "KASA_EKRAN_ROI": [[100, 50], [260, 50], [260, 180], [100, 180]],
            "CIKIS_ROI": [[1120, 560], [1278, 560], [1278, 718], [1120, 718]],
        },
    ),
]


def _compute_dhash64(gray_img: np.ndarray) -> int:
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def _resolve_ytdlp_stream(url: str) -> str:
    res = subprocess.run(
        [
            "/usr/bin/yt-dlp",
            "-4",
            "-g",
            "-f",
            "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b",
            "--no-playlist",
            "--no-warnings",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"yt-dlp failed to resolve stream for {url}: {res.stderr.strip()}")
    return res.stdout.strip().splitlines()[0]


def _resolve_wikimedia_url(file_title: str) -> str:
    r = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "titles": file_title,
            "prop": "imageinfo",
            "iiprop": "url",
            "format": "json",
        },
        headers={"User-Agent": "ThiefDetectionTestSuite/1.0"},
        timeout=20,
    )
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for page in pages.values():
        ii = page.get("imageinfo") or []
        if ii and ii[0].get("url"):
            return str(ii[0]["url"])
    raise RuntimeError(f"Wikimedia file URL not found for {file_title}")


def _download_and_normalize(spec: VideoSpec, out_mp4: Path) -> None:
    if spec.source_type == "ytdlp":
        stream_url = _resolve_ytdlp_stream(spec.source_url)
    elif spec.source_type == "wikimedia":
        stream_url = _resolve_wikimedia_url(spec.source_url)
    else:
        stream_url = spec.source_url

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_mp4 = Path(tmpdir) / f"{spec.name}.mp4"
        cmd = [
            "/usr/bin/ffmpeg",
            "-y",
            "-ss",
            str(spec.start_sec),
            "-t",
            str(spec.duration_sec),
            "-i",
            stream_url,
            "-an",
            "-vf",
            "scale=w=min(1280\\,iw):h=min(720\\,ih):force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            str(tmp_mp4),
        ]
        ff = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if ff.returncode != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg normalization failed for {spec.name}: {ff.stderr[-300:]}")
        shutil.move(str(tmp_mp4), str(out_mp4))


def _admission_gate_and_hash(
    video_path: Path,
    spec: VideoSpec,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify video readability/dimensions/length and decode 100% of frames for anti-leakage hashes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Admission gate failed (cannot open): {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_records: list[dict[str, Any]] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ok_enc, buf = cv2.imencode(".png", frame)
            if not ok_enc:
                raise RuntimeError(f"Failed to encode frame {frame_idx} of {video_path}")
            raw_bytes = buf.tobytes()
            md5_hex = hashlib.md5(raw_bytes).hexdigest()
            sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dh = _compute_dhash64(gray)
            dh_flip = _compute_dhash64(cv2.flip(gray, 1))
            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "md5": md5_hex,
                    "sha256": sha256_hex,
                    "dhash64": dh,
                    "dhash64_hflip": dh_flip,
                }
            )
            frame_idx += 1
    finally:
        cap.release()

    if frame_idx < 60:
        raise RuntimeError(f"Admission gate failed (frame_count={frame_idx} < 60): {video_path}")
    if fps <= 0.0:
        raise RuntimeError(f"Admission gate failed (fps={fps} <= 0): {video_path}")
    if min(width, height) < 360:
        raise RuntimeError(
            f"Admission gate failed (min(w,h)={min(width, height)} < 360): {video_path}"
        )
    if width > 1280 or height > 720 or width % 2 != 0 or height % 2 != 0:
        raise RuntimeError(
            f"Admission gate failed (invalid normalized dimensions {width}x{height}): {video_path}"
        )

    duration_sec = round(frame_idx / fps, 3)
    video_meta = {
        "name": spec.name,
        "video": spec.name + ".mp4",
        "alarm": spec.expected_alarm,
        "scenario_type": spec.scenario_type,
        "source_url": spec.source_url,
        "source_id": spec.source_id,
        "title": spec.title,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_idx,
        "duration_sec": duration_sec,
        "rois": spec.rois,
    }
    if spec.payment is not None:
        video_meta["payment"] = spec.payment
    if spec.fsm is not None:
        video_meta["fsm"] = spec.fsm

    hash_entry = {
        "name": spec.name,
        "filename": video_path.name,
        "source_url": spec.source_url,
        "source_id": spec.source_id,
        "frame_count": frame_idx,
        "frames": frame_records,
    }
    return video_meta, hash_entry


def _precommit_anti_leakage_gate(
    all_md5s: set[str],
    all_dhashes: set[int],
    source_urls: list[str],
    source_ids: list[str],
    dataset_clean_dir: Path,
) -> None:
    """Assert 0 overlap against dataset_clean/{train,valid} before committing manifest/hashes."""
    if not dataset_clean_dir.is_dir():
        return

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    unique_test_dh = list(all_dhashes)
    source_url_set = {u.strip() for u in source_urls if u.strip()}
    source_id_set = {s.strip() for s in source_ids if s.strip()}

    # Check source_url / source_id metadata if present in valid_freeze_manifest.json or train manifests
    for manifest_file in dataset_clean_dir.glob("*manifest*.json"):
        try:
            mdata = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = mdata.get("images", []) if isinstance(mdata, dict) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            s_url = str(entry.get("source_url") or "").strip()
            s_id = str(entry.get("source_id") or "").strip()
            if (s_url and s_url in source_url_set) or (s_id and s_id in source_id_set):
                raise RuntimeError(
                    f"Pre-commit anti-leakage gate FAILED: source match in {manifest_file}: "
                    f"url={s_url!r}, id={s_id!r}"
                )

    checked_images = 0
    overlaps: list[str] = []
    for split in ("train", "valid"):
        img_dir = dataset_clean_dir / split / "images"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in img_exts:
                continue
            raw = img_path.read_bytes()
            md5_hex = hashlib.md5(raw).hexdigest()
            arr = np.frombuffer(raw, dtype=np.uint8)
            gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            checked_images += 1
            dh = _compute_dhash64(gray)
            dh_flip = _compute_dhash64(cv2.flip(gray, 1))
            if md5_hex in all_md5s or any(
                (dh ^ td).bit_count() <= 8 or (dh_flip ^ td).bit_count() <= 8
                for td in unique_test_dh
            ):
                overlaps.append(f"{split}/images/{img_path.name}")

    if overlaps:
        raise RuntimeError(
            f"Pre-commit anti-leakage gate FAILED ({len(overlaps)} overlapping dataset_clean images): "
            f"{overlaps[:10]}"
        )
    print(
        f"[anti-leakage] PASS: 0 overlaps across {len(unique_test_dh)} test dHashes "
        f"({len(all_md5s)} MD5s) vs {checked_images} dataset_clean images."
    )


def acquire_all(
    out_dir: Path,
    force: bool = False,
    verify_only: bool = False,
    dataset_clean_dir: Path = Path("data/dataset_clean"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []
    hash_videos: list[dict[str, Any]] = []
    all_md5s: set[str] = set()
    all_dhashes: set[int] = set()
    source_urls: list[str] = []
    source_ids: list[str] = []
    filenames: list[str] = []

    for spec in DEFAULT_VIDEO_SPECS:
        video_path = out_dir / f"{spec.name}.mp4"
        if not verify_only and (force or not video_path.is_file() or video_path.stat().st_size == 0):
            print(f"[acquire] Downloading & normalizing {spec.name} from {spec.source_url} ...")
            _download_and_normalize(spec, video_path)
        elif not video_path.is_file():
            raise FileNotFoundError(f"Video missing in --verify-only mode: {video_path}")
        else:
            print(f"[acquire] Using existing {video_path} ...")

        print(f"[gate] Verifying & hashing 100% of frames for {video_path.name} ...")
        meta, h_entry = _admission_gate_and_hash(video_path, spec)
        manifest_entries.append(meta)
        hash_videos.append(h_entry)
        source_urls.append(spec.source_url)
        source_ids.append(spec.source_id)
        filenames.append(video_path.name)
        for fr in h_entry["frames"]:
            all_md5s.add(fr["md5"])
            all_dhashes.add(int(fr["dhash64"]))
            all_dhashes.add(int(fr["dhash64_hflip"]))
        print(
            f"[gate] PASS {spec.name}: {meta['width']}x{meta['height']} "
            f"fc={meta['frame_count']} fps={meta['fps']} dur={meta['duration_sec']}s "
            f"expected_alarm={meta['alarm']}"
        )

    _precommit_anti_leakage_gate(
        all_md5s=all_md5s,
        all_dhashes=all_dhashes,
        source_urls=source_urls,
        source_ids=source_ids,
        dataset_clean_dir=dataset_clean_dir,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    leakage_payload = {
        "version": 1,
        "video_count": len(hash_videos),
        "total_frames_hashed": sum(v["frame_count"] for v in hash_videos),
        "source_urls": source_urls,
        "source_ids": source_ids,
        "filenames": filenames,
        "all_md5s": sorted(all_md5s),
        "all_dhashes": sorted(all_dhashes),
        "videos": hash_videos,
    }
    leakage_path = out_dir / "leakage_hashes.json"
    leakage_path.write_text(
        json.dumps(leakage_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[done] Wrote {manifest_path} ({len(manifest_entries)} videos) and "
        f"{leakage_path} ({leakage_payload['total_frames_hashed']} frames hashed)."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Acquire real internet test videos, normalize via ffmpeg, verify Admission Gate, and write manifest + 100%-frame leakage hashes."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/test_videos",
        help='Output directory for test videos, manifest.json, and leakage_hashes.json (default: "data/test_videos").',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-normalize videos even if they already exist.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing videos and regenerate manifest.json + leakage_hashes.json.",
    )
    parser.add_argument(
        "--dataset-clean-dir",
        type=str,
        default="data/dataset_clean",
        help='Dataset directory checked by pre-commit anti-leakage gate (default: "data/dataset_clean").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    acquire_all(
        Path(args.out_dir),
        force=args.force,
        verify_only=args.verify_only,
        dataset_clean_dir=Path(args.dataset_clean_dir),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
