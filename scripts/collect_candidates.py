"""Multi-source open-access candidate image collector, cleaner, deduplicator, and reporter.

Collects unlabeled candidate images for single-product retail shoplifting detection
without requiring API keys or login credentials.

Sources:
  1. Wikimedia Commons MediaWiki API (`wikimedia`)
  2. Open Web Image Search via DuckDuckGo (`ddg`) and icrawler Bing (`icrawler`)
  3. Hugging Face Hub streaming datasets (`hf`)
  4. Optional short CC/open video clips via `yt-dlp` + OpenCV (`ytdlp`)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("collect_candidates")

USER_AGENT = (
    "ThiefDetectionDatasetCollector/1.0 "
    "(https://github.com/local/thief_detection; open-source retail research)"
)
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"

CATEGORIES_ORDER = (
    "target_product",
    "in_hand_occluded",
    "hard_negatives",
    "retail_context",
)

DEFAULT_TARGETS: dict[str, int] = {
    "target_product": 120,
    "in_hand_occluded": 100,
    "hard_negatives": 80,
    "retail_context": 40,
}

DEFAULT_QUERIES: dict[str, list[str]] = {
    "target_product": [
        "coca cola can",
        "kutu kola",
        "soda can aluminum",
        "coca cola classic can",
        "beverage can supermarket shelf",
        "red soda can closeup",
    ],
    "in_hand_occluded": [
        "soda can in hand",
        "holding coca cola can",
        "person holding soda can",
        "hand holding beverage can",
        "drinking from soda can",
        "elinde kutu kola",
    ],
    "hard_negatives": [
        "person holding smartphone in hand",
        "person holding wallet in hand",
        "empty supermarket shelf",
        "person holding paper cup",
        "person holding snack bag",
        "hand holding plastic bottle",
    ],
    "retail_context": [
        "supermarket aisle shelves",
        "grocery store checkout counter",
        "convenience store beverage cooler",
        "retail store interior shopping",
        "supermarket cashier counter",
    ],
}

MIN_SHORT_SIDE = 320
MAX_ASPECT_RATIO = 3.0
DEFAULT_MIN_SHARPNESS = 40.0
DHASH_MAX_DISTANCE = 5
JPEG_QUALITY = 90


@dataclass
class CandidateMeta:
    """Metadata for a cleaned candidate image before/after final naming."""

    filepath: str
    category: str
    source: str
    query: str
    source_url: str
    width: int
    height: int
    sharpness: float
    md5: str
    dhash: int
    size_bytes: int


def compute_dhash(gray_img: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from a grayscale OpenCV image."""
    resized = cv2.resize(
        gray_img,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    )
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def compute_sharpness(gray_img: np.ndarray) -> float:
    """Return Laplacian variance sharpness score."""
    return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())


def directory_size_bytes(root: Path) -> int:
    """Return total size in bytes of all files under root."""
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


class CategoryStats:
    """Tracks download, rejection, and source error statistics for a category."""

    def __init__(self, category: str) -> None:
        self.category = category
        self.attempted_by_source: dict[str, int] = defaultdict(int)
        self.kept_by_source: dict[str, int] = defaultdict(int)
        self.rejected: dict[str, int] = defaultdict(int)
        self.errors: list[dict[str, str]] = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "attempted_by_source": dict(self.attempted_by_source),
            "kept_by_source": dict(self.kept_by_source),
            "rejected": dict(self.rejected),
            "errors": list(self.errors),
        }


def validate_and_encode_image(
    raw_bytes: bytes,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
) -> tuple[bytes, int, int, float, str, int] | tuple[None, str]:
    """Validate raw image bytes, reject animated/corrupt/small/blurry images, return RGB JPEG.

    Returns either:
      (jpg_bytes, width, height, sharpness, md5_hex, dhash_int)
    or:
      (None, rejection_reason)
    """
    if not raw_bytes:
        return None, "corrupt_or_empty"

    # Quick check for SVG XML payloads
    head = raw_bytes[:256].lstrip().lower()
    if head.startswith(b"<svg") or b"<svg" in head:
        return None, "animated_or_svg"

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt == "GIF" or getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None, "animated_or_svg"
            img.load()
            rgb = img.convert("RGB")
            width, height = rgb.size
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None, "corrupt_or_empty"

    short_side = min(width, height)
    long_side = max(width, height)
    if short_side < MIN_SHORT_SIDE:
        return None, "low_resolution"
    if (long_side / short_side) > MAX_ASPECT_RATIO:
        return None, "extreme_aspect_ratio"

    # Cap huge images at 1920px long side so 340 images stay well within 300 MB
    if long_side > 1920:
        scale = 1920.0 / long_side
        new_w = max(MIN_SHORT_SIDE, int(round(width * scale)))
        new_h = max(MIN_SHORT_SIDE, int(round(height * scale)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        width, height = rgb.size

    np_rgb = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2GRAY)
    sharpness = compute_sharpness(gray)
    if sharpness < min_sharpness:
        return None, "blurry"

    dhash = compute_dhash(gray)

    out_buf = io.BytesIO()
    rgb.save(out_buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    jpg_bytes = out_buf.getvalue()
    md5_hex = hashlib.md5(jpg_bytes).hexdigest()
    return jpg_bytes, width, height, sharpness, md5_hex, dhash


class CategoryCollector:
    """Collects and filters images for one category from multiple open sources."""

    def __init__(
        self,
        category: str,
        target_count: int,
        queries: list[str],
        output_root: Path,
        max_bytes: int,
        min_sharpness: float = DEFAULT_MIN_SHARPNESS,
    ) -> None:
        self.category = category
        self.target_count = target_count
        self.queries = queries
        self.output_root = output_root
        self.cat_dir = output_root / category
        self.cat_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.min_sharpness = min_sharpness

        self.stats = CategoryStats(category)
        self.records: list[CandidateMeta] = []
        self._seen_md5: set[str] = set()
        self._seen_dhashes: list[int] = []
        self._seen_urls: set[str] = set()
        self._counter = 0

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})

    def _reached_limit(self) -> bool:
        if len(self.records) >= self.target_count:
            return True
        if directory_size_bytes(self.output_root) >= self.max_bytes:
            LOGGER.warning(
                "[%s] Reached total size budget (%d bytes). Stopping downloads.",
                self.category,
                self.max_bytes,
            )
            return True
        return False

    def _is_duplicate(self, md5_hex: str, dhash: int) -> bool:
        if md5_hex in self._seen_md5:
            return True
        for existing in self._seen_dhashes:
            if hamming_distance(dhash, existing) <= DHASH_MAX_DISTANCE:
                return True
        return False

    def _ingest_bytes(
        self,
        raw_bytes: bytes,
        source: str,
        query: str,
        source_url: str,
    ) -> bool:
        if self._reached_limit():
            return False

        self.stats.attempted_by_source[source] += 1
        result = validate_and_encode_image(raw_bytes, min_sharpness=self.min_sharpness)
        if result[0] is None:
            reason = str(result[1])
            self.stats.rejected[reason] += 1
            return False

        jpg_bytes, width, height, sharpness, md5_hex, dhash = result
        if self._is_duplicate(md5_hex, dhash):
            self.stats.rejected["duplicate"] += 1
            return False

        self._counter += 1
        tmp_name = f"_raw_{self.category}_{source}_{self._counter:04d}.jpg"
        dst = self.cat_dir / tmp_name
        dst.write_bytes(jpg_bytes)

        self._seen_md5.add(md5_hex)
        self._seen_dhashes.append(dhash)
        self.stats.kept_by_source[source] += 1
        self.records.append(
            CandidateMeta(
                filepath=str(dst),
                category=self.category,
                source=source,
                query=query,
                source_url=source_url,
                width=width,
                height=height,
                sharpness=round(sharpness, 2),
                md5=md5_hex,
                dhash=dhash,
                size_bytes=len(jpg_bytes),
            )
        )
        return True

    def _download_url(self, url: str, timeout: float = 12.0) -> bytes | None:
        if not url or url in self._seen_urls:
            return None
        self._seen_urls.add(url)
        try:
            resp = self._session.get(url, timeout=timeout, stream=True)
            if resp.status_code != 200:
                return None
            content_type = resp.headers.get("Content-Type", "").lower()
            if "svg" in content_type or "gif" in content_type or "html" in content_type:
                return None
            # Limit single download to 15 MB
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > 15 * 1024 * 1024:
                    return None
                chunks.append(chunk)
            return b"".join(chunks)
        except requests.RequestException:
            return None

    # ------------------------------------------------------------------
    # Source 1: Wikimedia Commons MediaWiki API
    # ------------------------------------------------------------------
    def collect_wikimedia(self, max_per_query: int = 25) -> None:
        if self._reached_limit():
            return
        LOGGER.info("[%s] Querying Wikimedia Commons API...", self.category)
        for query in self.queries:
            if self._reached_limit():
                break
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": query,
                "gsrlimit": min(max_per_query, 50),
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
            }
            try:
                resp = self._session.get(WIKIMEDIA_API, params=params, timeout=15.0)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                msg = f"Wikimedia query '{query}' failed: {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "wikimedia", "error": msg})
                continue

            pages = (payload.get("query") or {}).get("pages") or {}
            for page in pages.values():
                if self._reached_limit():
                    break
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                mime = str(info.get("mime", "")).lower()
                if mime not in ("image/jpeg", "image/png", "image/webp"):
                    continue
                w = int(info.get("width") or 0)
                h = int(info.get("height") or 0)
                if min(w, h) < MIN_SHORT_SIDE:
                    continue
                url = str(info.get("url") or "")
                raw = self._download_url(url)
                if raw is not None:
                    self._ingest_bytes(raw, "wikimedia", query, url)
                time.sleep(0.15)
            time.sleep(0.4)

    # ------------------------------------------------------------------
    # Source 2A: DuckDuckGo Image Search (ddgs / duckduckgo_search)
    # ------------------------------------------------------------------
    def collect_ddg(self, max_per_query: int = 35) -> None:
        if self._reached_limit():
            return
        ddgs_cls = None
        try:
            from ddgs import DDGS  # type: ignore[import-not-found]
            ddgs_cls = DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore[import-not-found]
                ddgs_cls = DDGS
            except ImportError:
                msg = "Neither 'ddgs' nor 'duckduckgo_search' is installed."
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "ddg", "error": msg})
                return

        LOGGER.info("[%s] Querying DuckDuckGo Image Search...", self.category)
        for query in self.queries:
            if self._reached_limit():
                break
            try:
                with ddgs_cls() as ddgs:
                    results = list(ddgs.images(query, max_results=max_per_query))
            except Exception as exc:
                msg = f"DDG query '{query}' failed: {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "ddg", "error": msg})
                time.sleep(2.0)
                continue

            for item in results:
                if self._reached_limit():
                    break
                url = str(item.get("image") or item.get("thumbnail") or "")
                raw = self._download_url(url, timeout=10.0)
                if raw is not None:
                    self._ingest_bytes(raw, "ddg", query, url)
            time.sleep(1.5)

    # ------------------------------------------------------------------
    # Source 2B: icrawler (BingImageCrawler, no API key required)
    # ------------------------------------------------------------------
    def collect_icrawler(self, max_per_query: int = 35) -> None:
        if self._reached_limit():
            return
        try:
            from icrawler.builtin import BingImageCrawler  # type: ignore[import-not-found]
            from icrawler.downloader import ImageDownloader  # type: ignore[import-not-found]
        except ImportError:
            msg = "'icrawler' is not installed."
            LOGGER.warning("[%s] %s", self.category, msg)
            self.stats.errors.append({"source": "icrawler", "error": msg})
            return

        LOGGER.info("[%s] Querying Bing via icrawler...", self.category)
        collector_ref = self

        for query in self.queries:
            if self._reached_limit():
                break
            remaining = self.target_count - len(self.records)
            num_to_fetch = min(max_per_query, max(10, remaining + 15))
            current_query = query

            class _MemoryIngestDownloader(ImageDownloader):
                def download(self, task, default_ext, timeout=8, max_retry=1, overwrite=False, **kwargs):
                    if collector_ref._reached_limit():
                        return
                    file_url = task.get("file_url")
                    if not file_url:
                        return
                    raw = collector_ref._download_url(str(file_url), timeout=timeout)
                    if raw is not None:
                        collector_ref._ingest_bytes(raw, "icrawler", current_query, str(file_url))

            try:
                with tempfile.TemporaryDirectory(prefix="icrawler_") as tmp_dir:
                    crawler = BingImageCrawler(
                        downloader_cls=_MemoryIngestDownloader,
                        feeder_threads=1,
                        parser_threads=1,
                        downloader_threads=2,
                        storage={"root_dir": tmp_dir},
                        log_level=logging.ERROR,
                    )
                    crawler.crawl(keyword=query, max_num=num_to_fetch)
            except Exception as exc:
                msg = f"icrawler query '{query}' failed: {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "icrawler", "error": msg})
            time.sleep(1.0)

    # ------------------------------------------------------------------
    # Source 3: Hugging Face Hub (streaming=True)
    # ------------------------------------------------------------------
    def collect_huggingface(self, max_samples: int = 25) -> None:
        if self._reached_limit():
            return
        if self.category not in ("hard_negatives", "retail_context"):
            return
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError:
            msg = "'datasets' is not installed."
            LOGGER.warning("[%s] %s", self.category, msg)
            self.stats.errors.append({"source": "hf", "error": msg})
            return

        # Open, no-login parquet-backed Hugging Face datasets
        candidates = [
            ("detection-datasets/coco", "val"),
            ("keremberke/grocery-store-object-detection", "train"),
        ]
        # COCO category IDs useful for hard_negatives (person=0, handbag=26, bottle=39, cup=41, cell phone=67)
        hard_neg_coco_ids = {0, 26, 39, 41, 67}

        added = 0
        for ds_name, split in candidates:
            if self._reached_limit() or added >= max_samples:
                break
            LOGGER.info("[%s] Streaming sample from HF dataset %s (%s)...", self.category, ds_name, split)
            try:
                stream = load_dataset(ds_name, split=split, streaming=True)
            except Exception as exc:
                msg = f"HF dataset '{ds_name}' failed to open: {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "hf", "error": msg})
                continue

            inspected = 0
            try:
                for row in stream:
                    if self._reached_limit() or added >= max_samples or inspected >= 180:
                        break
                    inspected += 1
                    pil_img = row.get("image")
                    if pil_img is None:
                        continue

                    if ds_name == "detection-datasets/coco" and self.category == "hard_negatives":
                        objs = row.get("objects") or {}
                        cats = set(objs.get("category") or [])
                        if not (cats & hard_neg_coco_ids):
                            continue

                    buf = io.BytesIO()
                    pil_img.convert("RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
                    img_id = row.get("image_id", inspected)
                    source_url = f"https://huggingface.co/datasets/{ds_name}/blob/main/{split}#{img_id}"
                    if self._ingest_bytes(buf.getvalue(), "hf", f"{ds_name}:{split}", source_url):
                        added += 1
            except Exception as exc:
                msg = f"HF streaming error on '{ds_name}': {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "hf", "error": msg})

    # ------------------------------------------------------------------
    # Source 4: Optional yt-dlp short CC/open clips for in_hand_occluded
    # ------------------------------------------------------------------
    def collect_ytdlp_frames(self, max_clips: int = 2, every_n: int = 18) -> None:
        if self._reached_limit() or self.category != "in_hand_occluded":
            return
        ytdlp_bin = shutil.which("yt-dlp")
        if not ytdlp_bin:
            return

        LOGGER.info(
            "[%s] Still below target (%d/%d). Attempting short open video clips via yt-dlp...",
            self.category,
            len(self.records),
            self.target_count,
        )
        search_query = "ytsearch4:holding soda can in hand review shorts"
        with tempfile.TemporaryDirectory(prefix="ytdlp_cand_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            cmd = [
                ytdlp_bin,
                search_query,
                "--match-filter",
                "duration <= 60 & !is_live",
                "--max-downloads",
                str(max_clips),
                "--no-playlist",
                "--write-info-json",
                "-f",
                "mp4[height<=720]/best[height<=720]",
                "-o",
                str(tmp_path / "%(id)s.%(ext)s"),
            ]
            try:
                subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
            except Exception as exc:
                msg = f"yt-dlp execution failed: {exc}"
                LOGGER.warning("[%s] %s", self.category, msg)
                self.stats.errors.append({"source": "ytdlp", "error": msg})
                return

            video_files = [
                p for p in tmp_path.iterdir() if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")
            ]
            if not video_files:
                self.stats.errors.append(
                    {"source": "ytdlp", "error": "No short open video clips matched filter."}
                )
                return

            for vpath in video_files:
                if self._reached_limit():
                    break
                info_json = vpath.with_suffix(".info.json")
                video_url = f"https://www.youtube.com/watch?v={vpath.stem}"
                if info_json.is_file():
                    try:
                        info = json.loads(info_json.read_text(encoding="utf-8"))
                        video_url = str(info.get("webpage_url") or video_url)
                    except Exception:
                        pass

                cap = cv2.VideoCapture(str(vpath))
                if not cap.isOpened():
                    continue
                frame_idx = 0
                extracted_from_clip = 0
                try:
                    while not self._reached_limit() and extracted_from_clip < 20:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        if frame_idx % every_n == 0:
                            ok_enc, enc = cv2.imencode(
                                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                            )
                            if ok_enc:
                                if self._ingest_bytes(
                                    enc.tobytes(),
                                    "ytdlp",
                                    f"clip:{vpath.stem}",
                                    f"{video_url}#frame={frame_idx}",
                                ):
                                    extracted_from_clip += 1
                        frame_idx += 1
                finally:
                    cap.release()
                    # Explicitly remove raw video immediately
                    vpath.unlink(missing_ok=True)

    def run(self) -> tuple[list[CandidateMeta], CategoryStats]:
        """Run all applicable sources for this category in priority order."""
        # 1. Wikimedia Commons (open license)
        self.collect_wikimedia(max_per_query=25)
        # 2. Hugging Face streaming (for hard_negatives & retail_context)
        if self.category in ("hard_negatives", "retail_context"):
            self.collect_huggingface(max_samples=25 if self.category == "hard_negatives" else 15)
        # 3. DuckDuckGo image search
        self.collect_ddg(max_per_query=35)
        # 4. icrawler (Bing) if still below target
        if not self._reached_limit():
            self.collect_icrawler(max_per_query=40)
        # 5. Optional yt-dlp short clips if in_hand_occluded is still below target
        if not self._reached_limit() and self.category == "in_hand_occluded":
            self.collect_ytdlp_frames(max_clips=2, every_n=18)

        # Persist per-category partial metadata for safe parallel execution
        meta_path = self.output_root / f".meta_{self.category}.json"
        meta_payload = {
            "category": self.category,
            "records": [asdict(r) for r in self.records],
            "stats": self.stats.to_dict(),
        }
        meta_path.write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        LOGGER.info(
            "[%s] Done: kept %d/%d clean images.",
            self.category,
            len(self.records),
            self.target_count,
        )
        return self.records, self.stats


def finalize_collection(output_root: Path, max_mb: float) -> dict[str, Any]:
    """Run global cross-category deduplication, standard renaming, manifest.csv, and COLLECTION_REPORT.md."""
    max_bytes = int(max_mb * 1024 * 1024)
    all_records: list[CandidateMeta] = []
    all_stats: dict[str, dict[str, Any]] = {}

    for cat in CATEGORIES_ORDER:
        meta_file = output_root / f".meta_{cat}.json"
        if not meta_file.is_file():
            all_stats[cat] = {
                "category": cat,
                "attempted_by_source": {},
                "kept_by_source": {},
                "rejected": {},
                "errors": [],
            }
            continue
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
        all_stats[cat] = payload.get("stats", {})
        for rec in payload.get("records", []):
            p = Path(rec["filepath"])
            if p.is_file():
                all_records.append(CandidateMeta(**rec))

    # Global cross-category deduplication (MD5 + dHash <= 5) and 300 MB budget enforcement
    global_md5: set[str] = set()
    global_dhashes: list[int] = []
    kept: list[CandidateMeta] = []
    running_bytes = 0
    cross_dups = 0
    budget_trimmed = 0

    for rec in all_records:
        p = Path(rec.filepath)
        if not p.is_file():
            continue
        is_dup = rec.md5 in global_md5 or any(
            hamming_distance(rec.dhash, h) <= DHASH_MAX_DISTANCE for h in global_dhashes
        )
        if is_dup:
            p.unlink(missing_ok=True)
            cross_dups += 1
            all_stats[rec.category].setdefault("rejected", {})
            all_stats[rec.category]["rejected"]["duplicate"] = (
                all_stats[rec.category]["rejected"].get("duplicate", 0) + 1
            )
            continue

        if running_bytes + rec.size_bytes > max_bytes:
            p.unlink(missing_ok=True)
            budget_trimmed += 1
            all_stats[rec.category].setdefault("rejected", {})
            all_stats[rec.category]["rejected"]["size_budget"] = (
                all_stats[rec.category]["rejected"].get("size_budget", 0) + 1
            )
            continue

        global_md5.add(rec.md5)
        global_dhashes.append(rec.dhash)
        running_bytes += rec.size_bytes
        kept.append(rec)

    # Standard sequential renaming: {kategori}_{kaynak}_{0001}.jpg
    seq_counters: dict[tuple[str, str], int] = defaultdict(int)
    final_records: list[CandidateMeta] = []

    # First move to temporary unique names to avoid collisions if re-finalizing
    staged: list[tuple[Path, CandidateMeta]] = []
    for idx, rec in enumerate(kept, start=1):
        src = Path(rec.filepath)
        tmp = src.with_name(f"_stage_{idx:05d}.jpg")
        src.rename(tmp)
        staged.append((tmp, rec))

    for tmp_path, rec in staged:
        key = (rec.category, rec.source)
        seq_counters[key] += 1
        final_name = f"{rec.category}_{rec.source}_{seq_counters[key]:04d}.jpg"
        final_path = output_root / rec.category / final_name
        tmp_path.rename(final_path)

        try:
            rel_path = final_path.relative_to(Path.cwd())
        except ValueError:
            rel_path = final_path

        final_records.append(
            CandidateMeta(
                filepath=str(rel_path),
                category=rec.category,
                source=rec.source,
                query=rec.query,
                source_url=rec.source_url,
                width=rec.width,
                height=rec.height,
                sharpness=rec.sharpness,
                md5=rec.md5,
                dhash=rec.dhash,
                size_bytes=rec.size_bytes,
            )
        )

    # Remove any leftover temporary files or partial meta files
    for cat in CATEGORIES_ORDER:
        cat_dir = output_root / cat
        if cat_dir.is_dir():
            for leftover in cat_dir.glob("_raw_*.jpg"):
                leftover.unlink(missing_ok=True)
            for leftover in cat_dir.glob("_stage_*.jpg"):
                leftover.unlink(missing_ok=True)
        meta_file = output_root / f".meta_{cat}.json"
        meta_file.unlink(missing_ok=True)

    # Write manifest.csv
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["filepath", "category", "source", "query", "source_url", "width", "height", "sharpness"]
        )
        for rec in final_records:
            writer.writerow(
                [
                    rec.filepath,
                    rec.category,
                    rec.source,
                    rec.query,
                    rec.source_url,
                    rec.width,
                    rec.height,
                    f"{rec.sharpness:.2f}",
                ]
            )

    # Aggregate final counts by category and by source
    final_by_cat: dict[str, int] = defaultdict(int)
    final_by_source: dict[str, int] = defaultdict(int)
    final_by_cat_source: dict[tuple[str, str], int] = defaultdict(int)
    for rec in final_records:
        final_by_cat[rec.category] += 1
        final_by_source[rec.source] += 1
        final_by_cat_source[(rec.category, rec.source)] += 1

    total_bytes = directory_size_bytes(output_root)
    total_mb = total_bytes / (1024.0 * 1024.0)

    # Write COLLECTION_REPORT.md
    report_lines = [
        "# Aday Veri Toplama Raporu (`data/candidate_unlabeled/`)",
        "",
        f"- **Toplam Temiz Aday Görsel:** {len(final_records)}",
        f"- **Toplam Disk Boyutu:** {total_mb:.2f} MB (Limit: {max_mb:.0f} MB)",
        f"- **Kategoriler Arası Kopya Temizliği:** {cross_dups} görsel elendi",
        f"- **Boyut Limiti Nedeniyle Kırpılan:** {budget_trimmed} görsel",
        f"- **Manifest:** `data/candidate_unlabeled/manifest.csv`",
        "",
        "## Kategori Bazlı Özet",
        "",
        "| Kategori | Hedef | İndirilen / Denenen | Elenen | Kalan Temiz |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for cat in CATEGORIES_ORDER:
        st = all_stats.get(cat, {})
        attempted = sum(st.get("attempted_by_source", {}).values())
        rejected_total = sum(st.get("rejected", {}).values())
        kept_cnt = final_by_cat[cat]
        report_lines.append(
            f"| `{cat}` | {DEFAULT_TARGETS[cat]} | {attempted} | {rejected_total} | **{kept_cnt}** |"
        )

    report_lines.extend(
        [
            "",
            "## Kaynak Bazlı Temiz Görsel Dağılımı",
            "",
            "| Kaynak | `target_product` | `in_hand_occluded` | `hard_negatives` | `retail_context` | Toplam |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    all_sources = sorted(set(final_by_source.keys()) | {"wikimedia", "ddg", "icrawler", "hf", "ytdlp"})
    for src_name in all_sources:
        row_counts = [final_by_cat_source[(cat, src_name)] for cat in CATEGORIES_ORDER]
        report_lines.append(
            f"| `{src_name}` | {row_counts[0]} | {row_counts[1]} | {row_counts[2]} | {row_counts[3]} | **{sum(row_counts)}** |"
        )

    report_lines.extend(["", "## Eleme Nedenleri (Toplam)", ""])
    rej_agg: dict[str, int] = defaultdict(int)
    for cat in CATEGORIES_ORDER:
        for reason, cnt in all_stats.get(cat, {}).get("rejected", {}).items():
            rej_agg[reason] += int(cnt)
    if rej_agg:
        report_lines.append("| Neden | Elenen Görsel Sayısı |")
        report_lines.append("| --- | ---: |")
        for reason, cnt in sorted(rej_agg.items(), key=lambda kv: -kv[1]):
            report_lines.append(f"| `{reason}` | {cnt} |")
    else:
        report_lines.append("- Elenen görsel bulunmamaktadır.")

    report_lines.extend(["", "## Kaynak Hataları / Uyarılar", ""])
    all_errors: list[tuple[str, str, str]] = []
    for cat in CATEGORIES_ORDER:
        for err in all_stats.get(cat, {}).get("errors", []):
            all_errors.append((cat, str(err.get("source", "")), str(err.get("error", ""))))
    if all_errors:
        for cat, src_name, msg in all_errors[:30]:
            report_lines.append(f"- **[{cat} / {src_name}]** {msg}")
        if len(all_errors) > 30:
            report_lines.append(f"- *(+{len(all_errors) - 30} ek uyarı kısaltıldı)*")
    else:
        report_lines.append("- Tüm kaynaklar hatasız tamamlandı.")

    report_lines.append("")
    report_path = output_root / "COLLECTION_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "total_clean": len(final_records),
        "by_category": dict(final_by_cat),
        "by_source": dict(final_by_source),
        "total_mb": round(total_mb, 2),
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect, clean, deduplicate, and catalog open-access candidate unlabeled images "
            "for single-product retail shoplifting detection."
        )
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/candidate_unlabeled",
        help='Root output directory (default: "data/candidate_unlabeled").',
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CATEGORIES_ORDER,
        default=list(CATEGORIES_ORDER),
        help="Subset of categories to collect (default: all 4).",
    )
    parser.add_argument(
        "--product-queries",
        nargs="+",
        default=None,
        help="Optional custom search queries overriding default target_product queries.",
    )
    parser.add_argument(
        "--in-hand-queries",
        nargs="+",
        default=None,
        help="Optional custom search queries overriding default in_hand_occluded queries.",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=300.0,
        help="Maximum total output directory size in MB (default: 300.0).",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=DEFAULT_MIN_SHARPNESS,
        help="Minimum Laplacian variance sharpness threshold (default: 40.0).",
    )
    parser.add_argument(
        "--no-finalize",
        action="store_true",
        help="Skip global deduplication/renaming/report (for parallel per-category workers).",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only run global deduplication, standard renaming, manifest.csv, and COLLECTION_REPORT.md.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.max_mb * 1024 * 1024)

    if not args.finalize_only:
        queries_map = {k: list(v) for k, v in DEFAULT_QUERIES.items()}
        if args.product_queries:
            queries_map["target_product"] = list(args.product_queries)
        if args.in_hand_queries:
            queries_map["in_hand_occluded"] = list(args.in_hand_queries)

        for cat in args.categories:
            collector = CategoryCollector(
                category=cat,
                target_count=DEFAULT_TARGETS[cat],
                queries=queries_map[cat],
                output_root=output_root,
                max_bytes=max_bytes,
                min_sharpness=args.min_sharpness,
            )
            collector.run()

    if not args.no_finalize:
        summary = finalize_collection(output_root=output_root, max_mb=args.max_mb)
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
