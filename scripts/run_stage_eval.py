"""Stage-wise validation and end-to-end pipeline evaluation script.

Runs Ultralytics validation on a specified dataset YAML and, unless `--val-only`
is provided, runs `ShopliftingPipeline` (`SceneDetector` + `PaymentDetector` +
`ShopliftingFSM`) frame-by-frame across every video in `manifest.json`, writing
annotated `.mp4` outputs, alarm evidence artifacts, `val_metrics.json`, and
`e2e_summary.json`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import ShopliftingPipeline
from src.schemas import FSMConfig, PaymentConfig, PersonState, SystemConfig


def _build_system_config(raw: dict[str, Any]) -> SystemConfig:
    """Validate and construct a SystemConfig from a parsed YAML/JSON mapping."""
    raw_rois = raw["rois"]
    rois: dict[str, list[tuple[float, float]]] = {}
    for name, pts in raw_rois.items():
        rois[str(name)] = [(float(pt[0]), float(pt[1])) for pt in pts]

    raw_fsm = raw["fsm"]
    fsm = FSMConfig(
        pickup_iou_threshold=float(raw_fsm["pickup_iou_threshold"]),
        pickup_margin_px=int(raw_fsm["pickup_margin_px"]),
        require_shelf_roi=bool(raw_fsm["require_shelf_roi"]),
        stationary_frames=int(raw_fsm["stationary_frames"]),
        stationary_max_drift_px=float(raw_fsm["stationary_max_drift_px"]),
    )

    raw_payment = raw["payment"]
    payment = PaymentConfig(
        hsv_lower=tuple(int(v) for v in raw_payment["hsv_lower"]),  # type: ignore[arg-type]
        hsv_upper=tuple(int(v) for v in raw_payment["hsv_upper"]),  # type: ignore[arg-type]
        green_ratio_threshold=float(raw_payment["green_ratio_threshold"]),
        consecutive_frames=int(raw_payment["consecutive_frames"]),
    )

    return SystemConfig(
        model_mode=str(raw["model_mode"]),
        person_model=str(raw["person_model"]),
        product_model=str(raw["product_model"]),
        dev_standin_class=str(raw["dev_standin_class"]),
        imgsz=int(raw["imgsz"]),
        conf_person=float(raw["conf_person"]),
        conf_product=float(raw["conf_product"]),
        rois=rois,
        fsm=fsm,
        payment=payment,
    )


def _merge_video_overrides(
    base_raw: dict[str, Any],
    entry: dict[str, Any],
) -> dict[str, Any]:
    """Merge per-video ROI, payment, and optional FSM overrides into base config dict."""
    merged = copy.deepcopy(base_raw)
    if isinstance(entry.get("rois"), dict):
        merged.setdefault("rois", {})
        for roi_name, pts in entry["rois"].items():
            merged["rois"][roi_name] = pts
    if isinstance(entry.get("payment"), dict):
        merged.setdefault("payment", {})
        merged["payment"].update(entry["payment"])
    if isinstance(entry.get("fsm"), dict):
        merged.setdefault("fsm", {})
        merged["fsm"].update(entry["fsm"])
    for key in ("conf_person", "conf_product", "imgsz"):
        if key in entry and entry[key] is not None:
            merged[key] = entry[key]
    return merged


def _extract_metrics(val_result: Any) -> dict[str, float]:
    """Extract mAP50, mAP50-95, Precision, and Recall from Ultralytics validation output."""
    results_dict = getattr(val_result, "results_dict", None) or {}
    box = getattr(val_result, "box", None)

    def _pick(dict_keys: tuple[str, ...], box_attr: str) -> float:
        for key in dict_keys:
            if key in results_dict and results_dict[key] is not None:
                return round(float(results_dict[key]), 6)
        if box is not None and hasattr(box, box_attr):
            val = getattr(box, box_attr)
            if val is not None:
                return round(float(val), 6)
        return 0.0

    return {
        "mAP50": _pick(("metrics/mAP50(B)", "metrics/mAP50"), "map50"),
        "mAP50-95": _pick(("metrics/mAP50-95(B)", "metrics/mAP50-95"), "map"),
        "Precision": _pick(("metrics/precision(B)", "metrics/precision"), "mp"),
        "Recall": _pick(("metrics/recall(B)", "metrics/recall"), "mr"),
    }


def _compute_dhash64(gray_img: np.ndarray) -> int:
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def _hash_image_file(img_path: Path) -> tuple[str, int, int] | None:
    raw = img_path.read_bytes()
    md5_hex = hashlib.md5(raw).hexdigest()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    dh = _compute_dhash64(img)
    dh_flip = _compute_dhash64(cv2.flip(img, 1))
    return md5_hex, dh, dh_flip


def _resolve_split_images_dir(data_yaml: dict[str, Any], data_path: Path, split_key: str) -> Path | None:
    raw_val = data_yaml.get(split_key)
    if not raw_val:
        return None
    base_root = Path(str(data_yaml.get("path") or data_path.parent))
    if not base_root.is_absolute():
        base_root = (data_path.parent / base_root).resolve()
    rel = Path(str(raw_val))
    candidate = rel if rel.is_absolute() else (base_root / rel)
    if candidate.is_dir():
        return candidate
    alt = data_path.parent / rel
    return alt if alt.is_dir() else None


def _compute_leakage_check(
    data_yaml: dict[str, Any],
    data_path: Path,
    test_hashes_path: Path,
) -> dict[str, int]:
    """Check exact MD5 and perceptual dHash64 overlaps among train, valid, and test videos."""
    train_dir = _resolve_split_images_dir(data_yaml, data_path, "train")
    valid_dir = _resolve_split_images_dir(data_yaml, data_path, "val")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def _scan_dir(d: Path | None) -> list[tuple[str, int, int]]:
        if d is None or not d.is_dir():
            return []
        hashes: list[tuple[str, int, int]] = []
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in img_exts:
                res = _hash_image_file(p)
                if res is not None:
                    hashes.append(res)
        return hashes

    train_hashes = _scan_dir(train_dir)
    valid_hashes = _scan_dir(valid_dir)

    train_md5 = {h[0] for h in train_hashes}
    train_dh = [h[1] for h in train_hashes]

    train_valid_overlap = 0
    for md5_hex, dh, dh_flip in valid_hashes:
        if md5_hex in train_md5 or any(
            (dh ^ th).bit_count() <= 6 or (dh_flip ^ th).bit_count() <= 6 for th in train_dh
        ):
            train_valid_overlap += 1

    train_test_overlap = 0
    valid_test_overlap = 0
    if test_hashes_path.is_file():
        th_data = json.loads(test_hashes_path.read_text(encoding="utf-8"))
        test_md5: set[str] = set()
        test_dhashes: list[int] = []
        for vrec in th_data.get("videos", []):
            for frec in vrec.get("frames", []):
                test_md5.add(str(frec["md5"]))
                test_dhashes.append(int(frec["dhash64"]))
                if "dhash64_hflip" in frec:
                    test_dhashes.append(int(frec["dhash64_hflip"]))
        if not test_dhashes and "all_dhashes" in th_data:
            test_dhashes = [int(x) for x in th_data["all_dhashes"]]
        if not test_md5 and "all_md5s" in th_data:
            test_md5 = {str(x) for x in th_data["all_md5s"]}

        # Deduplicate dhashes to keep bitwise comparison rapid
        unique_test_dh = list(set(test_dhashes))

        for md5_hex, dh, dh_flip in train_hashes:
            if md5_hex in test_md5 or any(
                (dh ^ td).bit_count() <= 8 or (dh_flip ^ td).bit_count() <= 8
                for td in unique_test_dh
            ):
                train_test_overlap += 1

        for md5_hex, dh, dh_flip in valid_hashes:
            if md5_hex in test_md5 or any(
                (dh ^ td).bit_count() <= 8 or (dh_flip ^ td).bit_count() <= 8
                for td in unique_test_dh
            ):
                valid_test_overlap += 1

    return {
        "train_valid_overlap": train_valid_overlap,
        "train_test_video_overlap": train_test_overlap,
        "valid_test_video_overlap": valid_test_overlap,
    }


def run_validation(
    stage: str,
    config: SystemConfig,
    data_path: Path,
    out_dir: Path,
    val_metrics_name: str,
    batch: int,
    device: str | None,
    single_cls: bool,
    test_hashes_path: Path,
) -> dict[str, Any]:
    """Run YOLO/RT-DETR validation and save val_metrics JSON."""
    from ultralytics import RTDETR, YOLO

    model_path = Path(config.product_model)
    is_rtdetr = "rtdetr" in model_path.name.lower()
    model = RTDETR(str(model_path)) if is_rtdetr else YOLO(str(model_path))

    val_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "imgsz": config.imgsz,
        "batch": batch,
        "single_cls": single_cls,
        "project": str(out_dir / "val_runs"),
        "name": Path(val_metrics_name).stem,
        "exist_ok": True,
        "plots": True,
        "verbose": False,
    }
    if device is not None:
        val_kwargs["device"] = device

    val_result = model.val(**val_kwargs)
    metrics = _extract_metrics(val_result)

    data_yaml = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    names = data_yaml.get("names", ["cola"])
    if isinstance(names, dict):
        class_name = str(names.get(0, "cola"))
    elif isinstance(names, list) and names:
        class_name = str(names[0])
    else:
        class_name = "cola"

    leakage_check = _compute_leakage_check(data_yaml, data_path, test_hashes_path)

    # Try to preserve training hyperparams if a sibling stage_meta.json or train_metrics exists
    hyperparams: dict[str, Any] = {
        "imgsz": config.imgsz,
        "batch": batch,
        "conf_person": config.conf_person,
        "conf_product": config.conf_product,
        "single_cls": single_cls,
    }

    payload: dict[str, Any] = {
        "stage": stage,
        "arch": "rtdetr" if is_rtdetr else "yolo",
        "base_weights": "rtdetr-l.pt" if is_rtdetr else "yolo11l.pt",
        "exported_weights": str(config.product_model),
        "dataset": str(data_path),
        "class_name": class_name,
        "hyperparams": hyperparams,
        "metrics": metrics,
        "leakage_check": leakage_check,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / val_metrics_name
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _classify_outcome(expected: bool, predicted: bool) -> str:
    if expected and predicted:
        return "TP"
    if not expected and predicted:
        return "FP"
    if expected and not predicted:
        return "FN"
    return "TN"


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "scenarios" in raw:
        entries = raw["scenarios"]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError("manifest.json must be a list or an object with 'scenarios'.")
    if not isinstance(entries, list):
        raise ValueError("manifest entries must be a list.")
    return entries


def run_e2e_videos(
    stage: str,
    config_path: Path,
    base_raw_cfg: dict[str, Any],
    manifest_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Run ShopliftingPipeline frame-by-frame across all manifest videos and save e2e_summary.json."""
    entries = _load_manifest_entries(manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_records: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        raw_video = Path(str(entry["video"]))
        video_path = raw_video if raw_video.is_file() else (manifest_path.parent / raw_video)
        if not video_path.is_file():
            raise FileNotFoundError(f"Test video not found: {video_path}")

        video_id = str(entry.get("name") or video_path.stem or f"video_{idx + 1}")
        scenario_type = str(entry.get("scenario_type") or "unknown")
        expected_alarm = bool(entry["alarm"])

        merged_raw = _merge_video_overrides(base_raw_cfg, entry)
        video_config = _build_system_config(merged_raw)

        video_alarms_dir = out_dir / "alarms" / video_id
        if video_alarms_dir.exists():
            shutil.rmtree(video_alarms_dir)
        video_alarms_dir.mkdir(parents=True, exist_ok=True)

        out_video_path = out_dir / f"{video_id}.mp4"
        pipeline = ShopliftingPipeline(config=video_config, alarms_dir=video_alarms_dir)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open input video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or math.isnan(fps):
            fps = 30.0

        writer: cv2.VideoWriter | None = None
        input_frame_count = 0
        output_frame_count = 0

        frames_with_person = 0
        frames_with_product = 0
        product_confs: list[float] = []
        unique_track_ids: set[int] = set()
        states_seen_ordered: list[str] = []
        states_seen_set: set[str] = set()
        prev_states: dict[int, PersonState] = {}
        carrying_events = 0
        paid_events = 0
        alarm_count = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if writer is None:
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Failed to open VideoWriter for {out_video_path}")

                timestamp_sec = input_frame_count / fps
                result = pipeline.process_frame(frame, input_frame_count, timestamp_sec)
                writer.write(result.annotated_frame)

                input_frame_count += 1
                output_frame_count += 1

                if result.persons:
                    frames_with_person += 1
                    for p in result.persons:
                        unique_track_ids.add(p.track_id)

                if result.products:
                    frames_with_product += 1
                    for prod in result.products:
                        product_confs.append(float(prod.confidence))

                for tid, st in result.states.items():
                    st_val = st.value
                    if st_val not in states_seen_set:
                        states_seen_set.add(st_val)
                        states_seen_ordered.append(st_val)
                    prev = prev_states.get(tid)
                    if prev != st:
                        if st == PersonState.CARRYING:
                            carrying_events += 1
                        elif st == PersonState.PAID:
                            paid_events += 1
                    prev_states[tid] = st

                alarm_count += len(result.alarms)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if input_frame_count <= 0:
            raise RuntimeError(f"Decoded 0 frames from input video: {video_path}")
        if output_frame_count != input_frame_count:
            raise RuntimeError(
                f"Frame count mismatch for {video_id}: input={input_frame_count}, output={output_frame_count}"
            )

        # Verify output video is readable and non-empty
        verify_cap = cv2.VideoCapture(str(out_video_path))
        if not verify_cap.isOpened():
            raise RuntimeError(f"Output video is not readable: {out_video_path}")
        verify_count = int(verify_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        verify_cap.release()
        if verify_count <= 0 or not out_video_path.is_file() or out_video_path.stat().st_size == 0:
            raise RuntimeError(f"Output video verification failed: {out_video_path}")

        if not states_seen_ordered:
            states_seen_ordered = ["IDLE"]

        predicted_alarm = alarm_count > 0
        outcome = _classify_outcome(expected_alarm, predicted_alarm)
        mean_conf = float(sum(product_confs) / len(product_confs)) if product_confs else 0.0
        max_conf = float(max(product_confs)) if product_confs else 0.0

        video_records.append(
            {
                "name": video_id,
                "scenario_type": scenario_type,
                "expected_alarm": expected_alarm,
                "predicted_alarm": predicted_alarm,
                "outcome": outcome,
                "input_video": str(video_path),
                "output_video": str(out_video_path),
                "frame_count": input_frame_count,
                "output_frame_count": output_frame_count,
                "fps": round(fps, 3),
                "frames_with_person": frames_with_person,
                "frames_with_product": frames_with_product,
                "total_product_detections": len(product_confs),
                "mean_product_conf": round(mean_conf, 4),
                "max_product_conf": round(max_conf, 4),
                "unique_track_ids": len(unique_track_ids),
                "fsm_states_seen": states_seen_ordered,
                "carrying_events": carrying_events,
                "paid_events": paid_events,
                "alarm_count": alarm_count,
            }
        )

    tp = sum(1 for v in video_records if v["outcome"] == "TP")
    fp = sum(1 for v in video_records if v["outcome"] == "FP")
    fn = sum(1 for v in video_records if v["outcome"] == "FN")
    tn = sum(1 for v in video_records if v["outcome"] == "TN")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    summary: dict[str, Any] = {
        "stage": stage,
        "config_path": str(config_path),
        "product_weights": str(base_raw_cfg["product_model"]),
        "scenario_summary": {
            "total": len(video_records),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fpr": round(fpr, 4),
        },
        "videos": video_records,
    }

    summary_path = out_dir / "e2e_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run stage validation metrics and end-to-end pipeline evaluation on test videos."
    )
    parser.add_argument("--stage", required=True, type=str, help="Stage identifier (e.g., stage_0_baseline).")
    parser.add_argument("--config", required=True, type=str, help="Path to stage YAML configuration.")
    parser.add_argument("--data", required=True, type=str, help="Path to YOLO dataset YAML.")
    parser.add_argument("--out-dir", required=True, type=str, help="Output directory for this stage.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/test_videos/manifest.json",
        help='Path to test videos manifest.json (default: "data/test_videos/manifest.json").',
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Only run dataset validation and write val_metrics JSON (skip E2E test videos).",
    )
    parser.add_argument(
        "--val-metrics-name",
        type=str,
        default="val_metrics.json",
        help='Filename for validation metrics JSON inside --out-dir (default: "val_metrics.json").',
    )
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size (default: 4).")
    parser.add_argument("--device", type=str, default=None, help="Optional Ultralytics device override.")
    parser.add_argument(
        "--single-cls",
        action="store_true",
        help="Force single_cls=True during YOLO validation.",
    )
    parser.add_argument(
        "--test-hashes",
        type=str,
        default="data/test_videos/leakage_hashes.json",
        help='Path to test video leakage_hashes.json (default: "data/test_videos/leakage_hashes.json").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    test_hashes_path = Path(args.test_hashes)

    if not config_path.is_file():
        raise FileNotFoundError(f"Stage config not found: {config_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    config = _build_system_config(raw_cfg)

    val_payload = run_validation(
        stage=args.stage,
        config=config,
        data_path=data_path,
        out_dir=out_dir,
        val_metrics_name=args.val_metrics_name,
        batch=args.batch,
        device=args.device,
        single_cls=args.single_cls,
        test_hashes_path=test_hashes_path,
    )
    m = val_payload["metrics"]
    print(
        f"[{args.stage}] Val ({args.val_metrics_name}): "
        f"mAP50={m['mAP50']:.4f}, mAP50-95={m['mAP50-95']:.4f}, "
        f"Precision={m['Precision']:.4f}, Recall={m['Recall']:.4f} | "
        f"Leakage={val_payload['leakage_check']}"
    )

    if args.val_only:
        return 0

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    e2e_summary = run_e2e_videos(
        stage=args.stage,
        config_path=config_path,
        base_raw_cfg=raw_cfg,
        manifest_path=manifest_path,
        out_dir=out_dir,
    )
    ss = e2e_summary["scenario_summary"]
    print(
        f"[{args.stage}] E2E ({ss['total']} videos): "
        f"TP={ss['tp']}, FP={ss['fp']}, FN={ss['fn']}, TN={ss['tn']}, "
        f"Precision={ss['precision']:.2%}, Recall={ss['recall']:.2%}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
