"""Stage-wise YOLO/RT-DETR training script with deterministic CUDA OOM fallback.

Supports reproducible stage checkpoints (`weights/stage_<k>_<tag>.pt`),
occlusion-aware retail augmentations, cosine LR scheduling, and automatic
CUDA OOM recovery (`torch.cuda.empty_cache()` -> `batch=2, workers=2, nbs=64`).
Never triggers runtime `pip install`.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a stage-wise single-class cola detector.")
    parser.add_argument("--stage", required=True, type=str, help="Stage identifier (e.g., stage_1_clean_single_cls).")
    parser.add_argument("--data", required=True, type=str, help="Path to dataset YAML (e.g., data/dataset_clean/data.yaml).")
    parser.add_argument("--weights", type=str, default="yolo11l.pt", help="Base checkpoint path (default: yolo11l.pt).")
    parser.add_argument("--epochs", type=int, default=90, help="Max epochs (default: 90).")
    parser.add_argument("--imgsz", type=int, default=1024, help="Training image size (default: 1024).")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4).")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4).")
    parser.add_argument("--nbs", type=int, default=64, help="Nominal batch size for gradient accumulation (default: 64).")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (default: 20).")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate (default: 0.01).")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction (default: 0.01).")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer (auto, SGD, AdamW). Default: auto.")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation prob (default: 1.0).")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Epochs before end to disable mosaic (default: 15).")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp augmentation prob (default: 0.0).")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="Copy-paste augmentation prob (default: 0.0).")
    parser.add_argument("--erasing", type=float, default=0.25, help="Random erasing prob (default: 0.25).")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV-V gain (default: 0.4).")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV-S gain (default: 0.7).")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale gain (default: 0.5).")
    parser.add_argument("--degrees", type=float, default=10.0, help="Rotation degrees (default: 10.0).")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip prob (default: 0.5).")
    parser.add_argument("--freeze", type=int, default=None, help="Freeze first N layers (default: None).")
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup epochs (default: 3.0).")
    parser.add_argument("--cls", type=float, default=0.5, help="Classification loss gain (default: 0.5).")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. '0').")
    parser.add_argument("--project", type=str, default="runs/detect", help="Ultralytics project dir.")
    parser.add_argument("--name", type=str, default=None, help="Run name (defaults to --stage).")
    parser.add_argument("--export-weights", required=True, type=str, help="Destination weights path (e.g. weights/stage_1_clean_single_cls.pt).")
    parser.add_argument("--metric-select", choices=["fitness", "map50"], default="fitness", help="Checkpoint selection metric (default: fitness).")
    parser.add_argument("--meta-out", type=str, default=None, help="Optional JSON metadata output path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def train_stage(args: argparse.Namespace) -> dict[str, Any]:
    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    # Enforce frozen valid & anti-leakage if dataset_clean is used
    freeze_manifest = data_path.parent / "valid_freeze_manifest.json"
    if freeze_manifest.is_file():
        from scripts.curate_and_expand_dataset import TEST_HASHES_PATH, verify_valid_frozen, verify_zero_leakage

        verify_valid_frozen(data_path.parent)
        leakage = verify_zero_leakage(data_path.parent, TEST_HASHES_PATH)
        print(f"[{args.stage}] Pre-train hygiene OK: leakage={leakage}")

    from ultralytics import RTDETR, YOLO

    is_rtdetr = "rtdetr" in Path(args.weights).name.lower()
    run_name = args.name or args.stage

    def _run_train(batch_val: int, workers_val: int, nbs_val: int) -> Path:
        model = RTDETR(args.weights) if is_rtdetr else YOLO(args.weights)
        train_kwargs: dict[str, Any] = {
            "data": str(data_path),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": batch_val,
            "workers": workers_val,
            "nbs": nbs_val,
            "amp": True,
            "cos_lr": True,
            "patience": args.patience,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "optimizer": args.optimizer,
            "mosaic": args.mosaic,
            "close_mosaic": args.close_mosaic,
            "mixup": args.mixup,
            "copy_paste": args.copy_paste,
            "erasing": args.erasing,
            "hsv_v": args.hsv_v,
            "hsv_s": args.hsv_s,
            "scale": args.scale,
            "degrees": args.degrees,
            "fliplr": args.fliplr,
            "freeze": args.freeze,
            "warmup_epochs": args.warmup_epochs,
            "cls": args.cls,
            "single_cls": True,
            "seed": args.seed,
            "project": str(Path(args.project).resolve()),
            "name": run_name,
            "exist_ok": True,
        }
        if args.device is not None:
            train_kwargs["device"] = args.device
        if args.freeze is not None:
            train_kwargs["freeze"] = args.freeze

        best_map50_state = {"val": -1.0, "path": None}
        if args.metric_select == "map50":
            def _on_model_save(trainer):
                m50 = float(getattr(trainer, "metrics", {}).get("metrics/mAP50(B)", -1.0))
                last_pt = Path(getattr(trainer, "last", Path(trainer.wdir) / "last.pt"))
                if m50 > best_map50_state["val"] and last_pt.is_file():
                    best_map50_state["val"] = m50
                    dst_m50 = last_pt.parent / "best_map50.pt"
                    shutil.copy2(last_pt, dst_m50)
                    best_map50_state["path"] = dst_m50
                    print(f"[{args.stage}] New best mAP50={m50:.4f} saved -> {dst_m50.name}")

            model.add_callback("on_model_save", _on_model_save)

        model.train(**train_kwargs)
        save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", Path(args.project) / run_name))
        if args.metric_select == "map50" and best_map50_state["path"] is not None and Path(best_map50_state["path"]).is_file():
            return Path(best_map50_state["path"])
        best_src = save_dir / "weights" / "best.pt"
        if not best_src.is_file():
            best_src = save_dir / "weights" / "last.pt"
        if not best_src.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found under {save_dir / 'weights'}")
        return best_src

    used_batch = args.batch
    used_workers = args.workers
    used_nbs = args.nbs
    oom_fallback_triggered = False

    try:
        best_src = _run_train(used_batch, used_workers, used_nbs)
    except RuntimeError as exc:
        if not _is_oom_error(exc):
            raise
        print(f"[{args.stage}] CUDA OOM detected at batch={used_batch}. Clearing cache and falling back to batch=2, workers=2, nbs=64...")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        oom_fallback_triggered = True
        used_batch = 2
        used_workers = 2
        used_nbs = 64
        best_src = _run_train(used_batch, used_workers, used_nbs)

    export_dst = Path(args.export_weights)
    export_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, export_dst)

    meta = {
        "stage": args.stage,
        "arch": "rtdetr" if is_rtdetr else "yolo",
        "base_weights": args.weights,
        "exported_weights": str(export_dst),
        "source_checkpoint": str(best_src),
        "dataset": str(data_path),
        "oom_fallback_triggered": oom_fallback_triggered,
        "hyperparams": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": used_batch,
            "workers": used_workers,
            "nbs": used_nbs,
            "amp": True,
            "cos_lr": True,
            "patience": args.patience,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "optimizer": args.optimizer,
            "mosaic": args.mosaic,
            "close_mosaic": args.close_mosaic,
            "mixup": args.mixup,
            "copy_paste": args.copy_paste,
            "erasing": args.erasing,
            "hsv_v": args.hsv_v,
            "hsv_s": args.hsv_s,
            "scale": args.scale,
            "degrees": args.degrees,
            "fliplr": args.fliplr,
            "freeze": args.freeze,
            "warmup_epochs": args.warmup_epochs,
            "cls": args.cls,
            "single_cls": True,
        },
    }
    if args.meta_out:
        mp = Path(args.meta_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return meta


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    meta = train_stage(args)
    print(f"[{args.stage}] Training complete -> {meta['exported_weights']} (oom_fallback={meta['oom_fallback_triggered']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
