"""Single-class (hedef_urun) product detector training script using Ultralytics YOLO or RT-DETR."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

DEFAULT_WEIGHTS: dict[str, str] = {
    "yolo": "yolo11l.pt",
    "rtdetr": "rtdetr-l.pt",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a high-accuracy single-class (hedef_urun) product detector "
            "using Ultralytics YOLO11 or RT-DETR with occlusion-aware augmentations."
        )
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to YOLO-format dataset YAML (e.g., data/dataset/data.yaml).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=("yolo", "rtdetr"),
        default="yolo",
        help='Model architecture: "yolo" (yolo11l.pt) or "rtdetr" (rtdetr-l.pt). Default: "yolo".',
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional pretrained checkpoint path overriding the architecture default.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs (default: 100).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="Training image resolution (default: 1024 for small/occluded products).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Batch size (default: 4, VRAM-friendly at 1024px).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs (default: 20).",
    )
    parser.add_argument(
        "--erasing",
        type=float,
        default=0.25,
        help="Random erasing probability to simulate hand occlusion (default: 0.25).",
    )
    parser.add_argument(
        "--hsv-v",
        type=float,
        default=0.4,
        help="HSV value (brightness) augmentation gain (default: 0.4).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Image scale augmentation gain (default: 0.5).",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable Automatic Mixed Precision (AMP is enabled by default).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Compute device (e.g., "0", "cpu"). Defaults to Ultralytics auto-selection.',
    )
    parser.add_argument(
        "--project",
        type=str,
        default="outputs/train",
        help='Ultralytics training output directory (default: "outputs/train").',
    )
    parser.add_argument(
        "--name",
        type=str,
        default="product_detector",
        help='Run name under --project (default: "product_detector").',
    )
    parser.add_argument(
        "--export-weights",
        type=str,
        default="weights/product_best.pt",
        help='Destination path for best trained weights (default: "weights/product_best.pt").',
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default="outputs/train_metrics.json",
        help='Destination JSON path for validation metrics (default: "outputs/train_metrics.json").',
    )
    return parser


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


def train(args: argparse.Namespace) -> dict[str, Any]:
    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    from ultralytics import RTDETR, YOLO

    weights_name = args.weights or DEFAULT_WEIGHTS[args.arch]
    model = RTDETR(weights_name) if args.arch == "rtdetr" else YOLO(weights_name)

    train_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "amp": not args.no_amp,
        "patience": args.patience,
        "erasing": args.erasing,
        "hsv_v": args.hsv_v,
        "scale": args.scale,
        "single_cls": True,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    train_results = model.train(**train_kwargs)

    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", Path(args.project) / args.name))
    best_src = save_dir / "weights" / "best.pt"
    if not best_src.is_file():
        best_src = save_dir / "weights" / "last.pt"
    if not best_src.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found under {save_dir / 'weights'}")

    export_dst = Path(args.export_weights)
    export_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, export_dst)

    # Run validation on the exported best checkpoint for clean final metrics
    best_model = RTDETR(str(export_dst)) if args.arch == "rtdetr" else YOLO(str(export_dst))
    val_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "single_cls": True,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device
    val_results = best_model.val(**val_kwargs)
    metrics = _extract_metrics(val_results if val_results is not None else train_results)

    summary = {
        "arch": args.arch,
        "base_weights": weights_name,
        "exported_weights": str(export_dst),
        "dataset": str(data_path),
        "class_name": "hedef_urun",
        "hyperparams": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "amp": not args.no_amp,
            "patience": args.patience,
            "erasing": args.erasing,
            "hsv_v": args.hsv_v,
            "scale": args.scale,
        },
        "metrics": metrics,
    }

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    summary = train(args)
    m = summary["metrics"]
    print(
        f"Training complete ({summary['arch']}). Best weights -> {summary['exported_weights']}\n"
        f"Validation metrics: mAP50={m['mAP50']:.4f}, mAP50-95={m['mAP50-95']:.4f}, "
        f"Precision={m['Precision']:.4f}, Recall={m['Recall']:.4f}\n"
        f"Saved metrics JSON -> {args.metrics_out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
