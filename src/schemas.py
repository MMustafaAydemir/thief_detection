"""Core data contracts (schemas) and configuration loader for shoplifting detection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

VALID_MODEL_MODES = ("dev_coco", "dual_custom")
REQUIRED_ROIS = ("RAF_ROI", "KASA_MUSTERI_ROI", "KASA_EKRAN_ROI", "CIKIS_ROI")


class PersonState(Enum):
    """Finite-state machine states for a tracked person."""

    IDLE = "IDLE"
    CARRYING = "CARRYING"
    PAID = "PAID"
    ALARM = "ALARM"


@dataclass(frozen=True)
class BBox:
    """Axis-aligned 2D bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid BBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2}). "
                "Expected x2 >= x1 and y2 >= y1."
            )

    @property
    def center(self) -> tuple[float, float]:
        """Return the (cx, cy) geometric center of the bounding box."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Return the (cx, y2) bottom-center point (useful for foot-position ROI checks)."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def area(self) -> float:
        """Return the area of the bounding box in square pixels."""
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class Detection:
    """Single object detection result."""

    bbox: BBox
    confidence: float
    class_name: str

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")


@dataclass(frozen=True)
class TrackedPerson:
    """Person detection associated with a persistent tracker ID."""

    track_id: int
    bbox: BBox
    confidence: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")


@dataclass(frozen=True)
class AlarmEvent:
    """Alarm event emitted when a shoplifting condition is triggered."""

    track_id: int
    frame_index: int
    timestamp_sec: float
    reason: str
    person_bbox: BBox

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(f"frame_index must be >= 0, got {self.frame_index}")
        if self.timestamp_sec < 0.0:
            raise ValueError(f"timestamp_sec must be >= 0.0, got {self.timestamp_sec}")
        if not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True)
class FSMConfig:
    """Finite-state machine thresholds and rules."""

    pickup_iou_threshold: float
    pickup_margin_px: int
    require_shelf_roi: bool
    stationary_frames: int
    stationary_max_drift_px: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.pickup_iou_threshold <= 1.0):
            raise ValueError(
                f"fsm.pickup_iou_threshold must be in [0.0, 1.0], got {self.pickup_iou_threshold}"
            )
        if self.pickup_margin_px < 0:
            raise ValueError(
                f"fsm.pickup_margin_px must be >= 0, got {self.pickup_margin_px}"
            )
        if not isinstance(self.require_shelf_roi, bool):
            raise ValueError(
                f"fsm.require_shelf_roi must be a bool, got {type(self.require_shelf_roi).__name__}"
            )
        if self.stationary_frames < 1:
            raise ValueError(
                f"fsm.stationary_frames must be >= 1, got {self.stationary_frames}"
            )
        if self.stationary_max_drift_px < 0.0:
            raise ValueError(
                f"fsm.stationary_max_drift_px must be >= 0.0, got {self.stationary_max_drift_px}"
            )


@dataclass(frozen=True)
class PaymentConfig:
    """POS screen green-signal payment verification thresholds."""

    hsv_lower: tuple[int, int, int]
    hsv_upper: tuple[int, int, int]
    green_ratio_threshold: float
    consecutive_frames: int

    def __post_init__(self) -> None:
        hsv_limits = (179, 255, 255)
        for name, values in (("hsv_lower", self.hsv_lower), ("hsv_upper", self.hsv_upper)):
            if len(values) != 3:
                raise ValueError(f"payment.{name} must have exactly 3 values, got {values}")
            for ch, (val, upper_lim) in enumerate(zip(values, hsv_limits)):
                if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= upper_lim):
                    raise ValueError(
                        f"payment.{name}[{ch}] must be an int in [0, {upper_lim}], got {val}"
                    )
        for ch, (lo, hi) in enumerate(zip(self.hsv_lower, self.hsv_upper)):
            if lo > hi:
                raise ValueError(
                    f"payment.hsv_lower[{ch}] ({lo}) cannot exceed payment.hsv_upper[{ch}] ({hi})"
                )
        if not (0.0 <= self.green_ratio_threshold <= 1.0):
            raise ValueError(
                f"payment.green_ratio_threshold must be in [0.0, 1.0], got {self.green_ratio_threshold}"
            )
        if self.consecutive_frames < 1:
            raise ValueError(
                f"payment.consecutive_frames must be >= 1, got {self.consecutive_frames}"
            )


@dataclass(frozen=True)
class SystemConfig:
    """Validated top-level application configuration loaded from YAML."""

    model_mode: str
    person_model: str
    product_model: str
    dev_standin_class: str
    imgsz: int
    conf_person: float
    conf_product: float
    rois: dict[str, list[tuple[float, float]]]
    fsm: FSMConfig
    payment: PaymentConfig

    def __post_init__(self) -> None:
        if self.model_mode not in VALID_MODEL_MODES:
            raise ValueError(
                f"model_mode must be one of {VALID_MODEL_MODES}, got {self.model_mode!r}"
            )
        if not self.person_model.strip():
            raise ValueError("person_model must be a non-empty string")
        if not self.product_model.strip():
            raise ValueError("product_model must be a non-empty string")
        if not self.dev_standin_class.strip():
            raise ValueError("dev_standin_class must be a non-empty string")
        if self.imgsz <= 0:
            raise ValueError(f"imgsz must be > 0, got {self.imgsz}")
        if not (0.0 <= self.conf_person <= 1.0):
            raise ValueError(f"conf_person must be in [0.0, 1.0], got {self.conf_person}")
        if not (0.0 <= self.conf_product <= 1.0):
            raise ValueError(f"conf_product must be in [0.0, 1.0], got {self.conf_product}")

        missing_rois = [name for name in REQUIRED_ROIS if name not in self.rois]
        if missing_rois:
            raise ValueError(f"Missing required ROIs in config: {missing_rois}")

        for roi_name, polygon in self.rois.items():
            if len(polygon) < 3:
                raise ValueError(
                    f"ROI {roi_name!r} must have at least 3 vertices, got {len(polygon)}"
                )
            for idx, pt in enumerate(polygon):
                if len(pt) != 2:
                    raise ValueError(
                        f"ROI {roi_name!r} vertex {idx} must be a 2D (x, y) point, got {pt}"
                    )

    @classmethod
    def from_yaml(cls, config_path: str | Path = "configs/config.yaml") -> SystemConfig:
        """Load and validate a SystemConfig from a YAML file."""
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with path.open("r", encoding="utf-8") as f:
            raw: Any = yaml.safe_load(f)

        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")

        required_top_keys = (
            "model_mode",
            "person_model",
            "product_model",
            "dev_standin_class",
            "imgsz",
            "conf_person",
            "conf_product",
            "rois",
            "fsm",
            "payment",
        )
        missing_keys = [k for k in required_top_keys if k not in raw]
        if missing_keys:
            raise ValueError(f"Missing required config keys: {missing_keys}")

        raw_rois = raw["rois"]
        if not isinstance(raw_rois, dict):
            raise ValueError("Config key 'rois' must be a mapping")
        rois: dict[str, list[tuple[float, float]]] = {}
        for name, pts in raw_rois.items():
            if not isinstance(pts, list):
                raise ValueError(f"ROI {name!r} must be a list of [x, y] points")
            parsed_pts: list[tuple[float, float]] = []
            for pt in pts:
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ValueError(f"Invalid point {pt!r} in ROI {name!r}")
                parsed_pts.append((float(pt[0]), float(pt[1])))
            rois[str(name)] = parsed_pts

        raw_fsm = raw["fsm"]
        if not isinstance(raw_fsm, dict):
            raise ValueError("Config key 'fsm' must be a mapping")
        fsm = FSMConfig(
            pickup_iou_threshold=float(raw_fsm["pickup_iou_threshold"]),
            pickup_margin_px=int(raw_fsm["pickup_margin_px"]),
            require_shelf_roi=raw_fsm["require_shelf_roi"],
            stationary_frames=int(raw_fsm["stationary_frames"]),
            stationary_max_drift_px=float(raw_fsm["stationary_max_drift_px"]),
        )

        raw_payment = raw["payment"]
        if not isinstance(raw_payment, dict):
            raise ValueError("Config key 'payment' must be a mapping")
        hsv_lower = raw_payment["hsv_lower"]
        hsv_upper = raw_payment["hsv_upper"]
        if not isinstance(hsv_lower, (list, tuple)) or not isinstance(hsv_upper, (list, tuple)):
            raise ValueError("payment.hsv_lower and payment.hsv_upper must be lists of 3 ints")
        payment = PaymentConfig(
            hsv_lower=tuple(hsv_lower),  # type: ignore[arg-type]
            hsv_upper=tuple(hsv_upper),  # type: ignore[arg-type]
            green_ratio_threshold=float(raw_payment["green_ratio_threshold"]),
            consecutive_frames=int(raw_payment["consecutive_frames"]),
        )

        return cls(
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
