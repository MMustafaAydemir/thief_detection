"""Shoplifting detection core package."""

from .detector import DetectorProtocol, SceneDetector
from .fsm import ShopliftingFSM
from .payment_detector import PaymentDetector
from .pipeline import FrameResult, ShopliftingPipeline
from .schemas import (
    AlarmEvent,
    BBox,
    Detection,
    FSMConfig,
    PaymentConfig,
    PersonState,
    SystemConfig,
    TrackedPerson,
)
from .utils import center_distance, compute_iou, point_in_polygon

__all__ = [
    "AlarmEvent",
    "BBox",
    "Detection",
    "DetectorProtocol",
    "FSMConfig",
    "FrameResult",
    "PaymentConfig",
    "PaymentDetector",
    "PersonState",
    "SceneDetector",
    "ShopliftingFSM",
    "ShopliftingPipeline",
    "SystemConfig",
    "TrackedPerson",
    "center_distance",
    "compute_iou",
    "point_in_polygon",
]
