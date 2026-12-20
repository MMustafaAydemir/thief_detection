"""Object detection and multi-object tracking wrapper (dev_coco and dual_custom modes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .schemas import BBox, Detection, SystemConfig, TrackedPerson


class DetectorProtocol(Protocol):
    """Protocol implemented by SceneDetector and mock detectors for testing."""

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[TrackedPerson], list[Detection]]:
        """Detect/track persons and detect target products in a single BGR frame."""
        ...


def _load_product_model(model_path: str) -> Any:
    """Load an Ultralytics YOLO or RT-DETR model based on the weights filename."""
    from ultralytics import RTDETR, YOLO

    if "rtdetr" in Path(model_path).name.lower():
        return RTDETR(model_path)
    return YOLO(model_path)


def _class_name_for(names: Any, cls_id: int, default: str) -> str:
    """Resolve a class ID to its string name from Ultralytics result.names."""
    if isinstance(names, dict):
        return str(names.get(cls_id, default))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return default


class SceneDetector:
    """Unified person tracker and product detector supporting dev_coco and dual_custom modes."""

    def __init__(self, config: SystemConfig) -> None:
        from ultralytics import YOLO

        self._config = config
        self._mode = config.model_mode
        self._imgsz = config.imgsz
        self._conf_person = config.conf_person
        self._conf_product = config.conf_product
        self._standin_class = config.dev_standin_class.strip().lower()

        self._person_model = YOLO(config.person_model)
        self._product_model: Any = None
        if self._mode == "dual_custom":
            self._product_model = _load_product_model(config.product_model)

    def _parse_dev_coco(
        self,
        result: Any,
    ) -> tuple[list[TrackedPerson], list[Detection]]:
        persons: list[TrackedPerson] = []
        products: list[Detection] = []

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return persons, products

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        id_list = (
            boxes.id.int().cpu().tolist()
            if boxes.id is not None
            else [None] * len(xyxy_list)
        )
        names = getattr(result, "names", {})

        for coords, conf, cls_raw, tid in zip(xyxy_list, conf_list, cls_list, id_list):
            cls_id = int(cls_raw)
            cls_name = _class_name_for(names, cls_id, str(cls_id))
            cls_lower = cls_name.lower()
            confidence = float(conf)
            bbox = BBox(
                x1=float(coords[0]),
                y1=float(coords[1]),
                x2=float(coords[2]),
                y2=float(coords[3]),
            )

            if cls_lower == "person":
                if confidence >= self._conf_person and tid is not None:
                    persons.append(
                        TrackedPerson(
                            track_id=int(tid),
                            bbox=bbox,
                            confidence=confidence,
                        )
                    )
            elif cls_lower == self._standin_class:
                if confidence >= self._conf_product:
                    products.append(
                        Detection(
                            bbox=bbox,
                            confidence=confidence,
                            class_name=cls_name,
                        )
                    )

        return persons, products

    def _parse_tracked_persons(self, result: Any) -> list[TrackedPerson]:
        persons: list[TrackedPerson] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return persons

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.int().cpu().tolist()

        for coords, conf, tid in zip(xyxy_list, conf_list, id_list):
            confidence = float(conf)
            if confidence < self._conf_person:
                continue
            persons.append(
                TrackedPerson(
                    track_id=int(tid),
                    bbox=BBox(
                        x1=float(coords[0]),
                        y1=float(coords[1]),
                        x2=float(coords[2]),
                        y2=float(coords[3]),
                    ),
                    confidence=confidence,
                )
            )
        return persons

    def _parse_custom_products(self, result: Any) -> list[Detection]:
        products: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return products

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        names = getattr(result, "names", {})

        for coords, conf, cls_raw in zip(xyxy_list, conf_list, cls_list):
            confidence = float(conf)
            if confidence < self._conf_product:
                continue
            cls_id = int(cls_raw)
            cls_name = _class_name_for(names, cls_id, "hedef_urun")
            products.append(
                Detection(
                    bbox=BBox(
                        x1=float(coords[0]),
                        y1=float(coords[1]),
                        x2=float(coords[2]),
                        y2=float(coords[3]),
                    ),
                    confidence=confidence,
                    class_name=cls_name,
                )
            )
        return products

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[TrackedPerson], list[Detection]]:
        """Run detection and ByteTrack tracking on a single BGR frame."""
        if self._mode == "dev_coco":
            min_conf = min(self._conf_person, self._conf_product)
            results = self._person_model.track(
                frame_bgr,
                persist=True,
                tracker="bytetrack.yaml",
                imgsz=self._imgsz,
                conf=min_conf,
                verbose=False,
            )
            if not results:
                return [], []
            return self._parse_dev_coco(results[0])

        # dual_custom mode: dedicated person tracker (COCO class 0) + custom product model
        person_results = self._person_model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            imgsz=self._imgsz,
            conf=self._conf_person,
            verbose=False,
        )
        persons = (
            self._parse_tracked_persons(person_results[0]) if person_results else []
        )

        product_results = self._product_model.predict(
            frame_bgr,
            imgsz=self._imgsz,
            conf=self._conf_product,
            verbose=False,
        )
        products = (
            self._parse_custom_products(product_results[0]) if product_results else []
        )
        return persons, products
