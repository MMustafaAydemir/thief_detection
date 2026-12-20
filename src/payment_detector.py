"""POS screen green-signal payment verification detector."""

from __future__ import annotations

import cv2
import numpy as np

from .schemas import SystemConfig

_MaskCacheEntry = tuple[int, int, int, int, np.ndarray, int]


class PaymentDetector:
    """Detect payment confirmation from sustained green signal inside KASA_EKRAN_ROI."""

    def __init__(self, config: SystemConfig) -> None:
        self._config = config
        self._hsv_lower = np.array(config.payment.hsv_lower, dtype=np.uint8)
        self._hsv_upper = np.array(config.payment.hsv_upper, dtype=np.uint8)
        self._green_ratio_threshold = config.payment.green_ratio_threshold
        self._consecutive_frames = config.payment.consecutive_frames
        self._roi_polygon = np.round(
            np.asarray(config.rois["KASA_EKRAN_ROI"], dtype=np.float64)
        ).astype(np.int32)
        self._morph_kernel = np.ones((3, 3), dtype=np.uint8)
        self._streak = 0
        self._mask_cache: dict[tuple[int, int], _MaskCacheEntry] = {}

    @property
    def streak(self) -> int:
        """Current count of consecutive frames meeting the green ratio threshold."""
        return self._streak

    def reset(self) -> None:
        """Reset the consecutive green-frame streak counter."""
        self._streak = 0

    def _get_roi_mask(self, frame_shape: tuple[int, int]) -> _MaskCacheEntry:
        """Build and cache the cropped polygon mask for KASA_EKRAN_ROI for a frame (H, W)."""
        cached = self._mask_cache.get(frame_shape)
        if cached is not None:
            return cached

        height, width = frame_shape
        if height <= 0 or width <= 0:
            entry: _MaskCacheEntry = (0, 0, 0, 0, np.empty((0, 0), dtype=np.uint8), 0)
            self._mask_cache[frame_shape] = entry
            return entry

        x_min = max(0, int(self._roi_polygon[:, 0].min()))
        y_min = max(0, int(self._roi_polygon[:, 1].min()))
        x_max = min(width, int(self._roi_polygon[:, 0].max()) + 1)
        y_max = min(height, int(self._roi_polygon[:, 1].max()) + 1)

        if x_min >= x_max or y_min >= y_max:
            entry = (0, 0, 0, 0, np.empty((0, 0), dtype=np.uint8), 0)
            self._mask_cache[frame_shape] = entry
            return entry

        roi_mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.uint8)
        shifted_polygon = self._roi_polygon - np.array([x_min, y_min], dtype=np.int32)
        cv2.fillPoly(roi_mask, [shifted_polygon], 255)
        total_roi_pixels = int(np.count_nonzero(roi_mask))

        entry = (x_min, y_min, x_max, y_max, roi_mask, total_roi_pixels)
        self._mask_cache[frame_shape] = entry
        return entry

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, float, int]:
        """Process a BGR frame and return (confirmed, green_ratio, streak)."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel BGR frame (H, W, 3), got shape {frame_bgr.shape}"
            )

        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2, roi_mask, total_roi_pixels = self._get_roi_mask((height, width))
        if total_roi_pixels == 0:
            self._streak = 0
            return (False, 0.0, 0)

        roi_bgr = frame_bgr[y1:y2, x1:x2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        green_mask = cv2.inRange(roi_hsv, self._hsv_lower, self._hsv_upper)
        green_mask = cv2.bitwise_and(green_mask, roi_mask)
        green_mask = cv2.morphologyEx(
            green_mask,
            cv2.MORPH_OPEN,
            self._morph_kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        green_mask = cv2.bitwise_and(green_mask, roi_mask)

        green_pixels_in_roi = int(np.count_nonzero(green_mask))
        green_ratio = green_pixels_in_roi / total_roi_pixels

        if green_ratio >= self._green_ratio_threshold:
            self._streak += 1
        else:
            self._streak = 0

        confirmed = self._streak >= self._consecutive_frames
        return (confirmed, float(green_ratio), self._streak)
