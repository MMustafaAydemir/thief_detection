"""Unit tests for POS screen green-signal PaymentDetector."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.payment_detector import PaymentDetector
from src.schemas import FSMConfig, PaymentConfig, SystemConfig

FRAME_H = 720
FRAME_W = 1280
GREEN_BGR = (0, 255, 0)


def _make_config(
    *,
    kasa_ekran_roi: list[tuple[float, float]] | None = None,
    green_ratio_threshold: float = 0.15,
    consecutive_frames: int = 10,
) -> SystemConfig:
    """Create a deterministic SystemConfig matching configs/config.yaml defaults."""
    ekran_roi = kasa_ekran_roi or [
        (860.0, 300.0),
        (1050.0, 300.0),
        (1050.0, 480.0),
        (860.0, 480.0),
    ]
    return SystemConfig(
        model_mode="dev_coco",
        person_model="yolo11m.pt",
        product_model="yolo11l.pt",
        dev_standin_class="bottle",
        imgsz=1024,
        conf_person=0.45,
        conf_product=0.40,
        rois={
            "RAF_ROI": [(100.0, 150.0), (450.0, 150.0), (450.0, 600.0), (100.0, 600.0)],
            "KASA_MUSTERI_ROI": [
                (550.0, 350.0),
                (850.0, 350.0),
                (850.0, 700.0),
                (550.0, 700.0),
            ],
            "KASA_EKRAN_ROI": ekran_roi,
            "CIKIS_ROI": [
                (1100.0, 200.0),
                (1280.0, 200.0),
                (1280.0, 720.0),
                (1100.0, 720.0),
            ],
        },
        fsm=FSMConfig(
            pickup_iou_threshold=0.02,
            pickup_margin_px=25,
            require_shelf_roi=True,
            stationary_frames=18,
            stationary_max_drift_px=15.0,
        ),
        payment=PaymentConfig(
            hsv_lower=(35, 80, 80),
            hsv_upper=(85, 255, 255),
            green_ratio_threshold=green_ratio_threshold,
            consecutive_frames=consecutive_frames,
        ),
    )


def _blank_frame(height: int = FRAME_H, width: int = FRAME_W) -> np.ndarray:
    """Return an all-black BGR frame."""
    return np.zeros((height, width, 3), dtype=np.uint8)


def _fill_roi(
    frame: np.ndarray,
    polygon: list[tuple[float, float]],
    color_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Fill a polygon region on a copy of the frame with a solid BGR color."""
    out = frame.copy()
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(out, [pts], color_bgr)
    return out


@pytest.fixture
def config() -> SystemConfig:
    return _make_config()


def test_black_screen_no_green(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    black = _blank_frame()

    for _ in range(5):
        confirmed, green_ratio, streak = detector.update(black)
        assert confirmed is False
        assert green_ratio == 0.0
        assert streak == 0


def test_short_three_frame_green_flash_resets_when_gone(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    black = _blank_frame()
    green_roi_frame = _fill_roi(black, config.rois["KASA_EKRAN_ROI"], GREEN_BGR)

    for expected_streak in range(1, 4):
        confirmed, green_ratio, streak = detector.update(green_roi_frame)
        assert confirmed is False
        assert green_ratio == pytest.approx(1.0)
        assert streak == expected_streak

    # Green disappears -> streak must immediately reset to 0.
    confirmed, green_ratio, streak = detector.update(black)
    assert confirmed is False
    assert green_ratio == 0.0
    assert streak == 0


def test_consecutive_green_frames_confirms_at_threshold(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    green_roi_frame = _fill_roi(_blank_frame(), config.rois["KASA_EKRAN_ROI"], GREEN_BGR)
    required = config.payment.consecutive_frames

    for frame_idx in range(1, required + 4):
        confirmed, green_ratio, streak = detector.update(green_roi_frame)
        assert green_ratio == pytest.approx(1.0)
        assert streak == frame_idx
        if frame_idx < required:
            assert confirmed is False
        else:
            assert confirmed is True


def test_isolated_single_green_pixels_filtered_by_morphology(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    noisy = _blank_frame()

    # Place isolated 1x1 green pixels on every even (y, x) inside KASA_EKRAN_ROI.
    # Unfiltered this would be ~25% of the ROI (> 0.15 threshold), but morphological
    # opening must eliminate all isolated single-pixel noise.
    noisy[300:481:2, 860:1051:2] = GREEN_BGR

    for _ in range(config.payment.consecutive_frames + 2):
        confirmed, green_ratio, streak = detector.update(noisy)
        assert confirmed is False
        assert green_ratio == 0.0
        assert streak == 0


def test_green_outside_roi_only_ignored(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    # Entire frame is bright green EXCEPT KASA_EKRAN_ROI which is black.
    frame = np.full((FRAME_H, FRAME_W, 3), GREEN_BGR, dtype=np.uint8)
    frame = _fill_roi(frame, config.rois["KASA_EKRAN_ROI"], (0, 0, 0))

    for _ in range(config.payment.consecutive_frames + 2):
        confirmed, green_ratio, streak = detector.update(frame)
        assert confirmed is False
        assert green_ratio == 0.0
        assert streak == 0


def test_reset_clears_streak(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    green_roi_frame = _fill_roi(_blank_frame(), config.rois["KASA_EKRAN_ROI"], GREEN_BGR)

    for _ in range(config.payment.consecutive_frames):
        confirmed, _, _ = detector.update(green_roi_frame)
    assert confirmed is True
    assert detector.streak == config.payment.consecutive_frames

    detector.reset()
    assert detector.streak == 0

    confirmed, _, streak = detector.update(green_roi_frame)
    assert confirmed is False
    assert streak == 1


def test_zero_pixel_roi_handled_safely(config: SystemConfig) -> None:
    detector = PaymentDetector(config)
    # Frame smaller than KASA_EKRAN_ROI coordinates (860..1050, 300..480) -> 0 ROI pixels.
    small_green_frame = np.full((200, 200, 3), GREEN_BGR, dtype=np.uint8)

    confirmed, green_ratio, streak = detector.update(small_green_frame)
    assert confirmed is False
    assert green_ratio == 0.0
    assert streak == 0


def test_non_rectangular_polygon_roi() -> None:
    triangle_roi = [(100.0, 100.0), (200.0, 100.0), (150.0, 200.0)]
    cfg = _make_config(kasa_ekran_roi=triangle_roi, consecutive_frames=3)
    detector = PaymentDetector(cfg)

    frame = _fill_roi(_blank_frame(300, 300), triangle_roi, GREEN_BGR)
    for idx in range(1, 4):
        confirmed, green_ratio, streak = detector.update(frame)
        assert 0.9 <= green_ratio <= 1.0
        assert streak == idx
        assert confirmed is (idx >= 3)
