"""Unit tests for the deterministic ShopliftingFSM decision engine."""

from __future__ import annotations

import pytest

from src.fsm import ShopliftingFSM
from src.schemas import (
    BBox,
    Detection,
    FSMConfig,
    PaymentConfig,
    PersonState,
    SystemConfig,
    TrackedPerson,
)


@pytest.fixture
def config() -> SystemConfig:
    """Create a deterministic SystemConfig matching configs/config.yaml defaults."""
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
            "KASA_EKRAN_ROI": [
                (860.0, 300.0),
                (1050.0, 300.0),
                (1050.0, 480.0),
                (860.0, 480.0),
            ],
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
            green_ratio_threshold=0.15,
            consecutive_frames=10,
        ),
    )


def _person_at_shelf(track_id: int = 1) -> TrackedPerson:
    return TrackedPerson(
        track_id=track_id,
        bbox=BBox(200.0, 200.0, 320.0, 520.0),
        confidence=0.92,
    )


def _product_at_shelf() -> Detection:
    return Detection(
        bbox=BBox(250.0, 300.0, 290.0, 380.0),
        confidence=0.88,
        class_name="bottle",
    )


def _person_in_aisle(track_id: int = 1) -> TrackedPerson:
    # Completely outside RAF_ROI, KASA_MUSTERI_ROI, and CIKIS_ROI
    return TrackedPerson(
        track_id=track_id,
        bbox=BBox(460.0, 200.0, 540.0, 520.0),
        confidence=0.90,
    )


def _person_at_checkout(track_id: int = 1) -> TrackedPerson:
    # bottom_center = (700.0, 620.0) -> inside KASA_MUSTERI_ROI
    return TrackedPerson(
        track_id=track_id,
        bbox=BBox(640.0, 320.0, 760.0, 620.0),
        confidence=0.93,
    )


def _person_at_exit(track_id: int = 1) -> TrackedPerson:
    # bottom_center = (1190.0, 650.0) -> inside CIKIS_ROI
    return TrackedPerson(
        track_id=track_id,
        bbox=BBox(1130.0, 300.0, 1250.0, 650.0),
        confidence=0.91,
    )


def _product_in_exit_hand() -> Detection:
    return Detection(
        bbox=BBox(1160.0, 400.0, 1200.0, 470.0),
        confidence=0.85,
        class_name="bottle",
    )


def _product_dropped_outside() -> Detection:
    # Far from aisle/checkout/exit person boxes
    return Detection(
        bbox=BBox(120.0, 180.0, 160.0, 240.0),
        confidence=0.86,
        class_name="bottle",
    )


def test_1_normal_shopping_paid_no_alarm(config: SystemConfig) -> None:
    """Scenario 1: Shelf pickup -> Checkout payment -> Exit (NO alarm)."""
    fsm = ShopliftingFSM(config)

    # Frame 0: Person arrives at shelf (IDLE)
    states, alarms = fsm.update(0, 0.0, [_person_at_shelf(1)], [], False)
    assert states[1] == PersonState.IDLE
    assert alarms == []

    # Frame 1: Person picks up product at shelf -> CARRYING
    states, alarms = fsm.update(1, 0.1, [_person_at_shelf(1)], [_product_at_shelf()], False)
    assert states[1] == PersonState.CARRYING
    assert alarms == []

    # Frame 2: Person at checkout, payment confirmed -> PAID
    states, alarms = fsm.update(2, 0.2, [_person_at_checkout(1)], [], True)
    assert states[1] == PersonState.PAID
    assert alarms == []

    # Frame 3: Person exits -> stays PAID, no alarm
    states, alarms = fsm.update(3, 0.3, [_person_at_exit(1)], [], False)
    assert states[1] == PersonState.PAID
    assert alarms == []


def test_2_blatant_shoplifting_triggers_alarm(config: SystemConfig) -> None:
    """Scenario 2: Shelf pickup -> Exit with product in hand without paying -> ALARM."""
    fsm = ShopliftingFSM(config)

    states, alarms = fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)
    assert states[1] == PersonState.CARRYING
    assert alarms == []

    # Walks straight to exit with product still visible in hand
    states, alarms = fsm.update(
        1, 1.0, [_person_at_exit(1)], [_product_in_exit_hand()], False
    )
    assert states[1] == PersonState.ALARM
    assert len(alarms) == 1
    assert alarms[0].track_id == 1
    assert alarms[0].frame_index == 1
    assert alarms[0].timestamp_sec == 1.0


def test_3_concealment_lock_persists_until_alarm(config: SystemConfig) -> None:
    """Scenario 3: Shelf pickup -> Product disappears for 30 frames (pocketed) -> Exit -> ALARM."""
    fsm = ShopliftingFSM(config)

    states, alarms = fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)
    assert states[1] == PersonState.CARRYING
    assert alarms == []

    # Product is completely invisible for 30 consecutive frames while person walks in aisle
    for frame in range(1, 31):
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [], False
        )
        assert states[1] == PersonState.CARRYING
        assert alarms == []

    # Person enters exit ROI -> ALARM
    states, alarms = fsm.update(31, 31 * 0.04, [_person_at_exit(1)], [], False)
    assert states[1] == PersonState.ALARM
    assert len(alarms) == 1
    assert alarms[0].track_id == 1


def test_4_dropoff_stationary_resets_to_idle(config: SystemConfig) -> None:
    """Scenario 4: Shelf pickup -> Product stationary outside persons for 20 frames -> IDLE -> Exit (NO alarm)."""
    fsm = ShopliftingFSM(config)

    states, alarms = fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)
    assert states[1] == PersonState.CARRYING

    # Product left outside all person boxes for 20 consecutive frames (>= stationary_frames=18)
    for frame in range(1, 21):
        # Slight jitter within stationary_max_drift_px (15.0)
        dx = float(frame % 3)
        dropped = Detection(
            bbox=BBox(120.0 + dx, 180.0, 160.0 + dx, 240.0),
            confidence=0.87,
            class_name="bottle",
        )
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [dropped], False
        )
        assert alarms == []
        if frame < config.fsm.stationary_frames:
            assert states[1] == PersonState.CARRYING
        else:
            assert states[1] == PersonState.IDLE

    assert states[1] == PersonState.IDLE

    # Person exits after leaving product behind -> NO alarm
    states, alarms = fsm.update(21, 0.84, [_person_at_exit(1)], [], False)
    assert states[1] == PersonState.IDLE
    assert alarms == []


def test_5_noise_resilience_short_false_dropoff_keeps_carrying(config: SystemConfig) -> None:
    """Scenario 5: Shelf pickup -> 3 frames of false outside detection then disappears -> CARRYING -> ALARM on exit."""
    fsm = ShopliftingFSM(config)

    states, _ = fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)
    assert states[1] == PersonState.CARRYING

    # 3 frames of noisy outside detection
    for frame in range(1, 4):
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [_product_dropped_outside()], False
        )
        assert states[1] == PersonState.CARRYING
        assert alarms == []

    # Noise disappears for several frames
    for frame in range(4, 10):
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [], False
        )
        assert states[1] == PersonState.CARRYING
        assert alarms == []

    # Even if another short burst happens, counter must have been reset
    for frame in range(10, 15):
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [_product_dropped_outside()], False
        )
        assert states[1] == PersonState.CARRYING
        assert alarms == []

    # Person exits -> ALARM
    states, alarms = fsm.update(15, 0.60, [_person_at_exit(1)], [], False)
    assert states[1] == PersonState.ALARM
    assert len(alarms) == 1
    assert alarms[0].track_id == 1


def test_6_payment_not_credited_to_wrong_person(config: SystemConfig) -> None:
    """Scenario 6: Person #1 CARRYING outside checkout, Person #2 IDLE at checkout -> payment_confirmed=True keeps #1 CARRYING."""
    fsm = ShopliftingFSM(config)

    # Person #1 picks up product at shelf; Person #2 is at checkout (IDLE)
    states, alarms = fsm.update(
        0,
        0.0,
        [_person_at_shelf(1), _person_at_checkout(2)],
        [_product_at_shelf()],
        False,
    )
    assert states[1] == PersonState.CARRYING
    assert states[2] == PersonState.IDLE
    assert alarms == []

    # Person #1 moves to aisle (still outside checkout); Person #2 pays at checkout
    states, alarms = fsm.update(
        1,
        0.1,
        [_person_in_aisle(1), _person_at_checkout(2)],
        [],
        True,
    )
    assert states[1] == PersonState.CARRYING
    assert states[2] == PersonState.IDLE
    assert alarms == []

    # Person #1 then exits without paying -> ALARM
    states, alarms = fsm.update(
        2,
        0.2,
        [_person_at_exit(1), _person_at_checkout(2)],
        [],
        False,
    )
    assert states[1] == PersonState.ALARM
    assert len(alarms) == 1
    assert alarms[0].track_id == 1


def test_7_single_alarm_per_track_id_in_exit_roi(config: SystemConfig) -> None:
    """Scenario 7: Person in ALARM stays in CIKIS_ROI for 10 more frames -> only 1 AlarmEvent total."""
    fsm = ShopliftingFSM(config)

    fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)

    total_alarms = []
    # First entry into CIKIS_ROI + 10 additional frames inside CIKIS_ROI
    for frame in range(1, 12):
        states, alarms = fsm.update(
            frame, frame * 0.1, [_person_at_exit(1)], [], False
        )
        assert states[1] == PersonState.ALARM
        total_alarms.extend(alarms)

    assert len(total_alarms) == 1
    assert total_alarms[0].track_id == 1
    assert total_alarms[0].frame_index == 1


def test_moving_outside_product_resets_stationary_counter(config: SystemConfig) -> None:
    """Extra check: A product moving outside person boxes must not release CARRYING lock."""
    fsm = ShopliftingFSM(config)
    fsm.update(0, 0.0, [_person_at_shelf(1)], [_product_at_shelf()], False)

    # Product moves 20px per frame (> stationary_max_drift_px=15.0) for 25 frames
    for frame in range(1, 26):
        x = 50.0 + frame * 20.0
        moving_prod = Detection(
            bbox=BBox(x, 50.0, x + 30.0, 100.0),
            confidence=0.85,
            class_name="bottle",
        )
        states, alarms = fsm.update(
            frame, frame * 0.04, [_person_in_aisle(1)], [moving_prod], False
        )
        assert states[1] == PersonState.CARRYING
        assert alarms == []
