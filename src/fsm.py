"""Deterministic Finite-State Machine (FSM) decision engine for shoplifting detection."""

from __future__ import annotations

import math
from typing import Sequence

from .schemas import (
    AlarmEvent,
    BBox,
    Detection,
    PersonState,
    SystemConfig,
    TrackedPerson,
)
from .utils import center_distance, compute_iou, point_in_polygon

Point = tuple[float, float]


def _boxes_overlap(box_a: BBox, box_b: BBox) -> bool:
    """Return True if two axis-aligned bounding boxes intersect or touch."""
    return not (
        box_a.x2 < box_b.x1
        or box_b.x2 < box_a.x1
        or box_a.y2 < box_b.y1
        or box_b.y2 < box_a.y1
    )


def _bbox_touches_polygon(bbox: BBox, polygon: Sequence[Point]) -> bool:
    """Return True if a bounding box overlaps or touches a polygon ROI."""
    probe_points: tuple[Point, ...] = (
        bbox.center,
        bbox.bottom_center,
        (bbox.x1, bbox.y1),
        (bbox.x2, bbox.y1),
        (bbox.x2, bbox.y2),
        (bbox.x1, bbox.y2),
    )
    if any(point_in_polygon(pt, polygon) for pt in probe_points):
        return True

    # Also handle the case where the polygon lies wholly inside the bounding box
    return any(
        bbox.x1 <= vx <= bbox.x2 and bbox.y1 <= vy <= bbox.y2
        for vx, vy in polygon
    )


class ShopliftingFSM:
    """Stateful, deterministic shoplifting decision engine.

    Tracks each person's state transitions across video frames:
    IDLE -> CARRYING -> PAID (at checkout) or IDLE (verified dropoff) or ALARM (unpaid exit).
    """

    def __init__(self, config: SystemConfig) -> None:
        self._config = config
        self._fsm_cfg = config.fsm
        self._rois = config.rois

        self._states: dict[int, PersonState] = {}
        self._alarmed_ids: set[int] = set()
        self._carrier_history: list[int] = []

        # Stationary product dropoff tracking state
        self._stationary_anchor: Point | None = None
        self._stationary_count: int = 0

    @property
    def states(self) -> dict[int, PersonState]:
        """Return a shallow copy of current track_id -> PersonState mapping."""
        return dict(self._states)

    def _reset_dropoff_tracker(self) -> None:
        self._stationary_anchor = None
        self._stationary_count = 0

    def _is_product_interacting_with_person(
        self,
        person_bbox: BBox,
        product_bbox: BBox,
    ) -> bool:
        """Check whether a product bbox overlaps or is within pickup_margin_px of a person."""
        iou = compute_iou(person_bbox, product_bbox)
        if iou > 0.0 and iou >= self._fsm_cfg.pickup_iou_threshold:
            return True

        margin = self._fsm_cfg.pickup_margin_px
        if margin > 0:
            expanded_person = BBox(
                x1=person_bbox.x1 - margin,
                y1=person_bbox.y1 - margin,
                x2=person_bbox.x2 + margin,
                y2=person_bbox.y2 + margin,
            )
            return _boxes_overlap(expanded_person, product_bbox)

        return False

    def _handle_pickups(
        self,
        persons: list[TrackedPerson],
        products: list[Detection],
    ) -> None:
        """Transition IDLE persons to CARRYING when they pick up a product."""
        if not persons or not products:
            return

        shelf_roi = self._rois["RAF_ROI"]
        require_shelf = self._fsm_cfg.require_shelf_roi

        for product in products:
            product_in_shelf = _bbox_touches_polygon(product.bbox, shelf_roi)

            # Find all persons interacting with this product
            candidates: list[TrackedPerson] = []
            for person in persons:
                if not self._is_product_interacting_with_person(person.bbox, product.bbox):
                    continue
                if require_shelf:
                    person_in_shelf = _bbox_touches_polygon(person.bbox, shelf_roi)
                    if not (product_in_shelf or person_in_shelf):
                        continue
                candidates.append(person)

            if not candidates:
                continue

            # If a person already carrying this product is interacting, keep attribution on them
            if any(self._states[c.track_id] == PersonState.CARRYING for c in candidates):
                continue

            # Otherwise, assign pickup to the best-matching IDLE candidate
            idle_candidates = [
                c for c in candidates if self._states[c.track_id] == PersonState.IDLE
            ]
            if not idle_candidates:
                continue

            best_person = max(
                idle_candidates,
                key=lambda p: (
                    compute_iou(p.bbox, product.bbox),
                    -center_distance(p.bbox, product.bbox),
                ),
            )
            self._states[best_person.track_id] = PersonState.CARRYING
            if best_person.track_id in self._carrier_history:
                self._carrier_history.remove(best_person.track_id)
            self._carrier_history.append(best_person.track_id)

    def _active_carrying_ids(self) -> list[int]:
        """Return track IDs currently in CARRYING state."""
        return [
            tid for tid, state in self._states.items() if state == PersonState.CARRYING
        ]

    def _select_dropoff_target(self, persons: list[TrackedPerson]) -> int | None:
        """Select the most recent CARRYING person whose lock should be released on dropoff."""
        for tid in reversed(self._carrier_history):
            if self._states.get(tid) == PersonState.CARRYING:
                return tid

        visible_ids = {p.track_id for p in persons}
        carrying_ids = self._active_carrying_ids()
        for tid in carrying_ids:
            if tid in visible_ids:
                return tid
        return carrying_ids[0] if carrying_ids else None

    def _handle_dropoff(
        self,
        persons: list[TrackedPerson],
        products: list[Detection],
    ) -> None:
        """Release CARRYING -> IDLE only if product is stationary outside all persons."""
        if not self._active_carrying_ids():
            self._reset_dropoff_tracker()
            return

        # Product must be completely outside ALL person bounding boxes
        outside_products = [
            prod
            for prod in products
            if all(not _boxes_overlap(person.bbox, prod.bbox) for person in persons)
        ]

        if not outside_products:
            self._reset_dropoff_tracker()
            return

        max_drift = self._fsm_cfg.stationary_max_drift_px

        if self._stationary_anchor is None:
            best_prod = max(outside_products, key=lambda p: p.confidence)
            self._stationary_anchor = best_prod.bbox.center
            self._stationary_count = 1
        else:
            ax, ay = self._stationary_anchor
            matched = any(
                math.hypot(prod.bbox.center[0] - ax, prod.bbox.center[1] - ay) <= max_drift
                for prod in outside_products
            )
            if matched:
                self._stationary_count += 1
            else:
                best_prod = max(outside_products, key=lambda p: p.confidence)
                self._stationary_anchor = best_prod.bbox.center
                self._stationary_count = 1

        if self._stationary_count >= self._fsm_cfg.stationary_frames:
            target_id = self._select_dropoff_target(persons)
            if target_id is not None:
                self._states[target_id] = PersonState.IDLE
                if target_id in self._carrier_history:
                    self._carrier_history.remove(target_id)
            self._reset_dropoff_tracker()

    def _handle_payment(
        self,
        persons: list[TrackedPerson],
        payment_confirmed: bool,
    ) -> None:
        """Transition CARRYING -> PAID for persons standing in KASA_MUSTERI_ROI."""
        if not payment_confirmed:
            return

        checkout_roi = self._rois["KASA_MUSTERI_ROI"]
        for person in persons:
            if self._states[person.track_id] != PersonState.CARRYING:
                continue
            if point_in_polygon(person.bbox.bottom_center, checkout_roi):
                self._states[person.track_id] = PersonState.PAID
                if person.track_id in self._carrier_history:
                    self._carrier_history.remove(person.track_id)

        if not self._active_carrying_ids():
            self._reset_dropoff_tracker()

    def _handle_exit_alarms(
        self,
        frame_index: int,
        timestamp_sec: float,
        persons: list[TrackedPerson],
    ) -> list[AlarmEvent]:
        """Transition CARRYING -> ALARM when entering CIKIS_ROI and emit AlarmEvent once."""
        exit_roi = self._rois["CIKIS_ROI"]
        new_alarms: list[AlarmEvent] = []

        for person in persons:
            tid = person.track_id
            if self._states[tid] != PersonState.CARRYING:
                continue
            if tid in self._alarmed_ids:
                continue
            if point_in_polygon(person.bbox.bottom_center, exit_roi):
                self._states[tid] = PersonState.ALARM
                self._alarmed_ids.add(tid)
                if tid in self._carrier_history:
                    self._carrier_history.remove(tid)
                new_alarms.append(
                    AlarmEvent(
                        track_id=tid,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        reason="Unpaid product carried into CIKIS_ROI",
                        person_bbox=person.bbox,
                    )
                )

        return new_alarms

    def update(
        self,
        frame_index: int,
        timestamp_sec: float,
        persons: list[TrackedPerson],
        products: list[Detection],
        payment_confirmed: bool,
    ) -> tuple[dict[int, PersonState], list[AlarmEvent]]:
        """Process a single frame and return updated states and any new AlarmEvents."""
        for person in persons:
            if person.track_id not in self._states:
                self._states[person.track_id] = PersonState.IDLE

        self._handle_pickups(persons, products)
        self._handle_dropoff(persons, products)
        self._handle_payment(persons, payment_confirmed)
        new_alarms = self._handle_exit_alarms(frame_index, timestamp_sec, persons)

        return dict(self._states), new_alarms
