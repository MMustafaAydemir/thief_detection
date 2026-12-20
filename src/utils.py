"""Geometric utility functions for ROI checks and bounding box comparisons."""

from __future__ import annotations

import math
from typing import Sequence

from .schemas import BBox

Point = tuple[float, float]


def _point_on_segment(
    point: Point,
    seg_start: Point,
    seg_end: Point,
    eps: float = 1e-9,
) -> bool:
    """Return True if point lies on the closed line segment [seg_start, seg_end]."""
    px, py = point
    x1, y1 = seg_start
    x2, y2 = seg_end

    cross = (py - y1) * (x2 - x1) - (px - x1) * (y2 - y1)
    if abs(cross) > eps:
        return False

    dot = (px - x1) * (px - x2) + (py - y1) * (py - y2)
    return dot <= eps


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Check whether a 2D point lies inside or on the boundary of a polygon.

    Uses the ray-casting algorithm with an explicit boundary check.

    Args:
        point: Target (x, y) coordinate.
        polygon: Ordered sequence of at least 3 (x, y) vertices.

    Returns:
        True if the point is inside or on the edge of the polygon, else False.
    """
    n = len(polygon)
    if n < 3:
        raise ValueError(f"Polygon must have at least 3 vertices, got {n}")

    px, py = point
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if _point_on_segment(point, (xi, yi), (xj, yj)):
            return True

        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection over Union (IoU) between two axis-aligned bounding boxes.

    Args:
        box_a: First bounding box.
        box_b: Second bounding box.

    Returns:
        IoU value in [0.0, 1.0]. Returns 0.0 when the union area is 0.
    """
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area == 0.0:
        return 0.0

    union_area = box_a.area + box_b.area - inter_area
    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def center_distance(box_a: BBox, box_b: BBox) -> float:
    """Compute Euclidean distance in pixels between the centers of two bounding boxes."""
    ax, ay = box_a.center
    bx, by = box_b.center
    return math.hypot(ax - bx, ay - by)
