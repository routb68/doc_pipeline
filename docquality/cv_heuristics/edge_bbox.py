"""Axis 1 -- Edge & Bounding-Box Analysis.

Primary heuristic signal for Class 2 (content cut / cropped). Extracts the largest external
contour as the document-sheet candidate, measures how close its bounding rectangle is to the
image borders, and derives a clipping index used to detect improper framing or cropping.
"""

from __future__ import annotations

import cv2
import numpy as np

from docquality.schema import AxisSignal, QualityClass, Thresholds


def compute(image: np.ndarray, thresholds: Thresholds) -> AxisSignal:
    height, width = image.shape[:2]
    shorter_dim = min(height, width)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # No discernible sheet boundary -- ambiguous, not itself evidence of cropping.
        return AxisSignal(
            name="edge_bbox",
            raw_value=0.0,
            confidence=0.0,
            triggered=False,
            target_class=QualityClass.CONTENT_CUT,
            detail="no external contours found",
        )

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    margin_left, margin_top = x, y
    margin_right = width - (x + w)
    margin_bottom = height - (y + h)
    min_margin = min(margin_left, margin_top, margin_right, margin_bottom)
    clipping_index = (min_margin / shorter_dim) if shorter_dim else 0.0

    contour_area_fraction = cv2.contourArea(largest) / (width * height) if width * height else 0.0
    touches_border = min_margin <= 1

    is_clipped = clipping_index < thresholds.clip_margin_fraction or (
        contour_area_fraction < thresholds.clip_area_fraction and touches_border
    )

    if thresholds.clip_margin_fraction > 0:
        confidence = 1.0 - (clipping_index / thresholds.clip_margin_fraction)
    else:
        confidence = 1.0 if is_clipped else 0.0
    confidence = float(np.clip(confidence, 0.0, 1.0))
    if is_clipped:
        confidence = max(confidence, 0.6)

    return AxisSignal(
        name="edge_bbox",
        raw_value=clipping_index,
        confidence=confidence,
        triggered=is_clipped,
        target_class=QualityClass.CONTENT_CUT,
        detail=(
            f"clipping_index={clipping_index:.4f}, "
            f"contour_area_fraction={contour_area_fraction:.4f}"
        ),
    )
