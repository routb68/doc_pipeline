"""Combines the three OpenCV heuristic axes into a single class hypothesis and confidence.

Evaluation order mirrors the specification's Class-4-override requirement: a strong
"not a document" signal from the background-homogeneity axis always wins, regardless of what
the edge/blur axes report. If the top two axis confidences are close, the composite confidence
is capped so the decision hierarchy escalates to the Vision-LLM fallback layer.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from docquality.cv_heuristics import background_histogram, blur_texture, edge_bbox
from docquality.schema import AxisSignal, CVResult, QualityClass, Thresholds


def compute(image: np.ndarray, thresholds: Optional[Thresholds] = None) -> CVResult:
    thresholds = thresholds or Thresholds()

    axis_clip = edge_bbox.compute(image, thresholds)
    axis_blur = blur_texture.compute(image, thresholds)
    axis_bg = background_histogram.compute(image, thresholds)
    return combine(axis_clip, axis_blur, axis_bg, thresholds)


def combine(
    axis_clip: AxisSignal, axis_blur: AxisSignal, axis_bg: AxisSignal, thresholds: Thresholds
) -> CVResult:
    """Pure combination step, factored out from `compute` so the priority-ordering and
    ambiguity-margin logic can be unit-tested with hand-constructed AxisSignal inputs rather
    than images engineered to provoke a specific combination of axis outputs.
    """
    axis_signals = {s.name: s for s in (axis_clip, axis_blur, axis_bg)}

    if axis_bg.triggered and axis_bg.confidence >= thresholds.class4_cv_threshold:
        hypothesis = QualityClass.RANDOM_IMAGE
        winning_confidence = axis_bg.confidence
    elif axis_clip.triggered:
        hypothesis = QualityClass.CONTENT_CUT
        winning_confidence = axis_clip.confidence
    elif axis_blur.triggered:
        hypothesis = QualityClass.UNCLEAR
        winning_confidence = axis_blur.confidence
    else:
        hypothesis = QualityClass.CLEAR
        winning_confidence = 1.0 - max(axis_clip.confidence, axis_blur.confidence, axis_bg.confidence)

    if hypothesis is not QualityClass.RANDOM_IMAGE and axis_bg.triggered:
        # axis_bg fired (sensed a plausible non-document image) but did not clear its own strict
        # override bar above -- this is still a live Class 4 signal, not a false alarm to
        # discard. Validated against 100 real Places365 photos, letting a competing axis (e.g.
        # edge_bbox, on a photo whose subject fills the frame with no border margin) win outright
        # here let 2 real photos resolve as CONTENT_CUT/UNCLEAR directly from the CV layer,
        # skipping the Vision-LLM arbitration the specification's Class-4-override principle
        # requires. Capping confidence below the ambiguity threshold forces that arbitration.
        winning_confidence = min(winning_confidence, thresholds.ambiguity_threshold - 1e-6)
    elif hypothesis in (QualityClass.CONTENT_CUT, QualityClass.UNCLEAR):
        # Otherwise, the ambiguity-margin cap applies only when two axes with no dedicated
        # override status (clipping vs. blur) are genuinely competing to decide the same
        # classification. It is not applied to CLEAR: two near-zero, untriggered confidences are
        # not a "close contest".
        sorted_confidences = sorted(
            (axis_clip.confidence, axis_blur.confidence, axis_bg.confidence), reverse=True
        )
        top_margin = sorted_confidences[0] - sorted_confidences[1]
        if top_margin < thresholds.axis_ambiguity_margin:
            winning_confidence = min(winning_confidence, thresholds.ambiguity_threshold - 1e-6)

    return CVResult(
        axis_signals=axis_signals,
        class_hypothesis=hypothesis,
        cv_confidence=float(np.clip(winning_confidence, 0.0, 1.0)),
    )
