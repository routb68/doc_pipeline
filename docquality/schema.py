"""Shared data types for the document quality pipeline.

Every other module (CV heuristics, LLM backends, decision hierarchy, evaluation harness)
imports its types from here so that the CV layer, the LLM layer, and the eval harness stay
structurally compatible without depending on each other directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, TypedDict


class QualityClass(Enum):
    """The four mutually exclusive quality classes, plus the indeterminate outcome."""

    CLEAR = 1
    CONTENT_CUT = 2
    UNCLEAR = 3
    RANDOM_IMAGE = 4
    INDETERMINATE = 0


class RoutingAction(Enum):
    PASS = "pass"
    FLAG = "flag"
    DENOISE = "denoise"
    BLOCK = "block"
    INDETERMINATE_REVIEW = "indeterminate_review"


_ROUTING_FOR_CLASS = {
    QualityClass.CLEAR: RoutingAction.PASS,
    QualityClass.CONTENT_CUT: RoutingAction.FLAG,
    QualityClass.UNCLEAR: RoutingAction.DENOISE,
    QualityClass.RANDOM_IMAGE: RoutingAction.BLOCK,
    QualityClass.INDETERMINATE: RoutingAction.INDETERMINATE_REVIEW,
}


def route_for(quality_class: QualityClass) -> RoutingAction:
    return _ROUTING_FOR_CLASS[quality_class]


@dataclass(frozen=True)
class Thresholds:
    """Decision thresholds for the CV and LLM layers.

    Defaults are rule-of-thumb starting points; they are expected to be recalibrated once
    metrics from the aggregated validation manifest (see eval/) are available, which is why
    every threshold is a named, overridable field rather than a literal buried in logic.
    """

    # Axis 1 -- edge & bounding-box analysis (Class 2 signal)
    clip_margin_fraction: float = 0.02
    clip_area_fraction: float = 0.85

    # Axis 2 -- blur & texture detection (Class 3 signal)
    blur_laplacian_threshold: float = 100.0
    contrast_std_threshold: float = 35.0
    # Calibrated against 100 real RVL-CDIP scans (median residual 6.6, p75 12.6, max 31.0) so
    # ordinary scan/compression texture on a legible document does not itself trigger Class 3.
    noise_residual_threshold: float = 20.0

    # Composite / decision hierarchy
    class4_cv_threshold: float = 0.90
    ambiguity_threshold: float = 0.75
    axis_ambiguity_margin: float = 0.10

    # LLM fallback layer
    class4_llm_threshold: float = 0.90
    llm_accept_threshold: float = 0.60


@dataclass
class AxisSignal:
    """Output of a single OpenCV heuristic axis."""

    name: str
    raw_value: float
    confidence: float  # normalized [0, 1] confidence toward this axis's target class
    triggered: bool
    target_class: QualityClass
    detail: str = ""


@dataclass
class CVResult:
    """Composite output of the OpenCV heuristic layer."""

    axis_signals: dict[str, AxisSignal]
    class_hypothesis: QualityClass
    cv_confidence: float


class LLMResult(TypedDict):
    class_prediction: int
    confidence_score: float
    justification: str


@dataclass
class ClassificationResult:
    """Final pipeline output for a single document; doubles as the audit-trail record."""

    final_class: QualityClass
    confidence: float
    routing_action: RoutingAction
    source: str  # "cv" | "llm" | "llm-low-confidence" | "low-confidence-both-layers"
    cv_result: CVResult
    llm_result: Optional[LLMResult] = None
    justification: str = ""
