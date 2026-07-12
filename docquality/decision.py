"""Composite decision hierarchy.

Combines the CV layer's hypothesis with the Vision-LLM fallback (invoked only when necessary)
into a single, auditable ``ClassificationResult``. Evaluated in this order, mirroring the
specification's asymmetric error-tolerance requirement:

1. If the CV layer is highly confident the image is Class 4, block immediately -- a Class 4
   verdict from either layer overrides any competing signal.
2. If the CV layer is confident enough and unambiguous, trust it directly, skipping the LLM
   layer entirely to minimise inference cost.
3. Otherwise, escalate to the Vision-LLM fallback:
   - A Class 4 verdict from the LLM overrides the CV layer's hypothesis, but is only accepted
     above a high confidence bar; below that, the document is routed to the indeterminate
     bucket rather than risking a false pass.
   - A Class 1-3 verdict from the LLM is accepted only above its own acceptance threshold.
   - Anything below every threshold, from either layer, goes to the indeterminate bucket.

Split into two halves (`decide_from_cv` / `decide_from_llm_result`) so a caller processing many
images (see ``docquality/pipeline.py``'s `classify_batch`) can resolve every image's CV layer
first, then batch only the subset that actually needs the Vision-LLM fallback through a single
batched backend call, instead of invoking the LLM one image at a time.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from docquality.llm_backends.base import LLMOutputError, VisionLLMBackend
from docquality.schema import (
    ClassificationResult,
    CVResult,
    LLMResult,
    QualityClass,
    Thresholds,
    route_for,
)


def decide_from_cv(cv_result: CVResult, thresholds: Thresholds) -> Optional[ClassificationResult]:
    """Resolves a `ClassificationResult` from the CV layer alone, or returns None if the Vision-
    LLM fallback must be consulted."""
    if (
        cv_result.class_hypothesis is QualityClass.RANDOM_IMAGE
        and cv_result.cv_confidence >= thresholds.class4_cv_threshold
    ):
        return ClassificationResult(
            final_class=QualityClass.RANDOM_IMAGE,
            confidence=cv_result.cv_confidence,
            routing_action=route_for(QualityClass.RANDOM_IMAGE),
            source="cv",
            cv_result=cv_result,
            justification=(
                "CV background-homogeneity axis confirmed non-document with high confidence"
            ),
        )

    if cv_result.cv_confidence >= thresholds.ambiguity_threshold:
        return ClassificationResult(
            final_class=cv_result.class_hypothesis,
            confidence=cv_result.cv_confidence,
            routing_action=route_for(cv_result.class_hypothesis),
            source="cv",
            cv_result=cv_result,
            justification="CV layer confidence sufficient; Vision-LLM fallback not invoked",
        )

    return None


def decide_from_llm_result(
    cv_result: CVResult,
    llm_result: Optional[LLMResult],
    thresholds: Thresholds,
) -> ClassificationResult:
    """Resolves a `ClassificationResult` given the Vision-LLM fallback's output.

    `llm_result` is ``None`` when the backend raised `LLMOutputError` (malformed output) -- this
    is treated identically to an insufficient-confidence result, never guessed at.
    """
    if llm_result is None:
        return ClassificationResult(
            final_class=QualityClass.INDETERMINATE,
            confidence=0.0,
            routing_action=route_for(QualityClass.INDETERMINATE),
            source="llm-parse-error",
            cv_result=cv_result,
            llm_result=None,
            justification="LLM output failed schema validation, routed to indeterminate",
        )

    llm_class = QualityClass(llm_result["class_prediction"])
    llm_confidence = llm_result["confidence_score"]

    if llm_class is QualityClass.RANDOM_IMAGE:
        if llm_confidence >= thresholds.class4_llm_threshold:
            return ClassificationResult(
                final_class=QualityClass.RANDOM_IMAGE,
                confidence=llm_confidence,
                routing_action=route_for(QualityClass.RANDOM_IMAGE),
                source="llm",
                cv_result=cv_result,
                llm_result=llm_result,
                justification=llm_result["justification"],
            )
        return ClassificationResult(
            final_class=QualityClass.INDETERMINATE,
            confidence=llm_confidence,
            routing_action=route_for(QualityClass.INDETERMINATE),
            source="llm-low-confidence",
            cv_result=cv_result,
            llm_result=llm_result,
            justification=(
                "LLM suspects a non-document image but confidence is below the Class 4 "
                "acceptance threshold; routed to indeterminate rather than risking a false pass"
            ),
        )

    if llm_confidence >= thresholds.llm_accept_threshold:
        return ClassificationResult(
            final_class=llm_class,
            confidence=llm_confidence,
            routing_action=route_for(llm_class),
            source="llm",
            cv_result=cv_result,
            llm_result=llm_result,
            justification=llm_result["justification"],
        )

    return ClassificationResult(
        final_class=QualityClass.INDETERMINATE,
        confidence=llm_confidence,
        routing_action=route_for(QualityClass.INDETERMINATE),
        source="low-confidence-both-layers",
        cv_result=cv_result,
        llm_result=llm_result,
        justification="Neither the CV layer nor the Vision-LLM fallback reached sufficient confidence",
    )


def decide(
    cv_result: CVResult,
    llm_backend: VisionLLMBackend,
    thresholds: Thresholds,
    image: np.ndarray,
) -> ClassificationResult:
    """Single-image entrypoint, used by `DocQualityPipeline.classify` and the CLI. Composes
    `decide_from_cv` and `decide_from_llm_result` around a single `llm_backend.classify` call."""
    resolved = decide_from_cv(cv_result, thresholds)
    if resolved is not None:
        return resolved

    try:
        llm_result: Optional[LLMResult] = llm_backend.classify(image)
    except LLMOutputError:
        llm_result = None

    return decide_from_llm_result(cv_result, llm_result, thresholds)
