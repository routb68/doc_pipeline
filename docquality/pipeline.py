"""End-to-end orchestration: image -> CV heuristics -> decision hierarchy -> routing action."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from docquality.cv_heuristics import composite
from docquality.decision import decide, decide_from_cv, decide_from_llm_result
from docquality.llm_backends.base import LLMOutputError, VisionLLMBackend
from docquality.llm_backends.mock_backend import MockBackend
from docquality.schema import ClassificationResult, Thresholds


class DocQualityPipeline:
    """The two-layer pre-validation pipeline described in README.md, Section 3."""

    def __init__(
        self,
        llm_backend: Optional[VisionLLMBackend] = None,
        thresholds: Optional[Thresholds] = None,
    ) -> None:
        self.llm_backend = llm_backend or MockBackend()
        self.thresholds = thresholds or Thresholds()

    def classify(self, image: np.ndarray) -> ClassificationResult:
        cv_result = composite.compute(image, self.thresholds)
        return decide(cv_result, self.llm_backend, self.thresholds, image)

    def classify_batch(self, images: List[np.ndarray]) -> List[ClassificationResult]:
        """Classifies many images, batching the Vision-LLM fallback call.

        The CV heuristic layer resolves most images directly (by design, to minimize inference
        cost -- see README.md, Section 3.1); only the subset that layer leaves ambiguous is sent
        to the LLM backend, and that subset is sent as a *single* batched call when the backend
        exposes `classify_batch` (see docquality/llm_backends/local_backend.py and
        api_backend.py), rather than one call per image. Backends without `classify_batch` (e.g.
        MockBackend) fall back to a plain per-image loop.
        """
        cv_results = [composite.compute(image, self.thresholds) for image in images]
        resolved: List[Optional[ClassificationResult]] = [
            decide_from_cv(cv_result, self.thresholds) for cv_result in cv_results
        ]

        pending_indices = [i for i, r in enumerate(resolved) if r is None]
        if pending_indices:
            pending_images = [images[i] for i in pending_indices]
            llm_results = self._classify_many_with_llm(pending_images)
            for index, llm_result in zip(pending_indices, llm_results):
                resolved[index] = decide_from_llm_result(
                    cv_results[index], llm_result, self.thresholds
                )

        return resolved  # type: ignore[return-value]  -- every slot is filled by this point

    def _classify_many_with_llm(self, images: List[np.ndarray]) -> List[Optional[dict]]:
        classify_batch = getattr(self.llm_backend, "classify_batch", None)
        if classify_batch is not None:
            try:
                return classify_batch(images)
            except LLMOutputError:
                # The whole batch call itself failed (as opposed to one image's output failing
                # to parse, which individual backends surface per-item) -- treat every pending
                # image in this batch as a parse failure rather than losing the whole run.
                return [None] * len(images)

        results: List[Optional[dict]] = []
        for image in images:
            try:
                results.append(self.llm_backend.classify(image))
            except LLMOutputError:
                results.append(None)
        return results
