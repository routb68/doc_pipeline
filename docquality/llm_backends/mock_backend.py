"""Deterministic, dependency-free stub backend.

Reuses the CV composite signal as its underlying judgment (rather than duplicating heuristic
logic) and adds a small, seeded amount of jitter so the mock backend behaves like an imperfect
model rather than only ever restating the CV layer's own verdict. Serves as a fast, network-free
baseline for pipeline and harness verification, and as a control condition when comparing real
backends (hosted API / local model) in eval/compare_backends.py.
"""

from __future__ import annotations

import numpy as np

from docquality.cv_heuristics import composite
from docquality.schema import LLMResult, Thresholds


class MockBackend:
    def __init__(self, jitter: float = 0.05, seed: int = 0) -> None:
        self.name = "mock"
        self._jitter = jitter
        self._rng = np.random.default_rng(seed)

    def classify(self, image: np.ndarray) -> LLMResult:
        cv_result = composite.compute(image, Thresholds())
        noise = float(self._rng.normal(0.0, self._jitter))
        confidence = float(np.clip(cv_result.cv_confidence + noise, 0.0, 1.0))

        return LLMResult(
            class_prediction=cv_result.class_hypothesis.value,
            confidence_score=confidence,
            justification=(
                f"mock backend: restates CV composite hypothesis "
                f"({cv_result.class_hypothesis.name}) with simulated jitter"
            ),
        )
