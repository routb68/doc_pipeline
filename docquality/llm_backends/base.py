"""Shared interface and JSON-parsing contract for all Vision-LLM fallback backends."""

from __future__ import annotations

import json
import re
from typing import Protocol

import numpy as np

from docquality.schema import LLMResult


class VisionLLMBackend(Protocol):
    name: str

    def classify(self, image: np.ndarray) -> LLMResult: ...


class LLMOutputError(ValueError):
    """Raised when a backend's raw output cannot be parsed into a valid LLMResult.

    The decision hierarchy must treat this the same as an insufficient-confidence result --
    i.e. route to the indeterminate bucket -- rather than guessing at a class from partial or
    malformed output.
    """


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_llm_json(raw_text: str) -> LLMResult:
    """Strictly validates a backend's raw text against the spec's JSON output contract."""
    match = _JSON_OBJECT_RE.search(raw_text)
    if not match:
        raise LLMOutputError(f"no JSON object found in LLM output: {raw_text!r}")

    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"malformed JSON in LLM output: {raw_text!r}") from exc

    required_keys = {"class_prediction", "confidence_score", "justification"}
    missing = required_keys - payload.keys()
    if missing:
        raise LLMOutputError(f"LLM output missing required keys {missing}: {payload!r}")

    try:
        class_prediction = int(payload["class_prediction"])
        confidence_score = float(payload["confidence_score"])
        justification = str(payload["justification"])
    except (TypeError, ValueError) as exc:
        raise LLMOutputError(f"LLM output has wrong field types: {payload!r}") from exc

    if class_prediction not in (1, 2, 3, 4):
        raise LLMOutputError(f"class_prediction out of range 1-4: {class_prediction}")
    if not (0.0 <= confidence_score <= 1.0):
        raise LLMOutputError(f"confidence_score out of range 0-1: {confidence_score}")

    return LLMResult(
        class_prediction=class_prediction,
        confidence_score=confidence_score,
        justification=justification,
    )
