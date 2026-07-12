"""Unit tests for the optional ensemble Vision-LLM backend's combination rule.

Covers: plain majority vote, the Class 4 safety override (a single confident vote wins even as
a minority), a low-confidence Class 4 vote *not* triggering the override, one member abstaining
(raising) without failing the whole ensemble, and every member failing.
"""

import numpy as np
import pytest

from docquality.llm_backends.base import LLMOutputError
from docquality.llm_backends.ensemble_backend import EnsembleBackend

_IMAGE = np.zeros((10, 10, 3), dtype="uint8")


class _FakeBackend:
    def __init__(self, name, result=None, raises=False):
        self.name = name
        self._result = result
        self._raises = raises

    def classify(self, image):
        if self._raises:
            raise LLMOutputError("boom")
        return self._result


def _result(class_prediction, confidence_score):
    return {
        "class_prediction": class_prediction,
        "confidence_score": confidence_score,
        "justification": "synthetic",
    }


def test_majority_vote_wins_over_minority():
    backends = [
        _FakeBackend("b1", _result(1, 0.9)),
        _FakeBackend("b2", _result(1, 0.7)),
        _FakeBackend("b3", _result(2, 0.95)),
    ]
    result = EnsembleBackend(backends, parallel=False).classify(_IMAGE)
    assert result["class_prediction"] == 1


def test_class4_safety_override_wins_as_minority():
    backends = [
        _FakeBackend("b1", _result(1, 0.9)),
        _FakeBackend("b2", _result(1, 0.85)),
        _FakeBackend("b3", _result(4, 0.95)),
    ]
    result = EnsembleBackend(backends, parallel=False).classify(_IMAGE)
    assert result["class_prediction"] == 4


def test_low_confidence_class4_vote_does_not_override():
    backends = [
        _FakeBackend("b1", _result(1, 0.9)),
        _FakeBackend("b2", _result(1, 0.85)),
        _FakeBackend("b3", _result(4, 0.5)),  # below class4_llm_threshold (default 0.9)
    ]
    result = EnsembleBackend(backends, parallel=False).classify(_IMAGE)
    assert result["class_prediction"] == 1


def test_one_member_abstaining_does_not_break_ensemble():
    backends = [_FakeBackend("b1", raises=True), _FakeBackend("b2", _result(3, 0.8))]
    result = EnsembleBackend(backends, parallel=False).classify(_IMAGE)
    assert result["class_prediction"] == 3


def test_all_members_failing_raises():
    backends = [_FakeBackend("b1", raises=True), _FakeBackend("b2", raises=True)]
    with pytest.raises(LLMOutputError):
        EnsembleBackend(backends, parallel=False).classify(_IMAGE)
