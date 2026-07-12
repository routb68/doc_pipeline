"""Unit tests for Axis 2 -- Blur & Texture Detection (Class 3 signal)."""

from docquality.cv_heuristics import blur_texture
from docquality.schema import Thresholds


def test_clear_document_not_triggered(clear_document_image):
    signal = blur_texture.compute(clear_document_image, Thresholds())
    assert not signal.triggered


def test_blurred_document_triggers_strongly(blurred_document_image):
    signal = blur_texture.compute(blurred_document_image, Thresholds())
    assert signal.triggered
    assert signal.confidence >= 0.7


def test_cropped_document_not_triggered_by_blur_axis(cropped_document_image):
    signal = blur_texture.compute(cropped_document_image, Thresholds())
    assert not signal.triggered


def test_triggered_is_consistent_with_confidence(clear_document_image, blurred_document_image):
    # `triggered` must always agree with `confidence >= 0.5` -- a prior bug let a high
    # noise-driven confidence report untriggered, which silently corrupted the composite
    # layer's Class-1 confidence formula (see docquality/cv_heuristics/composite.py).
    for image in (clear_document_image, blurred_document_image):
        signal = blur_texture.compute(image, Thresholds())
        assert signal.triggered == (signal.confidence >= 0.5)
