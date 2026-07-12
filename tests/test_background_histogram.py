"""Unit tests for Axis 3 -- Background Homogeneity Filter (Class 4 signal)."""

from docquality.cv_heuristics import background_histogram
from docquality.schema import Thresholds


def test_clear_document_is_bimodal_not_triggered(clear_document_image):
    signal = background_histogram.compute(clear_document_image, Thresholds())
    assert not signal.triggered


def test_random_photo_triggers_strongly(random_photo_image):
    signal = background_histogram.compute(random_photo_image, Thresholds())
    assert signal.triggered
    assert signal.confidence >= 0.9


def test_cropped_document_still_looks_bimodal(cropped_document_image):
    signal = background_histogram.compute(cropped_document_image, Thresholds())
    assert not signal.triggered
