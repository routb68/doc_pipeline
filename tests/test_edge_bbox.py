"""Unit tests for Axis 1 -- Edge & Bounding-Box Analysis (Class 2 signal)."""

from docquality.cv_heuristics import edge_bbox
from docquality.schema import Thresholds


def test_clear_document_not_triggered(clear_document_image):
    signal = edge_bbox.compute(clear_document_image, Thresholds())
    assert not signal.triggered


def test_cropped_document_triggers_strongly(cropped_document_image):
    signal = edge_bbox.compute(cropped_document_image, Thresholds())
    assert signal.triggered
    assert signal.confidence >= 0.6


def test_random_photo_does_not_trigger_clip_axis(random_photo_image):
    signal = edge_bbox.compute(random_photo_image, Thresholds())
    assert not signal.triggered
