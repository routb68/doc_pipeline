"""Unit tests for the composite CV decision: priority ordering and ambiguity-margin logic.

Exercises `docquality.cv_heuristics.composite.compute` end-to-end against the four synthetic
fixtures, plus `composite.combine` directly with hand-constructed AxisSignal inputs for the
priority-ordering and ambiguity-margin behavior that would be awkward to provoke via a real image.
"""

from docquality.cv_heuristics import composite
from docquality.schema import AxisSignal, QualityClass, Thresholds


def _signal(name, confidence, triggered, target_class):
    return AxisSignal(
        name=name, raw_value=0.0, confidence=confidence, triggered=triggered, target_class=target_class
    )


def test_clear_document_hypothesis(clear_document_image):
    result = composite.compute(clear_document_image, Thresholds())
    assert result.class_hypothesis is QualityClass.CLEAR
    assert result.cv_confidence > 0.5


def test_cropped_document_hypothesis(cropped_document_image):
    result = composite.compute(cropped_document_image, Thresholds())
    assert result.class_hypothesis is QualityClass.CONTENT_CUT


def test_blurred_document_hypothesis(blurred_document_image):
    result = composite.compute(blurred_document_image, Thresholds())
    assert result.class_hypothesis is QualityClass.UNCLEAR


def test_random_photo_hypothesis(random_photo_image):
    result = composite.compute(random_photo_image, Thresholds())
    assert result.class_hypothesis is QualityClass.RANDOM_IMAGE


def test_class4_override_beats_a_competing_triggered_axis():
    thresholds = Thresholds()
    axis_clip = _signal("edge_bbox", 0.0, False, QualityClass.CONTENT_CUT)
    axis_blur = _signal("blur_texture", 0.95, True, QualityClass.UNCLEAR)  # also triggered
    axis_bg = _signal("background_histogram", 0.95, True, QualityClass.RANDOM_IMAGE)

    result = composite.combine(axis_clip, axis_blur, axis_bg, thresholds)

    assert result.class_hypothesis is QualityClass.RANDOM_IMAGE


def test_below_threshold_background_signal_does_not_force_class4():
    thresholds = Thresholds()
    axis_clip = _signal("edge_bbox", 0.0, False, QualityClass.CONTENT_CUT)
    axis_blur = _signal("blur_texture", 0.0, False, QualityClass.UNCLEAR)
    # Triggered, but below the class4_cv_threshold -- must not win outright.
    axis_bg = _signal("background_histogram", 0.4, True, QualityClass.RANDOM_IMAGE)

    result = composite.combine(axis_clip, axis_blur, axis_bg, thresholds)

    assert result.class_hypothesis is QualityClass.CLEAR


def test_ambiguity_margin_caps_confidence_for_close_contenders():
    thresholds = Thresholds()
    axis_clip = _signal("edge_bbox", 0.80, True, QualityClass.CONTENT_CUT)
    # A close runner-up (within axis_ambiguity_margin) should cap the winning confidence,
    # forcing the decision hierarchy to escalate to the Vision-LLM fallback.
    axis_blur = _signal("blur_texture", 0.75, True, QualityClass.UNCLEAR)
    axis_bg = _signal("background_histogram", 0.0, False, QualityClass.RANDOM_IMAGE)

    result = composite.combine(axis_clip, axis_blur, axis_bg, thresholds)

    assert result.class_hypothesis is QualityClass.CONTENT_CUT
    assert result.cv_confidence < thresholds.ambiguity_threshold


def test_clean_untriggered_axes_do_not_trigger_ambiguity_cap():
    # Two near-zero, untriggered confidences are not a "close contest": the CLEAR hypothesis
    # must not have its confidence crushed by the ambiguity-margin logic (regression test for
    # the bug fixed during pipeline verification, see docquality/cv_heuristics/composite.py).
    thresholds = Thresholds()
    axis_clip = _signal("edge_bbox", 0.0, False, QualityClass.CONTENT_CUT)
    axis_blur = _signal("blur_texture", 0.03, False, QualityClass.UNCLEAR)
    axis_bg = _signal("background_histogram", 0.0, False, QualityClass.RANDOM_IMAGE)

    result = composite.combine(axis_clip, axis_blur, axis_bg, thresholds)

    assert result.class_hypothesis is QualityClass.CLEAR
    assert result.cv_confidence > 0.9
