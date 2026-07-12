"""Unit tests for `DocQualityPipeline.classify_batch`.

Verifies that: (1) batching produces the same results as calling `classify()` per image, (2) a
backend exposing `classify_batch` is actually used via a single batched call rather than N
per-image calls, and (3) a per-item parse failure inside a batch only affects that one image
(routes to indeterminate) rather than discarding the rest of the batch.
"""

from docquality.pipeline import DocQualityPipeline
from docquality.schema import LLMResult, QualityClass, RoutingAction, Thresholds


class _BatchCountingBackend:
    """Always escalates (returns a low-confidence CV-agreeing guess isn't relevant here -- this
    backend is only exercised on images the CV layer already finds ambiguous)."""

    def __init__(self):
        self.name = "batch-counting"
        self.batch_call_count = 0
        self.single_call_count = 0

    def classify(self, image):
        self.single_call_count += 1
        return LLMResult(class_prediction=1, confidence_score=0.8, justification="single")

    def classify_batch(self, images):
        self.batch_call_count += 1
        return [
            LLMResult(class_prediction=1, confidence_score=0.8, justification="batched")
            for _ in images
        ]


class _PartialFailureBackend:
    name = "partial-failure"

    def classify(self, image):
        raise AssertionError("classify() should not be called when classify_batch is present")

    def classify_batch(self, images):
        # First item "fails" (None), rest succeed.
        results = [None]
        for _ in images[1:]:
            results.append(LLMResult(class_prediction=2, confidence_score=0.8, justification="ok"))
        return results


def test_batch_uses_classify_batch_not_per_image_loop(random_photo_image, cropped_document_image):
    # Force ambiguity so both images escalate to the LLM: use thresholds that make the CV layer
    # never resolve anything on its own.
    thresholds = Thresholds(ambiguity_threshold=1.1, class4_cv_threshold=1.1)
    backend = _BatchCountingBackend()
    pipeline = DocQualityPipeline(llm_backend=backend, thresholds=thresholds)

    results = pipeline.classify_batch([random_photo_image, cropped_document_image])

    assert len(results) == 2
    assert backend.batch_call_count == 1
    assert backend.single_call_count == 0


def test_batch_matches_per_image_classify(clear_document_image, random_photo_image):
    thresholds = Thresholds(ambiguity_threshold=1.1, class4_cv_threshold=1.1)
    backend = _BatchCountingBackend()
    pipeline = DocQualityPipeline(llm_backend=backend, thresholds=thresholds)

    batch_results = pipeline.classify_batch([clear_document_image, random_photo_image])
    single_results = [
        pipeline.classify(clear_document_image),
        pipeline.classify(random_photo_image),
    ]

    for batch_r, single_r in zip(batch_results, single_results):
        assert batch_r.final_class == single_r.final_class
        assert batch_r.routing_action == single_r.routing_action


def test_partial_batch_failure_only_affects_that_image(clear_document_image, random_photo_image):
    thresholds = Thresholds(ambiguity_threshold=1.1, class4_cv_threshold=1.1)
    backend = _PartialFailureBackend()
    pipeline = DocQualityPipeline(llm_backend=backend, thresholds=thresholds)

    results = pipeline.classify_batch([clear_document_image, random_photo_image])

    assert results[0].final_class is QualityClass.INDETERMINATE
    assert results[0].routing_action is RoutingAction.INDETERMINATE_REVIEW
    assert results[1].final_class is QualityClass.CONTENT_CUT
