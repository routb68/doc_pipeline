"""End-to-end pipeline smoke test using the mock LLM backend on all four synthetic fixtures.

The Class 4 assertion doubles as a regression guard for the specification's zero-tolerance
requirement: a random, non-document image must never receive a PASS routing action.
"""

from docquality.llm_backends.mock_backend import MockBackend
from docquality.pipeline import DocQualityPipeline
from docquality.schema import RoutingAction


def _classify(image):
    pipeline = DocQualityPipeline(llm_backend=MockBackend())
    return pipeline.classify(image)


def test_clear_document_routes_to_pass(clear_document_image):
    result = _classify(clear_document_image)
    assert result.routing_action is RoutingAction.PASS


def test_cropped_document_routes_to_flag(cropped_document_image):
    result = _classify(cropped_document_image)
    assert result.routing_action is RoutingAction.FLAG


def test_blurred_document_routes_to_denoise(blurred_document_image):
    result = _classify(blurred_document_image)
    assert result.routing_action is RoutingAction.DENOISE


def test_random_photo_routes_to_block(random_photo_image):
    result = _classify(random_photo_image)
    assert result.routing_action is RoutingAction.BLOCK


def test_random_photo_never_passes(random_photo_image):
    result = _classify(random_photo_image)
    assert result.routing_action is not RoutingAction.PASS
