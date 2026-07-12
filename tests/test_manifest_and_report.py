"""Tests for the manifest loader/writer and the metrics/report pipeline.

Builds a small in-memory manifest and a set of fake ``ClassificationResult`` predictions (no
real images or LLM calls involved) to verify that ``eval.metrics``/``eval.report`` produce every
required section, and that a forced Class 4 false positive is correctly flagged as a hard
failure -- the one metric the specification treats as non-negotiable.
"""

from __future__ import annotations

import json

import pytest

from docquality.schema import ClassificationResult, CVResult, QualityClass, route_for
from eval.manifest_schema import ManifestRow, load_manifest, write_manifest
from eval.metrics import Prediction, compute_all_metrics
from eval.report import write_report

EMPTY_CV_RESULT = CVResult(axis_signals={}, class_hypothesis=QualityClass.CLEAR, cv_confidence=1.0)


def _make_result(final_class: QualityClass, confidence: float, source: str = "cv") -> ClassificationResult:
    return ClassificationResult(
        final_class=final_class,
        confidence=confidence,
        routing_action=route_for(final_class),
        source=source,
        cv_result=EMPTY_CV_RESULT,
        justification="synthetic test result",
    )


def _make_row(path: str, true_class: int, source_dataset: str = "rvl_cdip", confidence: str = "high") -> ManifestRow:
    return ManifestRow(
        filepath=path,
        true_class=true_class,
        source_dataset=source_dataset,
        native_label="synthetic",
        label_confidence=confidence,
        derivation_method="assumed_by_construction",
    )


def test_manifest_write_and_load_roundtrip(tmp_path):
    image_path = tmp_path / "img.png"
    image_path.write_bytes(b"fake")
    manifest_path = tmp_path / "manifest.csv"

    rows = [_make_row(str(image_path), 1)]
    write_manifest(rows, manifest_path)
    loaded = load_manifest(manifest_path)

    assert len(loaded) == 1
    assert loaded[0].true_class == 1
    assert loaded[0].label_confidence == "high"


def test_manifest_rejects_out_of_range_class(tmp_path):
    manifest_path = tmp_path / "bad_manifest.csv"
    manifest_path.write_text(
        "filepath,true_class,source_dataset,native_label,label_confidence,derivation_method,audited\n"
        "some_file.png,9,rvl_cdip,letter,medium,assumed_by_construction,False\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(manifest_path, require_existing_files=False)


def _build_all_correct_predictions():
    predictions = []
    for cls_value in (1, 2, 3, 4):
        cls = QualityClass(cls_value)
        row = _make_row(f"{cls.name}.png", cls_value)
        result = _make_result(cls, confidence=0.95)
        predictions.append(Prediction(row=row, result=result, latency_seconds=0.01))
    return predictions


def test_metrics_report_all_sections_present_and_class4_precision_perfect():
    predictions = _build_all_correct_predictions()
    metrics = compute_all_metrics(predictions)

    for key in (
        "full_manifest",
        "high_confidence_label_subset",
        "per_source_breakdown",
        "failure_mode_examples",
        "class_pair_submatrices",
    ):
        assert key in metrics

    full = metrics["full_manifest"]
    assert full["class4_bypass_count"] == 0
    assert full["per_class"][4]["precision"] == pytest.approx(1.0)


def test_class4_false_positive_is_flagged_as_bypass():
    predictions = _build_all_correct_predictions()
    # Inject a Class 4 ground-truth document that the pipeline incorrectly passed as Class 1 --
    # this must surface as a nonzero bypass count, the specification's one hard-failure signal.
    bad_row = _make_row("bad_random_image.png", true_class=4)
    bad_result = _make_result(QualityClass.CLEAR, confidence=0.8)
    predictions.append(Prediction(row=bad_row, result=bad_result, latency_seconds=0.01))

    metrics = compute_all_metrics(predictions)

    # A missed Class 4 detection (predicted as a valid document class) is a Class 4 *recall*
    # failure, not a precision failure -- precision only concerns documents the pipeline actually
    # labeled Class 4. The bypass count is the metric the specification treats as the hard gate.
    assert metrics["full_manifest"]["class4_bypass_count"] == 1
    assert metrics["full_manifest"]["per_class"][4]["recall"] < 1.0


def test_report_writes_json_and_markdown_with_bypass_hard_failure_flagged(tmp_path):
    predictions = _build_all_correct_predictions()
    bad_row = _make_row("bad_random_image.png", true_class=4)
    bad_result = _make_result(QualityClass.CLEAR, confidence=0.8)
    predictions.append(Prediction(row=bad_row, result=bad_result, latency_seconds=0.01))

    metrics = compute_all_metrics(predictions)
    write_report(metrics, tmp_path, backend_name="mock")

    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.md").exists()

    with open(tmp_path / "report.json", encoding="utf-8") as f:
        reloaded = json.load(f)
    assert reloaded["full_manifest"]["class4_bypass_count"] == 1

    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "HARD FAILURE" in markdown
