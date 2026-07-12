"""Computes all validation metrics from a set of ground-truth/prediction pairs.

A single blended accuracy figure is deliberately avoided (see README.md, Section 5): metrics are
computed per class independently, plus a set of global diagnostics (confusion matrix,
indeterminate-bucket composition, calibration, decision-source attribution). Every metric is
computed twice by the caller (``compute_all_metrics``) -- once over the full manifest and once
restricted to high-confidence-label rows -- so a metric shortfall can be traced to a pipeline
defect versus a ground-truth-labeling artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from docquality.schema import ClassificationResult
from eval.manifest_schema import ManifestRow

ALL_CLASSES = (1, 2, 3, 4)
_CLASS_NAMES = {
    1: "Clear and Readable",
    2: "Content Cut",
    3: "Unclear/Unreadable",
    4: "Random Image",
}


@dataclass
class Prediction:
    row: ManifestRow
    result: ClassificationResult
    latency_seconds: float


def _predicted_label(pred: Prediction) -> int:
    """0 represents the indeterminate outcome for confusion-matrix purposes."""
    return pred.result.final_class.value


def _class_score(pred: Prediction, target_class: int) -> float:
    """Proxy one-vs-rest score for ROC/PR-AUC.

    The pipeline reports a single confidence for its predicted class only, not a full
    per-class score vector, so the score for every non-predicted class is treated as 0.0. This
    is an approximation the report calls out explicitly rather than presenting as a true
    multi-class probability distribution.
    """
    return pred.result.confidence if _predicted_label(pred) == target_class else 0.0


def per_class_precision_recall(predictions: List[Prediction]) -> Dict[int, dict]:
    if not predictions:
        return {
            cls: {"class_name": _CLASS_NAMES[cls], "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            for cls in ALL_CLASSES
        }

    y_true = [p.row.true_class for p in predictions]
    y_pred = [_predicted_label(p) for p in predictions]

    labels = list(ALL_CLASSES)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    return {
        cls: {
            "class_name": _CLASS_NAMES[cls],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, cls in enumerate(labels)
    }


def confusion(predictions: List[Prediction]) -> Dict[str, object]:
    y_true = [p.row.true_class for p in predictions] or [1]
    y_pred = [_predicted_label(p) for p in predictions] or [1]

    labels = [0] + list(ALL_CLASSES)  # 0 = indeterminate
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": matrix.tolist()}


def class_pair_submatrix(predictions: List[Prediction], class_a: int, class_b: int) -> Dict[str, object]:
    subset = [p for p in predictions if p.row.true_class in (class_a, class_b)]
    labels = [class_a, class_b]
    if not subset:
        return {"labels": labels, "matrix": [[0, 0], [0, 0]]}

    y_true = [p.row.true_class for p in subset]
    y_pred = [_predicted_label(p) for p in subset]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": matrix.tolist()}


def class4_bypass_count(predictions: List[Prediction]) -> int:
    """Documents whose ground truth is Class 4 (non-document) but which the pipeline assigned a
    valid document class (1-3) -- i.e. would have been forwarded toward OCR/extraction. Per the
    specification this count must equal 0.
    """
    return sum(1 for p in predictions if p.row.true_class == 4 and _predicted_label(p) in (1, 2, 3))


def indeterminate_bucket_composition(predictions: List[Prediction]) -> Dict[str, object]:
    indeterminate = [p for p in predictions if _predicted_label(p) == 0]
    composition: Dict[int, int] = {cls: 0 for cls in ALL_CLASSES}
    for p in indeterminate:
        composition[p.row.true_class] += 1
    return {"bucket_size": len(indeterminate), "true_class_composition": composition}


def decision_source_breakdown(predictions: List[Prediction]) -> Dict[str, int]:
    breakdown: Dict[str, int] = {}
    for p in predictions:
        breakdown[p.result.source] = breakdown.get(p.result.source, 0) + 1
    return breakdown


def roc_pr_auc_per_class(predictions: List[Prediction]) -> Dict[int, dict]:
    result = {}
    for cls in ALL_CLASSES:
        y_true = [1 if p.row.true_class == cls else 0 for p in predictions]
        y_score = [_class_score(p, cls) for p in predictions]

        entry: Dict[str, Optional[float]] = {}
        # Depending on the sklearn version, an undefined score (only one class present in
        # y_true) either raises ValueError or returns nan with a warning -- normalize both to
        # None so the report renders "n/a" rather than a literal "nan".
        try:
            roc_auc = float(roc_auc_score(y_true, y_score))
            entry["roc_auc"] = roc_auc if not np.isnan(roc_auc) else None
        except ValueError:
            entry["roc_auc"] = None
        try:
            pr_auc = float(average_precision_score(y_true, y_score))
            entry["pr_auc"] = pr_auc if not np.isnan(pr_auc) else None
        except ValueError:
            entry["pr_auc"] = None
        result[cls] = entry
    return result


def expected_calibration_error(predictions: List[Prediction], num_bins: int = 10) -> Dict[int, Optional[float]]:
    """Per-class Expected Calibration Error.

    Bins predictions where ``final_class == cls`` by confidence, and compares the mean
    confidence in each bin to the empirical accuracy (``true_class == cls``) in that bin.
    """
    result: Dict[int, Optional[float]] = {}
    for cls in ALL_CLASSES:
        cls_preds = [p for p in predictions if _predicted_label(p) == cls]
        if not cls_preds:
            result[cls] = None
            continue

        bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
        total = len(cls_preds)
        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            bin_preds = [
                p for p in cls_preds if lo <= p.result.confidence < hi or (hi == 1.0 and p.result.confidence == 1.0)
            ]
            if not bin_preds:
                continue
            mean_confidence = float(np.mean([p.result.confidence for p in bin_preds]))
            accuracy = float(np.mean([1.0 if p.row.true_class == cls else 0.0 for p in bin_preds]))
            ece += (len(bin_preds) / total) * abs(mean_confidence - accuracy)
        result[cls] = ece
    return result


def latency_stats(predictions: List[Prediction]) -> Dict[str, float]:
    latencies = [p.latency_seconds for p in predictions]
    if not latencies:
        return {"mean_seconds": 0.0, "p95_seconds": 0.0}
    arr = np.array(latencies)
    return {"mean_seconds": float(arr.mean()), "p95_seconds": float(np.percentile(arr, 95))}


def per_source_breakdown(predictions: List[Prediction]) -> Dict[str, dict]:
    sources = sorted({p.row.source_dataset for p in predictions})
    return {source: per_class_precision_recall([p for p in predictions if p.row.source_dataset == source]) for source in sources}


def failure_mode_examples(predictions: List[Prediction]) -> Dict[int, Optional[dict]]:
    """Picks one concrete failure example per class: the highest-confidence misclassification
    for that ground-truth class if one exists, otherwise the lowest-confidence correct
    classification (the closest call).
    """
    examples: Dict[int, Optional[dict]] = {}
    for cls in ALL_CLASSES:
        cls_preds = [p for p in predictions if p.row.true_class == cls]
        misclassified = [p for p in cls_preds if _predicted_label(p) != cls]

        if misclassified:
            worst = max(misclassified, key=lambda p: p.result.confidence)
        elif cls_preds:
            worst = min(cls_preds, key=lambda p: p.result.confidence)
        else:
            worst = None

        if worst is None:
            examples[cls] = None
            continue

        examples[cls] = {
            "filepath": worst.row.filepath,
            "true_class": worst.row.true_class,
            "predicted_class": _predicted_label(worst),
            "confidence": worst.result.confidence,
            "source": worst.result.source,
            "justification": worst.result.justification,
            "cv_axis_trace": {
                name: {"confidence": s.confidence, "triggered": s.triggered, "detail": s.detail}
                for name, s in worst.result.cv_result.axis_signals.items()
            },
        }
    return examples


def compute_all_metrics(predictions: List[Prediction]) -> Dict[str, object]:
    high_confidence_predictions = [p for p in predictions if p.row.label_confidence == "high"]

    def _slice(preds: List[Prediction]) -> Dict[str, object]:
        return {
            "per_class": per_class_precision_recall(preds),
            "confusion_matrix": confusion(preds),
            "class4_bypass_count": class4_bypass_count(preds),
            "indeterminate_bucket": indeterminate_bucket_composition(preds),
            "decision_source_breakdown": decision_source_breakdown(preds),
            "roc_pr_auc": roc_pr_auc_per_class(preds),
            "calibration_ece": expected_calibration_error(preds),
            "latency": latency_stats(preds),
            "sample_size": len(preds),
        }

    return {
        "full_manifest": _slice(predictions),
        "high_confidence_label_subset": _slice(high_confidence_predictions),
        "per_source_breakdown": per_source_breakdown(predictions),
        "failure_mode_examples": failure_mode_examples(predictions),
        "class_pair_submatrices": {
            f"{a}_vs_{b}": class_pair_submatrix(predictions, a, b)
            for i, a in enumerate(ALL_CLASSES)
            for b in ALL_CLASSES[i + 1 :]
        },
    }
