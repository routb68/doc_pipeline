"""Renders the structured validation report (``report.json`` and ``report.md``) from computed
metrics, matching the specification's requirement for a structured log file containing per-class
metric tables, a total pipeline confusion matrix, and a narrative summary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

_CLASS_NAMES = {
    0: "Indeterminate",
    1: "Clear and Readable",
    2: "Content Cut",
    3: "Unclear/Unreadable",
    4: "Random Image",
}


def write_report(metrics: Dict[str, object], output_dir: Path, backend_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    (output_dir / "report.md").write_text(_render_markdown(metrics, backend_name), encoding="utf-8")


def _render_per_class_table(per_class: dict) -> str:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for cls, entry in sorted(per_class.items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"| {cls} — {entry['class_name']} | {entry['precision']:.3f} | {entry['recall']:.3f} "
            f"| {entry['f1']:.3f} | {entry['support']} |"
        )
    return "\n".join(lines)


def _render_confusion_matrix(confusion_result: dict) -> str:
    labels = confusion_result["labels"]
    matrix = confusion_result["matrix"]
    header = "| True / Pred | " + " | ".join(_CLASS_NAMES[l] for l in labels) + " |"
    separator = "|---" * (len(labels) + 1) + "|"
    lines = [header, separator]
    for true_label, row in zip(labels, matrix):
        lines.append(f"| {_CLASS_NAMES[true_label]} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _render_slice(title: str, slice_metrics: dict) -> str:
    parts = [f"### {title}", "", f"Sample size: {slice_metrics['sample_size']}", ""]

    parts.append("**Per-class precision / recall / F1**\n")
    parts.append(_render_per_class_table(slice_metrics["per_class"]))
    parts.append("")

    parts.append("**Confusion matrix**\n")
    parts.append(_render_confusion_matrix(slice_metrics["confusion_matrix"]))
    parts.append("")

    class4_bypass = slice_metrics["class4_bypass_count"]
    bypass_flag = "PASS" if class4_bypass == 0 else "**HARD FAILURE**"
    parts.append(f"**Class 4 bypass count:** {class4_bypass} ({bypass_flag} — must equal 0)\n")

    indeterminate = slice_metrics["indeterminate_bucket"]
    parts.append(
        f"**Indeterminate bucket:** {indeterminate['bucket_size']} documents, "
        f"true-class composition: {indeterminate['true_class_composition']}\n"
    )

    parts.append(f"**Decision-source breakdown:** {slice_metrics['decision_source_breakdown']}\n")
    parts.append(
        f"**Latency:** mean={slice_metrics['latency']['mean_seconds']:.4f}s, "
        f"p95={slice_metrics['latency']['p95_seconds']:.4f}s\n"
    )

    parts.append(
        "**ROC-AUC / PR-AUC per class (one-vs-rest; approximate — see the scoring note in "
        "eval/metrics.py)**\n"
    )
    for cls, entry in sorted(slice_metrics["roc_pr_auc"].items(), key=lambda kv: int(kv[0])):
        roc = entry["roc_auc"]
        pr = entry["pr_auc"]
        roc_str = f"{roc:.3f}" if roc is not None else "n/a"
        pr_str = f"{pr:.3f}" if pr is not None else "n/a"
        parts.append(f"- Class {cls}: ROC-AUC={roc_str}, PR-AUC={pr_str}")
    parts.append("")

    parts.append("**Expected Calibration Error per class**\n")
    for cls, ece in sorted(slice_metrics["calibration_ece"].items(), key=lambda kv: int(kv[0])):
        ece_str = f"{ece:.4f}" if ece is not None else "n/a"
        parts.append(f"- Class {cls}: ECE={ece_str}")
    parts.append("")

    return "\n".join(parts)


def _render_markdown(metrics: Dict[str, object], backend_name: str) -> str:
    parts = [
        "# Document Quality Pipeline — Validation Report",
        "",
        f"LLM backend: `{backend_name}`",
        "",
        "A single blended accuracy figure is deliberately omitted; see README.md, Section 5, for "
        "why metrics are reported per class rather than averaged into one number.",
        "",
        "## Full Aggregated Manifest",
        "",
        _render_slice("Full manifest (all sources, all confidence tiers)", metrics["full_manifest"]),
        "## High-Confidence-Label Subset",
        "",
        _render_slice(
            "High-confidence-label subset (label_confidence == 'high' only)",
            metrics["high_confidence_label_subset"],
        ),
        "## Per-Source Breakdown",
        "",
    ]

    for source, per_class in sorted(metrics["per_source_breakdown"].items()):
        parts.append(f"### {source}\n")
        parts.append(_render_per_class_table(per_class))
        parts.append("")

    parts.append("## Class-Pair Confusion Sub-Matrices\n")
    for pair_name, submatrix in sorted(metrics["class_pair_submatrices"].items()):
        parts.append(f"**{pair_name}** — labels={submatrix['labels']}, matrix={submatrix['matrix']}\n")

    parts.append("## Failure-Mode Examples (one per class)\n")
    for cls, example in sorted(metrics["failure_mode_examples"].items(), key=lambda kv: int(kv[0])):
        if example is None:
            parts.append(f"- Class {cls}: no examples available in this manifest\n")
            continue
        parts.append(
            f"- **Class {cls}** — `{example['filepath']}`: predicted class "
            f"{example['predicted_class']} at confidence {example['confidence']:.3f} "
            f"(source={example['source']}). {example['justification']}"
        )
    parts.append("")

    return "\n".join(parts)
