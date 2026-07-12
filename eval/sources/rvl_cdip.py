"""Adapter for RVL-CDIP (Hugging Face: ``chainyo/rvl-cdip``) -> Class 1 (medium confidence).

Note: the original ``aharley/rvl_cdip`` repository uses a legacy dataset-loading-script format
that current `datasets` releases no longer execute ("Dataset scripts are no longer supported").
``chainyo/rvl-cdip`` is a parquet-based full copy of the same corpus and loads without issue.

Every image is assumed clean and legible by construction, since the corpus consists of scanned
business documents. That assumption is not verified per image -- hence the "medium" confidence
tier and the recommendation, in ``eval/label_audit.py``, to audit a stratified sample before
treating the mapping as ground truth: the source is drawn from the Legacy Tobacco Document
Library, which is known to contain some skewed, low-contrast, or handwritten historical scans
that would not actually clear a human's Class 1 bar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from eval.sources.base import SourceRecord

SOURCE_NAME = "rvl_cdip"

_LABEL_NAMES = [
    "letter", "form", "email", "handwritten", "advertisement", "scientific_report",
    "scientific_publication", "specification", "file_folder", "news_article", "budget",
    "invoice", "presentation", "questionnaire", "resume", "memo",
]


def fetch(limit: int, output_dir: Path) -> Iterator[SourceRecord]:
    from datasets import load_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("chainyo/rvl-cdip", split="test", streaming=True)

    count = 0
    for example in dataset:
        if count >= limit:
            break

        image = example["image"].convert("RGB")
        label_index = example["label"]
        native_label = _LABEL_NAMES[label_index] if label_index < len(_LABEL_NAMES) else str(label_index)

        filepath = output_dir / f"{SOURCE_NAME}_{count:05d}.png"
        image.save(filepath)

        yield SourceRecord(
            filepath=filepath,
            true_class=1,
            source_dataset=SOURCE_NAME,
            native_label=native_label,
            label_confidence="medium",
            derivation_method="assumed_by_construction",
        )
        count += 1
