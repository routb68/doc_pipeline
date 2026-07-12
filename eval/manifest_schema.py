"""Ground-truth manifest schema, writer, and loader.

The manifest aggregates ``SourceRecord`` rows from every data-source adapter (``eval/sources/``)
into one CSV. The loader validates every row strictly: a malformed row raises rather than being
silently skipped, since a silent skip would corrupt the precision/recall counts computed
downstream by ``eval/metrics.py``.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

_VALID_CLASSES = {1, 2, 3, 4}
_VALID_CONFIDENCE_TIERS = {"high", "medium", "low"}

COLUMNS = [
    "filepath",
    "true_class",
    "source_dataset",
    "native_label",
    "label_confidence",
    "derivation_method",
    "audited",
]


@dataclass
class ManifestRow:
    filepath: str
    true_class: int
    source_dataset: str
    native_label: str
    label_confidence: str
    derivation_method: str
    audited: bool = False


def write_manifest(rows: List[ManifestRow], manifest_path: Path) -> None:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def load_manifest(manifest_path: Path, require_existing_files: bool = True) -> List[ManifestRow]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    rows: List[ManifestRow] = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line_number, raw_row in enumerate(reader, start=2):
            rows.append(_parse_row(raw_row, manifest_path, line_number, require_existing_files))
    return rows


def _parse_row(
    raw_row: dict, manifest_path: Path, line_number: int, require_existing_files: bool
) -> ManifestRow:
    try:
        true_class = int(raw_row["true_class"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            f"{manifest_path}:{line_number}: invalid true_class: {raw_row.get('true_class')!r}"
        ) from exc
    if true_class not in _VALID_CLASSES:
        raise ValueError(f"{manifest_path}:{line_number}: true_class out of range 1-4: {true_class}")

    label_confidence = raw_row.get("label_confidence", "")
    if label_confidence not in _VALID_CONFIDENCE_TIERS:
        raise ValueError(
            f"{manifest_path}:{line_number}: invalid label_confidence: {label_confidence!r}"
        )

    filepath = raw_row.get("filepath", "")
    if require_existing_files and not Path(filepath).exists():
        raise ValueError(f"{manifest_path}:{line_number}: filepath does not exist: {filepath}")

    return ManifestRow(
        filepath=filepath,
        true_class=true_class,
        source_dataset=raw_row.get("source_dataset", ""),
        native_label=raw_row.get("native_label", ""),
        label_confidence=label_confidence,
        derivation_method=raw_row.get("derivation_method", ""),
        audited=str(raw_row.get("audited", "False")).strip().lower() in ("true", "1", "yes"),
    )
