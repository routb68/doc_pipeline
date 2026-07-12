"""Shared types for data-source adapters.

Every adapter pulls from a public dataset, maps its native annotation to the standard 4-class
schema, saves the image under a common output directory, and yields ``SourceRecord`` instances
that ``eval/build_manifest.py`` writes into the unified ``validation_data/manifest.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol


@dataclass
class SourceRecord:
    filepath: Path
    true_class: int  # 1-4
    source_dataset: str
    native_label: str
    label_confidence: str  # "high" | "medium" | "low"
    derivation_method: str


class SourceAdapter(Protocol):
    def fetch(self, limit: int, output_dir: Path) -> Iterator[SourceRecord]: ...
