"""Aggregates all four public data sources into the unified validation manifest.

Usage:
    python -m eval.build_manifest [--limit-per-source N] [--output validation_data]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from eval.manifest_schema import ManifestRow, write_manifest
from eval.sources import midv, places_agri, rvl_cdip, smartdoc_qa

DEFAULT_LIMIT_PER_SOURCE = 100

_ADAPTERS = [
    ("rvl_cdip", rvl_cdip.fetch),
    ("midv500 / midv2019", midv.fetch),
    ("smartdoc_qa", smartdoc_qa.fetch),
    ("places365 / agriculture_vision", places_agri.fetch),
]


def build_manifest(output_root: Path, limit_per_source: int = DEFAULT_LIMIT_PER_SOURCE) -> Path:
    images_dir = output_root / "images"
    manifest_path = output_root / "manifest.csv"

    rows: List[ManifestRow] = []
    for name, fetch_fn in _ADAPTERS:
        print(f"[build_manifest] fetching from {name} ...")
        source_count = 0
        for record in fetch_fn(limit_per_source, images_dir):
            rows.append(
                ManifestRow(
                    filepath=str(record.filepath),
                    true_class=record.true_class,
                    source_dataset=record.source_dataset,
                    native_label=record.native_label,
                    label_confidence=record.label_confidence,
                    derivation_method=record.derivation_method,
                )
            )
            source_count += 1
        print(f"[build_manifest] {name}: {source_count} images")

    write_manifest(rows, manifest_path)
    print(f"[build_manifest] wrote {len(rows)} rows to {manifest_path}")
    return manifest_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-source", type=int, default=DEFAULT_LIMIT_PER_SOURCE)
    parser.add_argument("--output", default="validation_data")
    args = parser.parse_args(argv)

    build_manifest(Path(args.output), args.limit_per_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
