"""Stratified label-reliability audit.

For each (source_dataset, derivation_method) pair in the manifest, draws a stratified random
sample and presents each image for a human approve/reject decision against its derived label.
Computes an empirical ``agreement_rate = agreed / audited`` per pair -- the actual, measured
reliability of that label source, as distinct from the a-priori ``label_confidence`` tier
assigned by the adapter. Both numbers are carried into the final validation report
(``eval/report.py``).

Usage:
    python -m eval.label_audit --manifest validation_data/manifest.csv
    python -m eval.label_audit --manifest validation_data/manifest.csv --responses-file responses.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from eval.manifest_schema import ManifestRow, load_manifest, write_manifest

DEFAULT_SAMPLE_SIZE = 30
# Class 4 sources get a larger sample given the specification's zero-tolerance requirement on
# that class -- ground-truth purity there is as consequential as the pipeline's own precision.
_LARGE_SAMPLE_SOURCES = {"places365", "agriculture_vision"}
LARGE_SAMPLE_SIZE = 50


def _sample_size_for(source_dataset: str) -> int:
    return LARGE_SAMPLE_SIZE if source_dataset in _LARGE_SAMPLE_SOURCES else DEFAULT_SAMPLE_SIZE


def _group_rows(rows: List[ManifestRow]) -> Dict[Tuple[str, str], List[int]]:
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row.source_dataset, row.derivation_method)].append(index)
    return groups


def _prompt_review(row: ManifestRow) -> bool:
    print(f"\n{row.filepath}")
    print(f"  source={row.source_dataset} derivation={row.derivation_method}")
    print(f"  native_label={row.native_label!r} -> mapped true_class={row.true_class}")
    answer = input("  Does the mapped class look correct? [Y/n]: ").strip().lower()
    return answer in ("", "y", "yes")


def run_audit(
    manifest_path: Path,
    responses: Optional[Dict[str, bool]] = None,
    seed: int = 0,
) -> dict:
    """Runs the stratified audit.

    If ``responses`` is given (a ``filepath -> bool`` map), the audit runs non-interactively --
    used for testing and for replaying a previously recorded review session. Otherwise each
    sampled image is prompted on the terminal.
    """
    rows = load_manifest(manifest_path, require_existing_files=False)
    groups = _group_rows(rows)
    rng = random.Random(seed)

    audit_report: Dict[str, dict] = {}
    for (source_dataset, derivation_method), indices in sorted(groups.items()):
        sample_size = min(_sample_size_for(source_dataset), len(indices))
        sampled_indices = rng.sample(indices, sample_size) if sample_size else []

        agreed = 0
        for idx in sampled_indices:
            row = rows[idx]
            agree = responses.get(row.filepath, True) if responses is not None else _prompt_review(row)
            rows[idx].audited = True
            if agree:
                agreed += 1

        agreement_rate = (agreed / sample_size) if sample_size else None
        audit_report[f"{source_dataset}::{derivation_method}"] = {
            "source_dataset": source_dataset,
            "derivation_method": derivation_method,
            "sample_size": sample_size,
            "agreed": agreed,
            "agreement_rate": agreement_rate,
        }

    write_manifest(rows, manifest_path)  # persists the `audited` flag back to the manifest
    return audit_report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="validation_data/manifest.csv")
    parser.add_argument(
        "--responses-file",
        default=None,
        help="JSON file mapping filepath -> true/false, for non-interactive replay",
    )
    parser.add_argument("--report-output", default="validation_data/label_audit_report.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    responses = None
    if args.responses_file:
        with open(args.responses_file, encoding="utf-8") as f:
            responses = json.load(f)

    report = run_audit(Path(args.manifest), responses=responses, seed=args.seed)

    report_path = Path(args.report_output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[label_audit] wrote report to {report_path}")
    for key, entry in report.items():
        rate = entry["agreement_rate"]
        rate_str = f"{rate:.2%}" if rate is not None else "n/a"
        print(f"  {key}: sampled={entry['sample_size']} agreement_rate={rate_str}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
