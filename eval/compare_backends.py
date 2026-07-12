"""Runs eval.run_validation once per configured LLM backend against the same manifest and emits
a single comparison table, so the best-performing backend/model combination can be selected once
real validation data is available (README.md, Section 5).

Usage:
    python -m eval.compare_backends --manifest validation_data/manifest.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from eval.run_validation import run_validation

DEFAULT_BACKENDS = ["mock", "api:anthropic", "local:Qwen/Qwen2-VL-2B-Instruct"]


def compare_backends(manifest_path: str, backends: List[str], output_dir: str) -> Path:
    comparison_rows = []
    for backend_spec in backends:
        try:
            report_dir = run_validation(manifest_path, backend_spec, output_dir)
        except Exception as exc:  # a single unavailable backend must not abort the comparison
            print(f"[compare_backends] skipping {backend_spec}: {exc}")
            continue

        with open(report_dir / "report.json", encoding="utf-8") as f:
            metrics = json.load(f)

        full = metrics["full_manifest"]
        per_class = full["per_class"]  # keys are strings after the JSON round-trip
        comparison_rows.append(
            {
                "backend": backend_spec,
                "class4_bypass_count": full["class4_bypass_count"],
                "class4_precision": per_class.get("4", {}).get("precision"),
                "class1_precision": per_class.get("1", {}).get("precision"),
                "class1_recall": per_class.get("1", {}).get("recall"),
                "class2_recall": per_class.get("2", {}).get("recall"),
                "class3_recall": per_class.get("3", {}).get("recall"),
                "mean_latency_seconds": full["latency"]["mean_seconds"],
                "decision_source_breakdown": full["decision_source_breakdown"],
            }
        )

    comparison_path = Path(output_dir) / "backend_comparison.json"
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison_rows, f, indent=2)

    print(f"[compare_backends] wrote comparison table to {comparison_path}")
    for row in comparison_rows:
        print(row)

    return comparison_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="validation_data/manifest.csv")
    parser.add_argument("--backends", nargs="+", default=DEFAULT_BACKENDS)
    parser.add_argument("--output-dir", default="validation_data/reports")
    args = parser.parse_args(argv)

    compare_backends(args.manifest, args.backends, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
