"""Runs the full pipeline over a validation manifest and produces the structured report.

Usage:
    python -m eval.run_validation --manifest validation_data/manifest.csv --backend mock
    python -m eval.run_validation --manifest validation_data/manifest.csv \\
        --backend local:Qwen/Qwen2-VL-2B-Instruct --batch-size 8
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional

from docquality.io_utils import load_image
from docquality.llm_backends.api_backend import ApiBackend
from docquality.llm_backends.ensemble_backend import EnsembleBackend
from docquality.llm_backends.gemma_backend import GemmaBackend
from docquality.llm_backends.local_backend import LocalBackend
from docquality.llm_backends.mock_backend import MockBackend
from docquality.llm_backends.smolvlm_backend import SmolVLMBackend
from docquality.pipeline import DocQualityPipeline
from eval.manifest_schema import load_manifest
from eval.metrics import Prediction, compute_all_metrics
from eval.report import write_report

DEFAULT_BATCH_SIZE = 8


def build_backend(backend_spec: str):
    if backend_spec == "mock":
        return MockBackend()
    if backend_spec.startswith("api:"):
        return ApiBackend(provider=backend_spec.split(":", 1)[1])
    if backend_spec == "smolvlm":
        return SmolVLMBackend()
    if backend_spec.startswith("smolvlm:"):
        return SmolVLMBackend(model_id=backend_spec.split(":", 1)[1])
    if backend_spec == "gemma":
        return GemmaBackend()
    if backend_spec.startswith("gemma:"):
        return GemmaBackend(model_id=backend_spec.split(":", 1)[1])
    if backend_spec.startswith("local:"):
        return LocalBackend(model_id=backend_spec.split(":", 1)[1])
    if backend_spec.startswith("ensemble:"):
        # e.g. "ensemble:mock,api:anthropic,local:Qwen/Qwen2-VL-2B-Instruct" -- resource-intensive
        # and opt-in only; see docquality/llm_backends/ensemble_backend.py for the tradeoffs.
        member_specs = backend_spec[len("ensemble:") :].split(",")
        return EnsembleBackend([build_backend(spec) for spec in member_specs])
    raise ValueError(f"unknown backend spec: {backend_spec!r}")


def run_validation(
    manifest_path: str,
    backend: str = "mock",
    output_dir: str = "validation_data/reports",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Path:
    rows = load_manifest(Path(manifest_path))
    llm_backend = build_backend(backend)
    pipeline = DocQualityPipeline(llm_backend=llm_backend)

    predictions: List[Prediction] = []
    for batch_start in range(0, len(rows), batch_size):
        batch_rows = rows[batch_start : batch_start + batch_size]
        images = [load_image(row.filepath) for row in batch_rows]

        start = time.perf_counter()
        results = pipeline.classify_batch(images)
        batch_latency = time.perf_counter() - start
        per_image_latency = batch_latency / len(batch_rows)

        for row, result in zip(batch_rows, results):
            predictions.append(Prediction(row=row, result=result, latency_seconds=per_image_latency))

    metrics = compute_all_metrics(predictions)

    safe_name = llm_backend.name.replace(":", "_").replace("/", "_")
    report_dir = Path(output_dir) / safe_name
    write_report(metrics, report_dir, backend_name=llm_backend.name)
    print(f"[run_validation] {llm_backend.name}: wrote report to {report_dir}")
    return report_dir


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="validation_data/manifest.csv")
    parser.add_argument("--backend", default="mock")
    parser.add_argument("--output-dir", default="validation_data/reports")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Images per batch sent to the Vision-LLM fallback (only images the CV layer "
        "escalates are actually sent; see docquality/pipeline.py's classify_batch)",
    )
    args = parser.parse_args(argv)

    run_validation(args.manifest, args.backend, args.output_dir, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
