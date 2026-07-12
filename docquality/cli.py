"""Command-line entrypoints for the document quality pipeline.

    docquality classify <path>              -- classify a single document upload
    docquality evaluate <manifest.csv>       -- run the pipeline over a validation manifest
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from docquality.io_utils import load_image
from docquality.pipeline import DocQualityPipeline


def _cmd_classify(args: argparse.Namespace) -> int:
    image = load_image(args.path)
    pipeline = DocQualityPipeline()
    result = pipeline.classify(image)

    output = {
        "path": args.path,
        "class": result.final_class.name,
        "confidence": round(result.confidence, 4),
        "routing_action": result.routing_action.name,
        "source": result.source,
        "justification": result.justification,
    }
    print(json.dumps(output, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    # Imported lazily so `docquality classify` never requires the evaluation harness's
    # dependencies (datasets, midv500, scikit-learn, ...) to be installed.
    from eval.run_validation import run_validation

    run_validation(manifest_path=args.manifest, backend=args.backend, output_dir=args.output_dir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docquality")
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_parser = subparsers.add_parser("classify", help="Classify a single document upload")
    classify_parser.add_argument("path", help="Path to a PNG, JPEG, or PDF file")
    classify_parser.set_defaults(func=_cmd_classify)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Run the pipeline over a validation manifest and produce a report"
    )
    evaluate_parser.add_argument("manifest", help="Path to the manifest CSV")
    evaluate_parser.add_argument(
        "--backend",
        default="mock",
        help="LLM backend to use: mock | api:anthropic | api:openai | local:<model_id>",
    )
    evaluate_parser.add_argument(
        "--output-dir", default="validation_data/reports", help="Directory to write report.md/report.json"
    )
    evaluate_parser.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
