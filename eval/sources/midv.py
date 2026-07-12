"""Adapter for MIDV-500 (individual document zips, downloaded directly) -> Classes 1, 2, 3.

Ground truth for each frame is a document quadrangle (four corner coordinates, e.g.
``01_alb_id/ground_truth/CA/CA01_01.json``: ``{"quad": [[x, y], ...]}``), matched against a
same-stem frame image under the parallel ``images/`` tree.

Design notes, revised after inspecting the real dataset (see README.md, Section 4, for the
substitutions made here versus the original plan):

- The ``midv500`` pip package's ``download_dataset()`` only supports downloading the ENTIRE
  corpus (all 50 document types for MIDV-500, another 50 for MIDV-2019, "all" downloads both) --
  there is no way to bound it by frame count. A single document zip was found to be ~657MB for
  300 frames; the full corpus is on the order of tens of gigabytes. This adapter instead
  downloads a small, configurable number of individual document zips directly via HTTP/FTP,
  bypassing the package's all-or-nothing downloader, since a single document zip already
  contains far more frames (300) than this source's manifest budget requires.
- The real MIDV-500 condition folders are named ``CA``, ``CS``, ``HA``, ``HS``, ``KA``, ``KS``,
  ``PA``, ``PS``, ``TA``, ``TS`` -- not the ``TS4``/``TS5`` "distorted condition" naming
  originally assumed, and the ground-truth JSON carries no distortion/lighting metadata. Rather
  than guess at undocumented folder semantics, Class 3 (blur/unclear) is instead derived by
  running this project's own blur-detection axis (``docquality.cv_heuristics.blur_texture``)
  directly against each frame's pixel content.

Mapping rules:

- Quadrangle extends beyond, or is flush against, the frame bounds by more than
  ``clip_margin_fraction`` -> Class 2. The quadrangle itself is genuine annotated ground truth
  (high confidence); only the clipping-threshold choice is a judgment call, so borderline cases
  are downgraded to medium confidence. ``derivation_method="geometric_derivation"``.
- Otherwise, if the frame triggers this project's own blur-detection axis -> Class 3.
  ``derivation_method="cv_heuristic_self_label"``, ``label_confidence="low"``: this label is
  *not* independently sourced -- it is produced by the same heuristic the pipeline itself uses,
  which is a materially weaker evidentiary basis than an externally annotated distortion tag
  (contrast with ``eval/sources/smartdoc_qa.py``'s explicit, human-authored distortion labels).
  It is retained anyway to add volume and capture-condition diversity to the Class 3 sample, but
  the report's full-vs-high-confidence-subset split (see README.md, Section 5) is exactly the
  mechanism designed to keep this weaker evidence from masking pipeline errors.
- Neither triggers -> Class 1, ``label_confidence="medium"`` (the quadrangle evidence is solid;
  the absence of a blur trigger is heuristic-derived, not independently confirmed).
- MIDV-500 contributes no Class 4 examples; none are yielded for that class.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2

from docquality.cv_heuristics.blur_texture import compute as compute_blur_axis
from docquality.schema import Thresholds
from eval.sources.base import SourceRecord

SOURCE_NAME = "midv500"

_FTP_BASE = "ftp://smartengines.com/midv-500/dataset/"
# A handful of document types, chosen only for variety across document layouts -- any subset
# works equally well since Class 2/3 ground truth is derived from frame content, not document type.
_DEFAULT_DOCUMENT_FILES = ["01_alb_id.zip", "02_aut_drvlic_new.zip"]


def _quad_clipping_index(quad: List[List[float]], image_shape: Tuple[int, ...]) -> float:
    height, width = image_shape[:2]
    shorter_dim = min(height, width)
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    margin_left, margin_top = min(xs), min(ys)
    margin_right, margin_bottom = width - max(xs), height - max(ys)
    min_margin = min(margin_left, margin_top, margin_right, margin_bottom)
    return (min_margin / shorter_dim) if shorter_dim else 0.0


def _download_and_extract(document_files: List[str], dataset_root: Path) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    for filename in document_files:
        doc_dir = dataset_root / filename.replace(".zip", "")
        if doc_dir.exists():
            continue

        zip_path = dataset_root / filename
        urllib.request.urlretrieve(_FTP_BASE + filename, str(zip_path))
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dataset_root)
        zip_path.unlink()


def _iter_frame_and_ground_truth_paths(dataset_root: Path):
    for image_path in sorted(dataset_root.rglob("*.tif")):
        if "/images/" not in image_path.as_posix() or image_path.parent.name == "images":
            # Skip the single whole-document reference image directly under images/ (e.g.
            # 01_alb_id/images/01_alb_id.tif) -- only per-frame condition-folder images are used.
            continue
        ground_truth_path = (
            image_path.parent.parent.parent / "ground_truth" / image_path.parent.name / f"{image_path.stem}.json"
        )
        if ground_truth_path.exists():
            yield image_path, ground_truth_path


def fetch(
    limit: int,
    output_dir: Path,
    dataset_root: Optional[Path] = None,
    document_files: Optional[List[str]] = None,
) -> Iterator[SourceRecord]:
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = dataset_root or (output_dir / "_midv500_raw")
    document_files = document_files or _DEFAULT_DOCUMENT_FILES

    _download_and_extract(document_files, dataset_root)

    thresholds = Thresholds()
    count = 0
    for image_path, ground_truth_path in _iter_frame_and_ground_truth_paths(dataset_root):
        if count >= limit:
            break

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        with open(ground_truth_path, encoding="utf-8") as f:
            gt = json.load(f)
        quad = gt.get("quad")
        if not quad:
            continue

        clipping_index = _quad_clipping_index(quad, image.shape)

        if clipping_index < thresholds.clip_margin_fraction:
            true_class = 2
            label_confidence = (
                "high" if clipping_index < thresholds.clip_margin_fraction / 2 else "medium"
            )
            derivation_method = "geometric_derivation"
            native_label = f"quad_clipping_index={clipping_index:.4f}"
        else:
            blur_axis = compute_blur_axis(image, thresholds)
            if blur_axis.triggered:
                true_class = 3
                label_confidence = "low"
                derivation_method = "cv_heuristic_self_label"
                native_label = f"blur_axis_confidence={blur_axis.confidence:.4f}"
            else:
                true_class = 1
                label_confidence = "medium"
                derivation_method = "geometric_derivation"
                native_label = f"quad_clipping_index={clipping_index:.4f}"

        out_path = output_dir / f"{SOURCE_NAME}_{count:05d}.png"
        cv2.imwrite(str(out_path), image)

        yield SourceRecord(
            filepath=out_path,
            true_class=true_class,
            source_dataset=SOURCE_NAME,
            native_label=native_label,
            label_confidence=label_confidence,
            derivation_method=derivation_method,
        )
        count += 1
