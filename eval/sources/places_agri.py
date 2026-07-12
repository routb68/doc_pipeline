"""Adapter for Places365 (Hugging Face) -> Class 4 (high confidence).

Originally scoped to combine Places365 with Agriculture-Vision aerial farmland imagery (the
latter's example wording matches the specification's Class 4 examples, "outdoor farm photos",
almost exactly). In practice, every publicly available Hugging Face mirror of Agriculture-Vision
tried during data collection turned out to be unusable for this purpose:
``shi-labs/Agriculture-Vision``'s streaming order is dominated by segmentation masks rather than
the underlying RGB photos (confirmed by scanning 2,000 consecutive stream records without a
single non-mask entry), and ``mohanty/PlantVillage`` -- considered as a fallback farm-image
source -- exposes only caption text in its default streaming config, not image data.

Places365 alone is retained instead: it is curated to exclude document/text imagery entirely,
and its 365 scene categories already include farm-adjacent classes (barn, orchard, corn_field,
pasture, and similar), so the "outdoor" character the specification's Class 4 examples describe
is still represented even without a dedicated agriculture-specific source. Every image is mapped
to Class 4. Because Class 4 is the specification's zero-tolerance, 100%-precision class, this
source receives the largest audit sample of any source in ``eval/label_audit.py``: any
contamination here (e.g. a stray photographed document slipping into a scene dataset) would
silently corrupt the one metric the specification treats as non-negotiable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from eval.sources.base import SourceRecord

SOURCE_NAME_PLACES = "places365"

# torch-uncertainty/Places365 (the original candidate) took several minutes to yield even a
# single streamed example during data-collection trials; this pre-resized 256px mirror streams
# immediately and carries the same {image, label} schema.
_HF_DATASET_ID = "ljnlonoljpiljm/places365-256px"


def fetch(limit: int, output_dir: Path) -> Iterator[SourceRecord]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if limit <= 0:
        return

    from datasets import load_dataset

    dataset = load_dataset(_HF_DATASET_ID, split="train", streaming=True)
    count = 0
    for example in dataset:
        if count >= limit:
            break

        image = example["image"].convert("RGB")
        filepath = output_dir / f"{SOURCE_NAME_PLACES}_{count:05d}.png"
        image.save(filepath)

        yield SourceRecord(
            filepath=filepath,
            true_class=4,
            source_dataset=SOURCE_NAME_PLACES,
            native_label=f"scene_label_{example['label']}",
            label_confidence="high",
            derivation_method="assumed_by_construction",
        )
        count += 1
