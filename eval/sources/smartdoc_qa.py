"""Adapter for SmartDoc-QA (Zenodo record 5293201) -> Classes 1, 3.

Downloads the archive directly over HTTP (no dataset SDK required). The archive is the raw
capture set (4,260 images: 30 documents x ~142 captures each, two phones), not the specific
660-image single-distortion benchmark subset described in some secondary literature -- that
subset's exact selection criteria are not published alongside the raw files, so this adapter
derives its own labels directly from the real, verified filename structure instead of assuming
an external paper's curation:

    <phone>/Images/M_Img_<doc>_D<distance>_L<light>_r<rot>_a<tilt1>_b<tilt2>[_Mb<N>|_Ob<NNN>].jpg

- A `_Mb<N>` suffix is an explicit, unambiguous motion-blur marker -> Class 3, high confidence.
- A `_Ob<NNN>` suffix is an explicit, unambiguous out-of-focus/defocus marker -> Class 3, high
  confidence. Both map directly onto the specification's Class 3 wording ("severe blur, ...
  motion shake").
- A baseline capture (no `_Mb`/`_Ob` suffix) at light level `L2` -> Class 1 (distortion-free),
  high confidence: `L2` is confirmed, by file counts, to be the reference condition against
  which the blur variants above are captured (every `_Mb`/`_Ob` file's light level is `L2`).
- A baseline capture at any other light level (`L1`, `L3`, `L4`, `L5`) -> Class 3 (labeled
  "alternate_lighting"), but only at MEDIUM confidence: unlike the Mb/Ob suffixes, there is no
  equally explicit marker confirming these specific light levels are "underexposed" as opposed
  to some other still-legible lighting variation, so this label is a plausible but unverified
  inference from the filename structure alone, not an explicit annotation.

Images under `Ground_truth/`, `Original_documents/`, and the `Results_*`/`OCR_Accuracy_*`
folders are OCR text/reference files (`.txt`/`.pdf`/`.tif`), not `.jpg`/`.png`, so the extension
filter below already excludes them without additional path filtering.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import requests

from eval.sources.base import SourceRecord

SOURCE_NAME = "smartdoc_qa"
# The Zenodo record bundles the entire dataset as a single ~12.7GB archive named with a space;
# confirmed via the record's file-listing API (https://zenodo.org/api/records/5293201) since the
# naive "SmartDoc-QA.zip" guess 404s.
_ZENODO_RECORD_URL = "https://zenodo.org/api/records/5293201/files/Dataset%20SmartDoc-QA.zip/content"

_REFERENCE_LIGHT_LEVEL = "L2"
_FILENAME_PATTERN = re.compile(r"_L(?P<light>\d+)_.*?(?:_(?P<suffix>Mb\d+|Ob\d+))?\.jpg$", re.IGNORECASE)


def _classify_filename(filename: str) -> Optional[Tuple[int, str, str]]:
    """Returns (true_class, label_confidence, native_label), or None if unparseable."""
    match = _FILENAME_PATTERN.search(filename)
    if not match:
        return None

    suffix = match.group("suffix")
    if suffix:
        tag = "motion_blurred" if suffix.lower().startswith("mb") else "defocused"
        return 3, "high", tag

    light_level = f"L{match.group('light')}"
    if light_level == _REFERENCE_LIGHT_LEVEL:
        return 1, "high", "distortion_free"
    return 3, "medium", f"alternate_lighting_{light_level}"


_MAX_ATTEMPTS_PER_CHUNK = 15
_NUM_PARALLEL_CHUNKS = 8


def _remote_content_length() -> int:
    response = requests.head(_ZENODO_RECORD_URL, timeout=30, allow_redirects=True)
    response.raise_for_status()
    return int(response.headers["Content-Length"])


def _progress_path(archive_path: Path) -> Path:
    return archive_path.with_name(archive_path.name + ".progress.json")


def _save_progress(archive_path: Path, progress: List[int]) -> None:
    _progress_path(archive_path).write_text(json.dumps(progress), encoding="utf-8")


def _chunk_ranges(total_size: int, num_chunks: int) -> List[tuple]:
    chunk_size = total_size // num_chunks
    ranges = []
    for i in range(num_chunks):
        start = i * chunk_size
        end = total_size if i == num_chunks - 1 else (i + 1) * chunk_size
        ranges.append((start, end))
    return ranges


def _download_chunk(
    chunk_index: int, start: int, end: int, archive_path: Path, progress: List[int], lock: threading.Lock
) -> None:
    for attempt in range(1, _MAX_ATTEMPTS_PER_CHUNK + 1):
        with lock:
            already = progress[chunk_index]
        current_start = start + already
        if current_start >= end:
            return

        try:
            headers = {"Range": f"bytes={current_start}-{end - 1}"}
            response = requests.get(_ZENODO_RECORD_URL, headers=headers, stream=True, timeout=120)
            response.raise_for_status()
            with open(archive_path, "r+b") as f:
                f.seek(current_start)
                for data in response.iter_content(chunk_size=1 << 20):
                    f.write(data)
                    with lock:
                        progress[chunk_index] += len(data)
                        _save_progress(archive_path, progress)
            return
        except (requests.exceptions.RequestException, ConnectionError) as exc:
            with lock:
                done = progress[chunk_index]
            print(
                f"[smartdoc_qa] chunk {chunk_index} attempt {attempt}/{_MAX_ATTEMPTS_PER_CHUNK} "
                f"interrupted at {done}/{end - start} bytes ({exc}); retrying..."
            )
            time.sleep(min(2**attempt, 20))

    raise RuntimeError(f"chunk {chunk_index} failed after {_MAX_ATTEMPTS_PER_CHUNK} attempts")


def _download_archive(archive_path: Path) -> None:
    """Downloads the archive as several parallel, independently resumable HTTP Range requests.

    A first attempt at this ~12.7GB download used one sequential connection and was reset by
    the network path after ~3.3GB (~26%), then again after further progress -- this
    environment's network (a TLS-inspecting gateway proxy) appears to cap either the duration or
    throughput of any single long-lived connection. Zenodo was confirmed (via a manual Range
    probe) to honor `Range` requests despite not advertising `Accept-Ranges` on HEAD, so the
    remaining bytes are split into `_NUM_PARALLEL_CHUNKS` independent byte ranges, each fetched
    on its own connection and retried/resumed independently via a small sidecar progress file
    (`<archive>.progress.json`) tracking bytes completed per chunk -- both to survive a rerun of
    this function and because a pre-allocated (sparse/zero-filled) file cannot otherwise
    distinguish "not yet downloaded" from genuinely-zero content at a given offset.
    """
    total_size = _remote_content_length()
    ranges = _chunk_ranges(total_size, _NUM_PARALLEL_CHUNKS)

    # Must be captured BEFORE truncating -- truncate() extends the file to `total_size`, so
    # reading the size afterward would always report the file as fully downloaded and skip
    # every chunk's real download (a bug caught during verification: it silently produced a
    # correctly-*sized* but mostly zero-filled, corrupt archive).
    current_size_on_disk = archive_path.stat().st_size if archive_path.exists() else 0

    if current_size_on_disk != total_size:
        # Preserves any existing bytes (e.g. from an earlier sequential-download attempt) as a
        # contiguous prefix; truncate() extends the file with zero bytes rather than overwriting.
        with open(archive_path, "r+b" if archive_path.exists() else "wb") as f:
            f.truncate(total_size)

    progress = []
    for start, end in ranges:
        if current_size_on_disk >= end:
            progress.append(end - start)  # chunk fully covered by prior sequential download
        elif current_size_on_disk > start:
            progress.append(current_size_on_disk - start)  # chunk partially covered
        else:
            progress.append(0)
    _save_progress(archive_path, progress)

    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=_NUM_PARALLEL_CHUNKS) as executor:
        futures = [
            executor.submit(_download_chunk, i, start, end, archive_path, progress, lock)
            for i, (start, end) in enumerate(ranges)
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()  # re-raises if a chunk exhausted all its retry attempts

    final_size = archive_path.stat().st_size
    if final_size != total_size:
        raise RuntimeError(f"SmartDoc-QA download incomplete: {final_size} / {total_size} bytes")

    # A correctly-*sized* archive can still have corrupt content (e.g. a chunk's byte range was
    # never actually written and is still zero-filled from the initial truncate) -- verified the
    # hard way once already. `testzip()` reads every member's CRC and returns the name of the
    # first bad one, or None if all are intact.
    with zipfile.ZipFile(archive_path) as zf:
        first_bad_file = zf.testzip()
    if first_bad_file is not None:
        archive_path.unlink()
        _progress_path(archive_path).unlink(missing_ok=True)
        raise RuntimeError(
            f"SmartDoc-QA archive failed integrity check at {first_bad_file!r} despite correct "
            "size; deleted -- rerun to redownload from scratch."
        )

    _progress_path(archive_path).unlink(missing_ok=True)


def fetch(limit: int, output_dir: Path) -> Iterator[SourceRecord]:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "_smartdoc_qa_raw.zip"
    extract_dir = output_dir / "_smartdoc_qa_raw"

    archive_complete = archive_path.exists() and archive_path.stat().st_size == _remote_content_length()
    if not archive_complete:
        _download_archive(archive_path)

    if not extract_dir.exists():
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)

    candidate_paths = sorted(extract_dir.rglob("*.jpg")) + sorted(extract_dir.rglob("*.png"))

    count = 0
    for image_path in candidate_paths:
        if count >= limit:
            break

        classified = _classify_filename(image_path.name)
        if classified is None:
            continue  # filename didn't match the expected capture-parameter pattern

        true_class, label_confidence, native_label = classified
        derivation_method = (
            "explicit_annotation" if label_confidence == "high" else "filename_structure_inference"
        )

        out_path = output_dir / f"{SOURCE_NAME}_{count:05d}{image_path.suffix}"
        out_path.write_bytes(image_path.read_bytes())

        yield SourceRecord(
            filepath=out_path,
            true_class=true_class,
            source_dataset=SOURCE_NAME,
            native_label=native_label,
            label_confidence=label_confidence,
            derivation_method=derivation_method,
        )
        count += 1
