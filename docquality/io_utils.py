"""Loads a document upload (PNG, JPEG, or PDF) into a common BGR ``np.ndarray`` image.

PDFs are rasterized to their first page only, consistent with the specification's framing of a
single white-background document-page upload.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

_PDF_SUFFIXES = {".pdf"}
_RASTER_DPI = 200


def load_image(path: Union[str, Path]) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")

    if path.suffix.lower() in _PDF_SUFFIXES:
        return _load_pdf_first_page(path)

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode image: {path}")
    return image


def _load_pdf_first_page(path: Path) -> np.ndarray:
    from pdf2image import convert_from_path

    pages = convert_from_path(str(path), dpi=_RASTER_DPI, first_page=1, last_page=1)
    if not pages:
        raise ValueError(f"PDF has no pages: {path}")

    rgb_array = np.array(pages[0].convert("RGB"))
    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
