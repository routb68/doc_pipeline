"""Axis 3 -- Background Homogeneity Filter.

Primary heuristic signal for Class 4 (random / non-document image). A genuine document page
shows a bimodal grayscale histogram: a dominant white-background peak near #FFFFFF balanced by
a meaningful mass of darker text-stroke content. Non-document photographs generally lack the
dominant white-background peak entirely.

Calibration notes, from two rounds of validation against real data:

1. An earlier version of this axis required a discrete local-maxima peak (via
   `scipy.signal.find_peaks`) below the white band as evidence of text content. Validated
   against 100 real scanned business documents (RVL-CDIP), that peak requirement essentially
   never fired -- even at a very permissive peak-height threshold, a formal peak was found in
   only 57/100 real documents -- because anti-aliasing and JPEG compression spread text-stroke
   pixel values across a broad range rather than concentrating them at one gray level. The
   dark-content-*mass* check below (no peak shape required) is satisfied by 99/100 of the same
   sample and is used instead.
2. The original white-peak-mass bar (0.15) was too permissive: validated against 100 real
   Places365 photographs, 8/100 had enough bright-background pixels (e.g. sky, snow, a pale
   wall) to also clear both this axis's conditions, risking exactly the false Class 4 acceptance
   the specification treats as non-negotiable. Comparing the real distributions directly -- RVL-
   CDIP documents ranged from 0.265 (worst case) to a median of 0.73, while Places365 photos had
   a median of 0.009 and a 95th percentile of only 0.217 -- showed a wide separating gap. The
   threshold was raised to 0.4, which measured 0/100 risk on the same Places365 sample while
   still passing 91/100 real documents directly (the remainder correctly escalate to the
   Vision-LLM fallback rather than being lost, which the specification treats as an acceptable
   cost: false rejections are tolerated, false acceptances are not).
"""

from __future__ import annotations

import cv2
import numpy as np

from docquality.schema import AxisSignal, QualityClass, Thresholds

_WHITE_PEAK_BIN = 245
_WHITE_PEAK_WINDOW = 10
# Calibrated against 100 real RVL-CDIP scans (min 0.265, median 0.73) and 100 real Places365
# photos (median 0.009, p95 0.217, max 0.324) -- see calibration note 2 above.
_WHITE_PEAK_MASS_THRESHOLD = 0.4

# Below this grayscale bin, pixel mass is treated as "dark/non-background content" evidence.
_DARK_CONTENT_BIN = 200
# Calibrated against 100 real RVL-CDIP scans: only 1/100 fell below this mass (median was 0.25).
_DARK_CONTENT_MIN_MASS = 0.02


def compute(image: np.ndarray, thresholds: Thresholds) -> AxisSignal:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    hist_normalized = hist / total if total else hist

    white_peak_mass = float(hist_normalized[_WHITE_PEAK_BIN - _WHITE_PEAK_WINDOW :].sum())
    dark_content_mass = float(hist_normalized[:_DARK_CONTENT_BIN].sum())

    has_dominant_white_peak = white_peak_mass > _WHITE_PEAK_MASS_THRESHOLD
    has_dark_content = dark_content_mass > _DARK_CONTENT_MIN_MASS
    is_bimodal_document = has_dominant_white_peak and has_dark_content

    not_document_confidence = 0.0 if is_bimodal_document else 1.0 - white_peak_mass
    if not has_dominant_white_peak:
        not_document_confidence = max(not_document_confidence, 0.7)
    if has_dominant_white_peak and not has_dark_content:
        # Likely a blank/overexposed page rather than a non-document photo -- weak signal only.
        not_document_confidence = min(not_document_confidence, 0.4)

    return AxisSignal(
        name="background_histogram",
        raw_value=white_peak_mass,
        confidence=float(np.clip(not_document_confidence, 0.0, 1.0)),
        triggered=not is_bimodal_document,
        target_class=QualityClass.RANDOM_IMAGE,
        detail=(
            f"white_peak_mass={white_peak_mass:.4f}, dark_content_mass={dark_content_mass:.4f}, "
            f"is_bimodal_document={is_bimodal_document}"
        ),
    )
