"""Axis 2 -- Blur & Texture Detection.

Primary heuristic signal for Class 3 (unclear / unreadable). Uses the variance of the
Laplacian as the principal blur measure, supplemented by a grayscale contrast measure and a
median-filter noise residual so that low-contrast and compression-noise cases -- both named
explicitly in the Class 3 definition -- are captured alongside plain focal blur.
"""

from __future__ import annotations

import cv2
import numpy as np

from docquality.schema import AxisSignal, QualityClass, Thresholds


def _falling_logistic(value: float, midpoint: float, steepness: float) -> float:
    """Maps ``value`` to (0, 1); output rises as value falls below ``midpoint``."""
    # A real (very high or very low) laplacian_var/contrast_std can push the exponent to a
    # magnitude that overflows float64 `exp`; clipping it is mathematically a no-op (the
    # logistic already saturates to 0/1 well before this range) but avoids the runtime warning.
    exponent = np.clip(-steepness * (midpoint - value), -700, 700)
    return float(1.0 / (1.0 + np.exp(exponent)))


def _rising_logistic(value: float, midpoint: float, steepness: float) -> float:
    """Maps ``value`` to (0, 1); output rises as value rises above ``midpoint``."""
    exponent = np.clip(-steepness * (value - midpoint), -700, 700)
    return float(1.0 / (1.0 + np.exp(exponent)))


def compute(image: np.ndarray, thresholds: Thresholds) -> AxisSignal:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(gray.std())

    median_filtered = cv2.medianBlur(gray, 5)
    noise_residual = float(
        np.abs(gray.astype(np.int16) - median_filtered.astype(np.int16)).mean()
    )

    blur_confidence = _falling_logistic(
        laplacian_var, thresholds.blur_laplacian_threshold, steepness=0.03
    )
    contrast_confidence = _falling_logistic(
        contrast_std, thresholds.contrast_std_threshold, steepness=0.15
    )
    # A hard linear ramp saturating at residual=10 was calibrated only against flat synthetic
    # test fixtures; validated against 100 real RVL-CDIP scans (median residual 6.6, p75 12.6),
    # it put over half of ordinary, legible documents above the 0.5 trigger bar. A logistic
    # centered on the calibrated threshold is used instead.
    noise_confidence = _rising_logistic(
        noise_residual, thresholds.noise_residual_threshold, steepness=0.15
    )

    confidence = max(blur_confidence, contrast_confidence, noise_confidence)
    # `triggered` is derived from the same confidence used elsewhere (e.g. the composite Class-1
    # formula) so the two never disagree -- a raw-threshold check here previously ignored
    # noise_confidence, letting a high noise-driven confidence report untriggered.
    triggered = confidence >= 0.5

    return AxisSignal(
        name="blur_texture",
        raw_value=laplacian_var,
        confidence=confidence,
        triggered=triggered,
        target_class=QualityClass.UNCLEAR,
        detail=(
            f"laplacian_var={laplacian_var:.2f}, contrast_std={contrast_std:.2f}, "
            f"noise_residual={noise_residual:.2f}"
        ),
    )
