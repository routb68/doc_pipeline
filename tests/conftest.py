"""Synthetic image fixtures for the CV heuristic and pipeline test suite.

These are deliberately simple, procedurally generated images so the test suite has no
dependency on the real validation dataset aggregated separately via ``eval/build_manifest.py``.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture
def clear_document_image() -> np.ndarray:
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    for y in range(60, 540, 20):
        cv2.rectangle(img, (40, y), (360, y + 8), (20, 20, 20), -1)
    return img


@pytest.fixture
def cropped_document_image() -> np.ndarray:
    img = np.full((600, 400, 3), 255, dtype=np.uint8)
    for y in range(60, 540, 20):
        cv2.rectangle(img, (-20, y), (360, y + 8), (20, 20, 20), -1)
    img[:, :5] = 20  # content flush against / beyond the left border
    return img


@pytest.fixture
def blurred_document_image(clear_document_image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(clear_document_image, (25, 25), 15)


@pytest.fixture
def random_photo_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    grad = np.tile(np.linspace(60, 200, 400), (600, 1)).astype(np.uint8)
    noise = rng.integers(0, 40, size=(600, 400)).astype(np.uint8)
    gray = cv2.add(grad, noise)
    gray = cv2.GaussianBlur(gray, (9, 9), 3)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
