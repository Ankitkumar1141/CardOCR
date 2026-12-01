"""Reference OCR-A digit template loader."""

from pathlib import Path
from typing import Dict

import cv2
import imutils
import numpy as np
from imutils import contours

from src.config import DEFAULT_REFERENCE_PATH, TEMPLATE_SIZE


def load_reference_digits(
    reference_path: str | Path = DEFAULT_REFERENCE_PATH,
) -> Dict[int, np.ndarray]:
    """Load the reference OCR-A image and extract resized digit templates.

    Args:
        reference_path: Path to the reference OCR-A image file.

    Returns:
        Dictionary mapping digit index (0-9) to its binary template ROI.

    Raises:
        FileNotFoundError: If the reference image cannot be read from disk.
    """
    ref = cv2.imread(str(reference_path))
    if ref is None:
        raise FileNotFoundError(f"Could not load reference image: {reference_path}")

    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    ref = cv2.threshold(ref, 10, 255, cv2.THRESH_BINARY_INV)[1]

    ref_cnts = cv2.findContours(
        ref.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    ref_cnts = imutils.grab_contours(ref_cnts)
    ref_cnts = contours.sort_contours(ref_cnts, method="left-to-right")[0]

    digits: Dict[int, np.ndarray] = {}
    for i, c in enumerate(ref_cnts):
        x, y, w, h = cv2.boundingRect(c)
        roi = ref[y : y + h, x : x + w]
        roi = cv2.resize(roi, TEMPLATE_SIZE)
        digits[i] = roi

    return digits
