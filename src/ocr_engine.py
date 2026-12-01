"""Core template-matching OCR engine for credit/debit card number detection."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import imutils
import numpy as np
from imutils import contours

from src.config import (
    FIRST_NUMBER,
    GROUP_PADDING,
    MAX_ASPECT_RATIO,
    MAX_GROUP_HEIGHT,
    MAX_GROUP_WIDTH,
    MIN_ASPECT_RATIO,
    MIN_GROUP_HEIGHT,
    MIN_GROUP_WIDTH,
    RECT_KERNEL_SIZE,
    RESIZE_WIDTH,
    SQ_KERNEL_SIZE,
    TEMPLATE_SIZE,
)


@dataclass
class OCRResult:
    """Structured output from the card OCR pipeline."""

    card_number: str
    card_type: str
    groups: List[str]
    annotated_image: np.ndarray
    tophat_image: np.ndarray
    grad_x_image: np.ndarray
    thresh_image: np.ndarray
    locations: List[Tuple[int, int, int, int]] = field(default_factory=list)
    was_warped: bool = False


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a perspective transform to obtain a top-down view of a 4-corner ROI."""
    rect = _order_points(pts)
    tl, tr, br, bl = rect

    width_a = np.hypot(br[0] - bl[0], br[1] - bl[1])
    width_b = np.hypot(tr[0] - tl[0], tr[1] - tl[1])
    max_width = max(int(width_a), int(width_b))

    height_a = np.hypot(tr[0] - br[0], tr[1] - br[1])
    height_b = np.hypot(tl[0] - bl[0], tl[1] - bl[1])
    max_height = max(int(height_a), int(height_b))

    if max_width <= 0 or max_height <= 0:
        return image

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_and_warp_card(image: np.ndarray) -> Optional[np.ndarray]:
    """Attempt to locate a rectangular card contour in an uncropped/tilted image.

    Returns the perspective-warped card image if a plausible 4-corner card
    region is found, or None otherwise.
    """
    h_img, w_img = image.shape[:2]
    total_area = float(h_img * w_img)
    if total_area <= 0:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    cnts = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:15]

    for c in cnts:
        area = cv2.contourArea(c)
        area_ratio = area / total_area
        if not (0.10 <= area_ratio <= 0.85):
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4:
            continue

        _, _, w, h = cv2.boundingRect(approx)
        if h == 0:
            continue
        ar = w / float(h)
        if 1.2 <= ar <= 2.6:
            return _four_point_transform(image, approx.reshape(4, 2))

    return None


def _preprocess_for_groups(
    image: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resize card image and compute morphological features for group detection."""
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, RECT_KERNEL_SIZE)
    sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, SQ_KERNEL_SIZE)

    resized = imutils.resize(image.copy(), width=RESIZE_WIDTH)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect_kernel)

    grad_x = cv2.Sobel(tophat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.absolute(grad_x)
    min_val, max_val = np.min(grad_x), np.max(grad_x)
    if max_val > min_val:
        grad_x = 255 * ((grad_x - min_val) / (max_val - min_val))
    else:
        grad_x = np.zeros_like(grad_x)
    grad_x = grad_x.astype("uint8")

    grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
    thresh = cv2.threshold(
        grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )[1]
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_kernel)

    return resized, gray, tophat, grad_x, thresh


def _find_strict_locations(thresh: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Original strict contour filter for tightly cropped standard card images."""
    cnts = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cnts = imutils.grab_contours(cnts)

    locs: List[Tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        ar = w / float(h)
        if MIN_ASPECT_RATIO < ar < MAX_ASPECT_RATIO:
            if (MIN_GROUP_WIDTH < w < MAX_GROUP_WIDTH) and (
                MIN_GROUP_HEIGHT < h < MAX_GROUP_HEIGHT
            ):
                locs.append((x, y, w, h))

    return sorted(locs, key=lambda item: item[0])


def _find_adaptive_locations(
    thresh: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """Relaxed contour filter that groups horizontally aligned 4-digit candidates."""
    cnts = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cnts = imutils.grab_contours(cnts)

    candidates: List[Tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        ar = w / float(h)
        if 2.0 <= ar <= 4.8 and 25 <= w <= 70 and 7 <= h <= 26:
            candidates.append((x, y, w, h))

    if not candidates:
        return []

    # Cluster candidates into horizontal rows (within ±22px vertically)
    rows: List[List[Tuple[int, int, int, int]]] = []
    for box in sorted(candidates, key=lambda b: b[1]):
        placed = False
        for row in rows:
            avg_y = sum(b[1] for b in row) / len(row)
            if abs(box[1] - avg_y) <= 22:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    # Prefer rows with 4 horizontally aligned groups, then by total width
    best_row = max(
        rows,
        key=lambda r: (len(r) >= 4, -abs(len(r) - 4), sum(b[2] for b in r)),
    )
    if len(best_row) > 4:
        median_y = float(np.median([b[1] for b in best_row]))
        best_row = sorted(best_row, key=lambda b: abs(b[1] - median_y))[:4]
    return sorted(best_row, key=lambda item: item[0])


def _build_sans_templates() -> Dict[int, np.ndarray]:
    """Build synthetic sans-serif digit templates (0-9) for non-OCR-A cards."""
    templates: Dict[int, np.ndarray] = {}
    for digit in range(10):
        canvas = np.zeros((120, 100), dtype=np.uint8)
        cv2.putText(
            canvas,
            str(digit),
            (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            3.0,
            255,
            6,
            cv2.LINE_AA,
        )
        cnts = cv2.findContours(
            canvas.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cnts = imutils.grab_contours(cnts)
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        roi = cv2.threshold(canvas[y : y + h, x : x + w], 127, 255, cv2.THRESH_BINARY)[1]
        templates[digit] = cv2.resize(roi, TEMPLATE_SIZE)
    return templates


_SANS_TEMPLATES: Optional[Dict[int, np.ndarray]] = None
_RAPID_OCR = None


def _get_sans_templates() -> Dict[int, np.ndarray]:
    global _SANS_TEMPLATES
    if _SANS_TEMPLATES is None:
        _SANS_TEMPLATES = _build_sans_templates()
    return _SANS_TEMPLATES


def _get_rapid_ocr():
    """Lazily initialize RapidOCR if installed."""
    global _RAPID_OCR
    if _RAPID_OCR is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR = RapidOCR()
        except ImportError:
            _RAPID_OCR = False
    return _RAPID_OCR if _RAPID_OCR is not False else None


def _recognize_group_with_rapidocr(
    source_image: np.ndarray,
    resized_shape: Tuple[int, ...],
    box: Tuple[int, int, int, int],
    padding: int = 5,
) -> Optional[str]:
    """Recognize digits in a located group box using RapidOCR on the full-res image."""
    ocr = _get_rapid_ocr()
    if ocr is None:
        return None

    g_x, g_y, g_w, g_h = box
    scale_x = source_image.shape[1] / float(resized_shape[1])
    scale_y = source_image.shape[0] / float(resized_shape[0])

    x1 = max(0, int((g_x - padding) * scale_x))
    y1 = max(0, int((g_y - padding) * scale_y))
    x2 = min(source_image.shape[1], int((g_x + g_w + padding) * scale_x))
    y2 = min(source_image.shape[0], int((g_y + g_h + padding) * scale_y))

    crop = source_image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    if crop.shape[0] < 32:
        crop = cv2.resize(
            crop, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
        )

    result, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
    if not result:
        return None

    digits_only = "".join(ch for ch in result[0][0] if ch.isdigit())
    return digits_only if digits_only else None


def _match_groups(
    gray: np.ndarray,
    resized: np.ndarray,
    locs: List[Tuple[int, int, int, int]],
    digits: Dict[int, np.ndarray],
    padding: int = GROUP_PADDING,
    min_norm_score: float = 0.0,
    min_digit_height_ratio: float = 0.0,
    use_multi_font: bool = False,
    source_image: Optional[np.ndarray] = None,
) -> Tuple[List[str], List[str], np.ndarray, List[Tuple[int, int, int, int]]]:
    """Extract and classify digits for each candidate group bounding box."""
    output: List[str] = []
    group_strings: List[str] = []
    accepted_locs: List[Tuple[int, int, int, int]] = []
    annotated = resized.copy()
    sans_digits = _get_sans_templates() if use_multi_font else None

    for g_x, g_y, g_w, g_h in locs:
        if use_multi_font and source_image is not None:
            rapid_text = _recognize_group_with_rapidocr(
                source_image, resized.shape, (g_x, g_y, g_w, g_h), padding=5
            )
            if rapid_text:
                group_strings.append(rapid_text)
                accepted_locs.append((g_x, g_y, g_w, g_h))
                cv2.rectangle(
                    annotated,
                    (g_x - padding, g_y - padding),
                    (g_x + g_w + padding, g_y + g_h + padding),
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    annotated,
                    rapid_text,
                    (g_x, max(15, g_y - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )
                output.extend(list(rapid_text))
                continue

        group_output: List[str] = []
        norm_scores: List[float] = []

        y1 = max(0, g_y - padding)
        y2 = min(gray.shape[0], g_y + g_h + padding)
        x1 = max(0, g_x - padding)
        x2 = min(gray.shape[1], g_x + g_w + padding)
        group = gray[y1:y2, x1:x2]
        if group.size == 0:
            continue

        group = cv2.threshold(
            group, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )[1]

        digit_cnts = cv2.findContours(
            group.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        digit_cnts = imutils.grab_contours(digit_cnts)
        if not digit_cnts:
            continue
        digit_cnts = contours.sort_contours(
            digit_cnts, method="left-to-right"
        )[0]

        for c in digit_cnts:
            x, y, w, h = cv2.boundingRect(c)
            if h < g_h * min_digit_height_ratio:
                continue
            roi = group[y : y + h, x : x + w]
            roi = cv2.resize(roi, TEMPLATE_SIZE)

            scores = []
            normed = []
            for digit_idx, digit_roi in digits.items():
                result = cv2.matchTemplate(roi, digit_roi, cv2.TM_CCOEFF)
                _, score, _, _ = cv2.minMaxLoc(result)
                scores.append(score)

                norm_res = cv2.matchTemplate(
                    roi, digit_roi, cv2.TM_CCOEFF_NORMED
                )
                _, norm_score, _, _ = cv2.minMaxLoc(norm_res)
                if sans_digits is not None and digit_idx in sans_digits:
                    sans_res = cv2.matchTemplate(
                        roi, sans_digits[digit_idx], cv2.TM_CCOEFF_NORMED
                    )
                    _, sans_score, _, _ = cv2.minMaxLoc(sans_res)
                    norm_score = max(norm_score, sans_score)
                normed.append(norm_score)

            best_idx = (
                int(np.argmax(normed))
                if use_multi_font
                else int(np.argmax(scores))
            )
            group_output.append(str(best_idx))
            norm_scores.append(max(normed))

        if not group_output:
            continue

        if min_norm_score > 0.0 and float(np.mean(norm_scores)) < min_norm_score:
            continue

        group_str = "".join(group_output)
        group_strings.append(group_str)
        accepted_locs.append((g_x, g_y, g_w, g_h))

        cv2.rectangle(
            annotated,
            (g_x - padding, g_y - padding),
            (g_x + g_w + padding, g_y + g_h + padding),
            (0, 0, 255),
            2,
        )
        cv2.putText(
            annotated,
            group_str,
            (g_x, max(15, g_y - 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        output.extend(group_output)

    return output, group_strings, annotated, accepted_locs


def detect_card_number(
    image: np.ndarray,
    digits: Dict[int, np.ndarray],
) -> OCRResult:
    """Detect and classify credit/debit card digits using template matching.

    Runs the original strict pipeline first for tightly cropped cards. If fewer
    than 4 digit groups are found, attempts automatic card contour detection and
    perspective warping followed by an alignment- and confidence-aware pass.

    Args:
        image: Input card image in BGR format.
        digits: Reference digit templates mapped by digit index (0-9).

    Returns:
        OCRResult containing the detected card number, card type, annotated
        image, and intermediate morphological stages.
    """
    resized, gray, tophat, grad_x, thresh = _preprocess_for_groups(image)
    strict_locs = _find_strict_locations(thresh)

    if len(strict_locs) == 4:
        output, group_strings, annotated, accepted_locs = _match_groups(
            gray, resized, strict_locs, digits
        )
        card_number = "".join(output)
        card_type = (
            FIRST_NUMBER.get(output[0], "Unknown") if output else "Not Detected"
        )
        return OCRResult(
            card_number=card_number,
            card_type=card_type,
            groups=group_strings,
            annotated_image=annotated,
            tophat_image=tophat,
            grad_x_image=grad_x,
            thresh_image=thresh,
            locations=accepted_locs,
            was_warped=False,
        )

    # Fallback 1: Attempt to locate and perspective-warp an uncropped/tilted card
    warped = detect_and_warp_card(image)
    was_warped = warped is not None
    target_image = warped if warped is not None else image

    resized, gray, tophat, grad_x, thresh = _preprocess_for_groups(target_image)
    locs = _find_strict_locations(thresh)
    if len(locs) != 4:
        adaptive_locs = _find_adaptive_locations(thresh)
        if len(adaptive_locs) == 4 or len(locs) < 4:
            locs = adaptive_locs

    output, group_strings, annotated, accepted_locs = _match_groups(
        gray,
        resized,
        locs,
        digits,
        padding=3,
        min_norm_score=0.15,
        min_digit_height_ratio=0.45,
        use_multi_font=True,
        source_image=target_image,
    )

    card_number = "".join(output)
    card_type = (
        FIRST_NUMBER.get(output[0], "Unknown") if output else "Not Detected"
    )

    return OCRResult(
        card_number=card_number,
        card_type=card_type,
        groups=group_strings,
        annotated_image=annotated,
        tophat_image=tophat,
        grad_x_image=grad_x,
        thresh_image=thresh,
        locations=accepted_locs,
        was_warped=was_warped,
    )
