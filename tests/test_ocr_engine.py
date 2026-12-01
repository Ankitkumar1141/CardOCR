"""Unit and integration tests for the CardOCR pipeline."""

import unittest

import cv2
import imutils
import numpy as np

from src.config import DEFAULT_REFERENCE_PATH, SAMPLE_CARDS_DIR, TEMPLATE_SIZE
from src.ocr_engine import detect_card_number
from src.reference_loader import load_reference_digits
from src.utils import bgr_to_rgb, decode_image_bytes


class TestCardOCR(unittest.TestCase):
    """Verify reference loading, OCR detection, and image utilities."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.digits = load_reference_digits(DEFAULT_REFERENCE_PATH)

    def test_reference_digits_loaded(self) -> None:
        self.assertEqual(len(self.digits), 10)
        expected_shape = (TEMPLATE_SIZE[1], TEMPLATE_SIZE[0])
        for digit in range(10):
            self.assertIn(digit, self.digits)
            self.assertEqual(self.digits[digit].shape, expected_shape)

    def test_all_sample_cards_detection(self) -> None:
        expected = {
            "credit_card_01.png": ("Visa", "4000123456789010"),
            "credit_card_02.png": ("Visa", "4020340002345678"),
            "credit_card_03.png": ("MasterCard", "5412751234567890"),
            "credit_card_04.png": ("Visa", "4000123456789010"),
            "credit_card_05.png": ("MasterCard", "5476767898765432"),
        }
        for filename, (exp_type, exp_number) in expected.items():
            with self.subTest(filename=filename):
                image = cv2.imread(str(SAMPLE_CARDS_DIR / filename))
                self.assertIsNotNone(image)
                result = detect_card_number(image, self.digits)
                self.assertEqual(result.card_type, exp_type)
                self.assertEqual(result.card_number, exp_number)
                self.assertEqual(len(result.groups), 4)
                self.assertFalse(result.was_warped)

    def test_uncropped_tilted_card_detection(self) -> None:
        card = cv2.imread(str(SAMPLE_CARDS_DIR / "credit_card_01.png"))
        self.assertIsNotNone(card)

        rotated = imutils.rotate_bound(card, -6)
        canvas = np.full((700, 1000, 3), 245, dtype=np.uint8)
        y_off, x_off = 120, 180
        h, w = rotated.shape[:2]
        canvas[y_off : y_off + h, x_off : x_off + w] = rotated

        result = detect_card_number(canvas, self.digits)
        self.assertTrue(result.was_warped)
        self.assertEqual(len(result.groups), 4)
        self.assertEqual(result.card_type, "Visa")

    def test_decode_and_color_conversion(self) -> None:
        sample_path = SAMPLE_CARDS_DIR / "credit_card_01.png"
        raw_bytes = sample_path.read_bytes()
        bgr = decode_image_bytes(raw_bytes)
        rgb = bgr_to_rgb(bgr)
        self.assertEqual(bgr.shape, rgb.shape)


if __name__ == "__main__":
    unittest.main()
