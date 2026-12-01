"""CardOCR core package."""

from src.ocr_engine import OCRResult, detect_card_number
from src.reference_loader import load_reference_digits

__all__ = ["OCRResult", "detect_card_number", "load_reference_digits"]
