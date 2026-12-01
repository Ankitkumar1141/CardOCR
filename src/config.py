"""Configuration constants for the Template Matching Card OCR pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
DEFAULT_REFERENCE_PATH = ASSETS_DIR / "reference.png"
SAMPLE_CARDS_DIR = ASSETS_DIR / "sample_cards"

# Maps the first digit of a credit/debit card number to the card network/type.
FIRST_NUMBER = {
    "3": "American Express",
    "4": "Visa",
    "5": "MasterCard",
    "6": "Discover Card",
    "7": "Work in process",
    "9": "Work in process",
    "8": "Work in process",
}

# Reference digit template dimensions (width, height)
TEMPLATE_SIZE = (57, 88)

# Input image resize width
RESIZE_WIDTH = 300

# Morphological kernel sizes
RECT_KERNEL_SIZE = (9, 3)
SQ_KERNEL_SIZE = (5, 5)

# Contour filtering thresholds for 4-digit card number groups
MIN_ASPECT_RATIO = 2.5
MAX_ASPECT_RATIO = 4.0
MIN_GROUP_WIDTH = 40
MAX_GROUP_WIDTH = 55
MIN_GROUP_HEIGHT = 10
MAX_GROUP_HEIGHT = 20
GROUP_PADDING = 5
