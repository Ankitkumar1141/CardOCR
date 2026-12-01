# CardOCR – Template Matching OCR

CardOCR is a credit/debit card number detection application built using **Python, OpenCV, and Streamlit**. It uses image processing, morphological operations, and OCR-A template matching to identify and extract card numbers from input images.

The project follows a modular, production-structured architecture, separating the frontend, OCR processing pipeline, configuration, utilities, and tests while preserving the core template-matching algorithm from the original [Template_Matching_OCR](https://github.com/flick-23/Template_Matching_OCR) project.

## Features

- Credit/debit card number detection from uploaded images.
- OCR-A digit recognition using template matching.
- Image preprocessing using OpenCV.
- Morphological operations for identifying card number regions.
- Streamlit-based interactive frontend.
- Modular and maintainable project architecture.
- Sample images for testing and demonstration.

## Tech Stack

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Numerical Processing:** NumPy
- **Image Utilities:** imutils
- **Frontend:** Streamlit
- **Testing:** Python unittest / pytest

## Project Structure

```text
CardOCR/
│
├── app.py                      # Streamlit frontend application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── assets/
│   ├── reference.png           # OCR-A reference digit template
│   └── sample_cards/           # Sample credit/debit card images
│
├── src/
│   ├── __init__.py
│   ├── config.py               # Constants, thresholds, and asset paths
│   ├── reference_loader.py     # OCR-A reference digit extraction
│   ├── ocr_engine.py           # Core OCR pipeline
│   └── utils.py                # Image decoding and color conversion
│
└── tests/
    └── test_ocr_engine.py      # OCR pipeline tests
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd CardOCR
```

### 2. Create a Virtual Environment

```bash
conda create -p ./ocr_venv python=3.11 -y
```

### 3. Activate the Environment

```bash
conda activate ./ocr_venv
```

Alternatively, using Python's built-in virtual environment:

```bash
python -m venv ocr_venv
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

Launch the Streamlit frontend from the project root:

```bash
streamlit run app.py
```

The application will open in your default browser.

Upload a credit/debit card image through the interface to perform OCR-based card number detection.

## How It Works

1. **Image Upload:** Accepts a credit/debit card image through the Streamlit interface.
2. **Image Preprocessing:** Converts the input image into grayscale and applies morphological operations.
3. **Region Detection:** Uses gradient operations, thresholding, and contour detection to locate potential card number regions.
4. **Digit Segmentation:** Extracts individual digit regions from detected number groups.
5. **Template Matching:** Compares segmented digits against OCR-A reference templates using OpenCV correlation-based matching.
6. **Result Generation:** Combines recognized digits and determines the card type based on the first digit.

## Testing

Run the test suite from the project root:

```bash
pytest tests/
```

## Dependencies

Project dependencies are maintained in `requirements.txt`.

Install them using:

```bash
pip install -r requirements.txt
```

## Disclaimer

This project is intended for educational and demonstration purposes. It is not designed for processing or storing real payment card information. Use synthetic or sample card images for testing and demonstration.