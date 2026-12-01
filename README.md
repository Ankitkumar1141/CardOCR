# CardOCR - Template Matching OCR

A production-structured Credit/Debit Card Number OCR application built with OpenCV template matching and a Streamlit frontend, preserving the core algorithm from [Template_Matching_OCR](https://github.com/flick-23/Template_Matching_OCR).

## Project Structure

```
CardOCR/
├── app.py                      # Streamlit frontend application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── assets/
│   ├── reference.png           # OCR-A reference digit template
│   └── sample_cards/           # Sample credit/debit card images
├── src/
│   ├── __init__.py
│   ├── config.py               # Constants, thresholds, and asset paths
│   ├── reference_loader.py     # OCR-A reference digit extraction
│   ├── ocr_engine.py           # Core morphological + template-matching OCR pipeline
│   └── utils.py                # Image decoding and color conversion helpers
└── tests/
    └── test_ocr_engine.py      # Pipeline tests on sample cards
```

## Setup & Run

1. Activate your virtual environment (`ocr_venv`) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

3. Run tests:
   ```bash
   python -m unittest discover -s tests
   ```
