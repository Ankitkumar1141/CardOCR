"""Streamlit frontend for Credit/Debit Card Template Matching OCR."""

from pathlib import Path

import cv2
import streamlit as st

from src.config import DEFAULT_REFERENCE_PATH, SAMPLE_CARDS_DIR
from src.ocr_engine import detect_card_number
from src.reference_loader import load_reference_digits
from src.utils import bgr_to_rgb, decode_image_bytes

st.set_page_config(
    page_title="CardOCR",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def get_reference_digits(ref_path: str):
    """Cache loaded OCR-A digit templates across Streamlit reruns."""
    return load_reference_digits(ref_path)


def format_card_number(card_number: str) -> str:
    """Format detected digits into 4-digit space-separated groups."""
    if not card_number:
        return "Not detected"
    return " ".join(card_number[i : i + 4] for i in range(0, len(card_number), 4))


def main() -> None:
    st.title("💳 Credit / Debit Card OCR")
    st.caption(
        "Template-matching OCR using OpenCV morphological operations and OCR-A digit templates."
    )

    with st.sidebar:
        st.header("Input Source")
        input_mode = st.radio(
            "Choose image source",
            options=["Upload Card Image", "Use Sample Card"],
            index=0,
        )

        sample_files = sorted(SAMPLE_CARDS_DIR.glob("*.png"))
        selected_sample = None
        uploaded_file = None

        if input_mode == "Upload Card Image":
            uploaded_file = st.file_uploader(
                "Upload a credit/debit card image",
                type=["png", "jpg", "jpeg"],
            )
        else:
            if sample_files:
                selected_sample = st.selectbox(
                    "Select a sample card",
                    options=sample_files,
                    format_func=lambda p: p.name,
                )
            else:
                st.warning("No sample cards found in assets/sample_cards.")

        st.divider()
        show_stages = st.checkbox("Show intermediate pipeline stages", value=True)

        with st.expander("Reference Template (OCR-A)"):
            if DEFAULT_REFERENCE_PATH.exists():
                st.image(
                    str(DEFAULT_REFERENCE_PATH),
                    caption="reference.png",
                    use_container_width=True,
                )
            else:
                st.error(f"Missing reference image: {DEFAULT_REFERENCE_PATH}")

    image = None
    source_label = ""

    if input_mode == "Upload Card Image" and uploaded_file is not None:
        try:
            image = decode_image_bytes(uploaded_file.getvalue())
            source_label = uploaded_file.name
        except ValueError as exc:
            st.error(str(exc))
            return
    elif input_mode == "Use Sample Card" and selected_sample is not None:
        image = cv2.imread(str(selected_sample))
        source_label = Path(selected_sample).name

    if image is None:
        st.info("Upload a card image or switch to **Use Sample Card** in the sidebar to begin.")
        return

    try:
        digits = get_reference_digits(str(DEFAULT_REFERENCE_PATH))
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    result = detect_card_number(image, digits)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Original Image")
        st.image(bgr_to_rgb(image), caption=source_label, use_container_width=True)

    with col_right:
        st.subheader("Detected Output")
        caption = (
            "Auto-cropped & Perspective-Corrected Card"
            if result.was_warped
            else "Annotated Card Regions"
        )
        st.image(
            bgr_to_rgb(result.annotated_image),
            caption=caption,
            use_container_width=True,
        )

    st.divider()
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    with metric_col1:
        st.metric("Card Type", result.card_type)
    with metric_col2:
        st.metric("Detected Card Number", format_card_number(result.card_number))
    with metric_col3:
        st.metric("Digit Groups Found", len(result.groups))

    if result.card_number:
        st.success(
            f"**Credit Card Type:** {result.card_type}  |  **Credit Card #:** `{result.card_number}`"
        )
    else:
        st.warning(
            "No 4-digit card number groups matched the expected aspect ratio and size thresholds."
        )

    if show_stages:
        st.divider()
        st.subheader("Pipeline Preprocessing Stages")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.image(result.tophat_image, caption="1. Top-Hat Morphology", use_container_width=True)
        with s2:
            st.image(result.grad_x_image, caption="2. Sobel X Gradient + Close", use_container_width=True)
        with s3:
            st.image(result.thresh_image, caption="3. Otsu Threshold + Close", use_container_width=True)


if __name__ == "__main__":
    main()
