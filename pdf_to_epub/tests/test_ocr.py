from __future__ import annotations

import io

import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from converter.ocr import OCRDependencyError, perform_ocr
from converter.pdf_extractor import extract_pdf_content


def _tesseract_is_ready() -> bool:
    try:
        import pytesseract

        return "eng" in pytesseract.get_languages(config="")
    except Exception:
        return False


def test_ocr_extracts_text_from_a_scanned_page() -> None:
    if not _tesseract_is_ready():
        pytest.skip("Tesseract and English trained data are optional system dependencies")

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 54)
    except OSError:
        font = ImageFont.load_default(size=54)

    scan = Image.new("RGB", (1600, 400), "white")
    draw = ImageDraw.Draw(scan)
    draw.text((70, 90), "This is scanned document text.", fill="black", font=font)
    image_buffer = io.BytesIO()
    scan.save(image_buffer, format="PNG")

    pdf = fitz.open()
    page = pdf.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=image_buffer.getvalue())
    pdf_bytes = pdf.tobytes()
    pdf.close()

    extracted = extract_pdf_content(pdf_bytes)
    assert extracted.character_count == 0
    assert extracted.image_count == 1

    result = perform_ocr(pdf_bytes, extracted, language="eng")
    assert "scanned document text" in result.text.lower()
    assert result.ocr_pages == [1]


def test_ocr_rejects_unsupported_language() -> None:
    with pytest.raises(ValueError, match="Unsupported OCR language"):
        perform_ocr(b"", extract_pdf_content(_blank_pdf()), language="fra")


def _blank_pdf() -> bytes:
    document = fitz.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    return data
