"""Optional local OCR support using Tesseract and pytesseract."""

from __future__ import annotations

import io
import re
from typing import Callable

import fitz
from PIL import Image

from .pdf_extractor import DocumentElement, ExtractedDocument, ExtractedPage, TextSpan

try:
    import pytesseract
    from pytesseract import TesseractError, TesseractNotFoundError
except ImportError:  # OCR remains optional for normal PDF conversion.
    pytesseract = None  # type: ignore[assignment]
    TesseractError = RuntimeError  # type: ignore[misc,assignment]
    TesseractNotFoundError = RuntimeError  # type: ignore[misc,assignment]


class OCRDependencyError(RuntimeError):
    """Raised when OCR was requested but Tesseract is not available."""


OCRProgressCallback = Callable[[int, int, str], None]


def perform_ocr(
    pdf_bytes: bytes,
    extracted: ExtractedDocument,
    *,
    language: str = "eng",
    minimum_text_characters: int = 35,
    progress_callback: OCRProgressCallback | None = None,
) -> ExtractedDocument:
    """Run local OCR on pages with little or no selectable text.

    Supported language choices are ``eng``, ``ind`` and ``eng+ind``. The
    corresponding Tesseract trained-data files must also be installed.
    """

    if language not in {"eng", "ind", "eng+ind"}:
        raise ValueError("Unsupported OCR language. Choose English, Indonesian, or both.")
    if pytesseract is None:
        raise OCRDependencyError(
            "The Python package 'pytesseract' is not installed. Install it with "
            "'pip install pytesseract', then install the Tesseract OCR application."
        )

    try:
        pytesseract.get_tesseract_version()
        available_languages = set(pytesseract.get_languages(config=""))
    except TesseractNotFoundError as exc:
        raise OCRDependencyError(
            "Tesseract OCR was not found. Install the Tesseract application and add it to PATH. "
            "On Windows, verify that tesseract.exe is on PATH. On Debian/Ubuntu, install "
            "tesseract-ocr plus the required language packages."
        ) from exc
    except Exception as exc:
        raise OCRDependencyError(
            f"Tesseract could not be started: {exc}. Check the Tesseract installation and PATH."
        ) from exc

    required = set(language.split("+"))
    missing = required - available_languages
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise OCRDependencyError(
            f"Tesseract is installed, but language data is missing: {missing_names}. "
            "Install the English (eng) and/or Indonesian (ind) trained-data package."
        )

    candidates = [
        page for page in extracted.pages
        if page.character_count < minimum_text_characters
    ]
    if not candidates:
        return extracted

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_document:
            total = len(candidates)
            for index, extracted_page in enumerate(candidates, start=1):
                page = pdf_document.load_page(extracted_page.page_number - 1)
                page_rect = page.rect
                scale = min(2.0, 3000.0 / max(page_rect.width, page_rect.height, 1.0))
                scale = max(0.25, scale)
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(scale, scale),
                    colorspace=fitz.csRGB,
                    alpha=False,
                )
                with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
                    recognized = pytesseract.image_to_string(
                        image,
                        lang=language,
                        config="--psm 3",
                    )
                ocr_elements = _ocr_text_to_elements(
                    recognized,
                    page_number=extracted_page.page_number,
                    page_width=float(page_rect.width),
                    page_height=float(page_rect.height),
                )
                if ocr_elements:
                    # Retain page images as additional content. OCR has no exact
                    # text bounding boxes here, so recognized text leads the page.
                    image_elements = [
                        item for item in extracted_page.elements if item.kind == "image"
                    ]
                    extracted_page.elements = ocr_elements + image_elements
                    extracted_page.used_ocr = True
                if progress_callback:
                    progress_callback(index, total, "Running OCR on scanned pages")
    except OCRDependencyError:
        raise
    except TesseractNotFoundError as exc:
        raise OCRDependencyError(
            "Tesseract disappeared or could not be started during OCR. Check its installation and PATH."
        ) from exc
    except TesseractError as exc:
        raise OCRDependencyError(
            f"Tesseract failed while recognizing a page: {exc}. Check that the selected language data is installed."
        ) from exc
    except Exception as exc:
        raise OCRDependencyError(f"OCR could not be completed: {exc}") from exc

    return extracted


def _ocr_text_to_elements(
    text: str,
    *,
    page_number: int,
    page_width: float,
    page_height: float,
) -> list[DocumentElement]:
    """Convert OCR output into paragraphs rather than one paragraph per line."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n+", normalized) if chunk.strip()]
    if not chunks:
        lines = [line.strip() for line in normalized.splitlines() if line.strip()]
        if lines:
            chunks = [" ".join(lines)]

    elements: list[DocumentElement] = []
    y = 0.0
    step = page_height / max(1, len(chunks))
    for chunk in chunks:
        # Join wrapped OCR lines while preserving paragraph breaks.
        paragraph = re.sub(r"\s*\n\s*", " ", chunk)
        paragraph = re.sub(r"\s{2,}", " ", paragraph).strip()
        if not paragraph:
            continue
        elements.append(
            DocumentElement(
                kind="text",
                bbox=(0.0, y, page_width, min(page_height, y + step)),
                page_number=page_number,
                spans=[TextSpan(text=paragraph)],
            )
        )
        y += step
    return elements
