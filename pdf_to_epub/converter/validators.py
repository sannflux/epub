"""Input and output validation helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePath
from typing import Final

import fitz

DEFAULT_MAX_FILE_SIZE: Final[int] = 50 * 1024 * 1024
DEFAULT_MAX_PAGES: Final[int] = 500


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF cannot safely be processed."""


class EPUBValidationError(ValueError):
    """Raised when a generated EPUB has an invalid package structure."""


@dataclass(frozen=True)
class PDFInfo:
    """Basic metadata collected while validating a PDF."""

    page_count: int
    file_size: int
    title: str
    author: str


def validate_pdf(
    pdf_bytes: bytes,
    *,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> PDFInfo:
    """Validate a PDF byte sequence and return safe document metadata.

    This function intentionally does not reject pages without selectable text:
    those may be scanned pages that the user chooses to process with OCR.
    """

    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        raise PDFValidationError("The uploaded file is empty or could not be read.")

    size = len(pdf_bytes)
    if size > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"The PDF is too large ({size / (1024 * 1024):.1f} MB). "
            f"The current limit is {limit_mb:.0f} MB."
        )

    # A PDF header is normally at byte zero, but the specification permits a
    # short preamble. PyMuPDF performs the authoritative format check below.
    if b"%PDF-" not in bytes(pdf_bytes[:1024]):
        raise PDFValidationError("This file does not appear to be a valid PDF.")

    try:
        with fitz.open(stream=bytes(pdf_bytes), filetype="pdf") as document:
            if document.needs_pass or document.is_encrypted:
                raise PDFValidationError(
                    "This PDF is password-protected. Remove the password before uploading it."
                )

            page_count = document.page_count
            if page_count < 1:
                raise PDFValidationError("The PDF contains no pages.")
            if page_count > max_pages:
                raise PDFValidationError(
                    f"The PDF has {page_count} pages. The current limit is {max_pages} pages."
                )

            metadata = document.metadata or {}
            title = _clean_metadata(metadata.get("title"))
            author = _clean_metadata(metadata.get("author"))
            return PDFInfo(
                page_count=page_count,
                file_size=size,
                title=title,
                author=author,
            )
    except PDFValidationError:
        raise
    except (fitz.FileDataError, fitz.EmptyFileError, RuntimeError, ValueError) as exc:
        raise PDFValidationError(
            "PyMuPDF could not open this file. It may be corrupted or not be a PDF."
        ) from exc
    except Exception as exc:  # Defensive boundary for malformed third-party files.
        raise PDFValidationError(f"The PDF could not be validated: {exc}") from exc


def _clean_metadata(value: object) -> str:
    """Normalize metadata while avoiding empty or placeholder values."""

    if not isinstance(value, str):
        return ""
    cleaned = " ".join(value.replace("\x00", " ").split()).strip()
    if cleaned.lower() in {"untitled", "unknown", "none", "null"}:
        return ""
    return cleaned[:300]


def sanitize_filename(value: str, *, fallback: str = "converted-book", max_length: int = 100) -> str:
    """Return a portable filename stem without a user-controlled extension."""

    candidate = PurePath(value or "").name
    candidate = re.sub(r"\.[^.]+$", "", candidate)
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate)
    candidate = re.sub(r"_+", "_", candidate).strip("._-")
    candidate = candidate[:max_length].rstrip("._-")
    return candidate or fallback
