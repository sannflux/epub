from __future__ import annotations

import fitz
import pytest

from converter.validators import PDFValidationError, sanitize_filename, validate_pdf


def make_pdf(*, add_page: bool = True) -> bytes:
    document = fitz.open()
    if add_page:
        document.new_page()
    data = document.tobytes()
    document.close()
    return data


def test_validate_normal_pdf() -> None:
    result = validate_pdf(make_pdf())
    assert result.page_count == 1
    assert result.file_size > 0


def test_reject_invalid_file() -> None:
    with pytest.raises(PDFValidationError, match="valid PDF"):
        validate_pdf(b"this is not a PDF")


def test_reject_empty_upload() -> None:
    with pytest.raises(PDFValidationError, match="empty"):
        validate_pdf(b"")


def test_reject_page_limit() -> None:
    document = fitz.open()
    document.new_page()
    document.new_page()
    data = document.tobytes()
    document.close()
    with pytest.raises(PDFValidationError, match="limit is 1 pages"):
        validate_pdf(data, max_pages=1)


def test_reject_file_size_limit() -> None:
    with pytest.raises(PDFValidationError, match="too large"):
        validate_pdf(make_pdf(), max_size_bytes=10)


def test_sanitize_filename() -> None:
    assert sanitize_filename("../My unsafe title?.pdf") == "My_unsafe_title"
    assert sanitize_filename("...", fallback="book") == "book"


def test_reads_pdf_title_and_author_metadata() -> None:
    document = fitz.open()
    document.new_page()
    document.set_metadata({"title": "A Sample Title", "author": "A. Writer"})
    data = document.tobytes()
    document.close()
    result = validate_pdf(data)
    assert result.title == "A Sample Title"
    assert result.author == "A. Writer"
