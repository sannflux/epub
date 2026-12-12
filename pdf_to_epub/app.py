"""Streamlit user interface for a local PDF-to-reflowable-EPUB converter."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import streamlit as st

from converter.epub_generator import create_epub
from converter.ocr import OCRDependencyError, perform_ocr
from converter.pdf_extractor import ExtractedDocument, extract_pdf_content
from converter.validators import PDFValidationError, sanitize_filename, validate_pdf

APP_TITLE = "PDF to EPUB Converter"
MAX_UPLOAD_MB = 50
MAX_PAGES = 500


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📚",
        layout="centered",
    )
    st.title("📚 PDF to EPUB Converter")
    st.write(
        "Turn a text-based PDF into one **reflowable EPUB 3** file. The app extracts "
        "text and available images locally, so the result can adapt to different screen sizes."
    )
    st.caption(
        "No third-party conversion API is called. Hosted deployments process uploads on their app server; run locally when you need local-machine-only processing."
    )

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        accept_multiple_files=False,
        max_upload_size=MAX_UPLOAD_MB,
        help=f"One PDF at a time. Maximum upload size: {MAX_UPLOAD_MB} MB.",
    )
    if uploaded_file is None:
        st.info("Upload a PDF to see its details and conversion settings.")
        _show_limit_note()
        return

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:12]
    if st.session_state.get("pdf_info_hash") == file_hash:
        pdf_info = st.session_state["pdf_info"]
    else:
        try:
            pdf_info = validate_pdf(
                pdf_bytes,
                max_size_bytes=MAX_UPLOAD_MB * 1024 * 1024,
                max_pages=MAX_PAGES,
            )
            st.session_state["pdf_info"] = pdf_info
            st.session_state["pdf_info_hash"] = file_hash
        except PDFValidationError as exc:
            st.error(str(exc))
            return

    fallback_title = Path(uploaded_file.name).stem.replace("_", " ").replace("-", " ").strip()
    initial_title = pdf_info.title or fallback_title or "Converted PDF"
    initial_author = pdf_info.author

    # Extract once per uploaded file so users can inspect text statistics before
    # choosing to convert. Session state avoids repeating this work on form reruns.
    if st.session_state.get("preview_hash") != file_hash:
        try:
            with st.spinner("Inspecting PDF text and embedded images…"):
                st.session_state["preview_document"] = extract_pdf_content(pdf_bytes)
                st.session_state["preview_hash"] = file_hash
                # Discard any stale conversion result when the source PDF changes.
                st.session_state.pop("conversion_result", None)
        except Exception as exc:
            st.error(f"The PDF could not be inspected: {exc}")
            return
    preview_document = st.session_state["preview_document"]

    st.subheader("Document information")
    info_col1, info_col2, info_col3 = st.columns(3)
    info_col1.metric("Pages", f"{pdf_info.page_count:,}")
    info_col2.metric("PDF size", _format_bytes(pdf_info.file_size))
    info_col3.metric("Pages with text", f"{preview_document.pages_with_text:,}")
    st.write(f"**Filename:** `{uploaded_file.name}`")

    stats_col1, stats_col2, stats_col3 = st.columns(3)
    stats_col1.metric("Extracted characters", f"{preview_document.character_count:,}")
    stats_col2.metric("Extracted words", f"{preview_document.word_count:,}")
    stats_col3.metric("Figures found", f"{preview_document.image_count:,}")
    for warning in preview_document.warnings:
        st.warning(warning)

    st.subheader("EPUB details")
    epub_title = st.text_input(
        "EPUB title",
        value=initial_title[:300],
        max_chars=300,
        key=f"epub_title_{file_hash}",
        help="Prefilled from PDF metadata or the filename. You can edit it.",
    )
    epub_author = st.text_input(
        "Author",
        value=initial_author[:300],
        max_chars=300,
        key=f"epub_author_{file_hash}",
        help="Prefilled from PDF metadata when available.",
    )
    enable_ocr = st.checkbox(
        "Enable OCR for pages with little or no selectable text",
        value=False,
        key=f"enable_ocr_{file_hash}",
        help="OCR is optional. Normal text-based PDF conversion does not need Tesseract.",
    )
    ocr_language = "eng"
    if enable_ocr:
        ocr_language = st.selectbox(
            "OCR language",
            options=["eng", "ind", "eng+ind"],
            format_func={
                "eng": "English",
                "ind": "Indonesian",
                "eng+ind": "English + Indonesian",
            }.get,
            key=f"ocr_language_{file_hash}",
            help="The corresponding Tesseract language data must be installed.",
        )
        st.caption(
            "OCR requires both the Python package pytesseract and the separate Tesseract "
            "application. See README.md for installation steps."
        )
    convert_clicked = st.button(
        "Convert to EPUB",
        type="primary",
        width="stretch",
        key=f"convert_{file_hash}",
    )

    if convert_clicked:
        # Do not leave an earlier EPUB visible if this conversion attempt fails.
        st.session_state.pop("conversion_result", None)
        if not epub_title.strip():
            st.error("Enter a title for the EPUB before converting.")
            return

        progress = st.progress(0, text="Preparing conversion…")
        status = st.empty()
        try:
            status.info("Preparing the extracted PDF content…")
            progress.progress(15, text="PDF inspection complete")
            extracted = copy.deepcopy(preview_document)

            ocr_page_count = 0
            if enable_ocr:
                status.info("Checking scanned pages and running local OCR where needed…")

                def ocr_progress(current: int, total: int, label: str) -> None:
                    fraction = current / max(total, 1)
                    progress.progress(min(78, 65 + int(fraction * 13)), text=f"{label} ({current}/{total})")

                extracted = perform_ocr(
                    pdf_bytes,
                    extracted,
                    language=ocr_language,
                    progress_callback=ocr_progress,
                )
                ocr_page_count = len(extracted.ocr_pages)

            if extracted.character_count == 0:
                raise ValueError(
                    "No readable text was extracted. This PDF may be blank or scanned. "
                    "Enable OCR for scanned pages and check that Tesseract language data is installed."
                )

            status.info("Building and validating the EPUB 3 package…")
            progress.progress(85, text="Generating one EPUB file…")
            epub_bytes = create_epub(
                extracted,
                title=epub_title,
                author=epub_author,
            )
            progress.progress(100, text="Conversion complete")
            status.empty()

            output_stem = sanitize_filename(epub_title, fallback="converted-book")
            output_filename = f"{output_stem}.epub"
            st.session_state["conversion_result"] = {
                "source_hash": file_hash,
                "epub_bytes": epub_bytes,
                "filename": output_filename,
                "title": epub_title.strip(),
                "author": epub_author.strip(),
                "character_count": extracted.character_count,
                "word_count": extracted.word_count,
                "image_count": extracted.image_count,
                "page_count": pdf_info.page_count,
                "pages_with_text": extracted.pages_with_text,
                "ocr_page_count": ocr_page_count,
                "chapter_count": _count_epub_chapters(extracted),
                "warnings": list(extracted.warnings),
            }
        except OCRDependencyError as exc:
            progress.empty()
            status.empty()
            st.error(str(exc))
            st.info(
                "OCR is optional. You can turn it off and convert a PDF that already contains selectable text."
            )
        except (PDFValidationError, ValueError, RuntimeError) as exc:
            progress.empty()
            status.empty()
            st.error(str(exc))
        except Exception as exc:  # Keep unexpected exceptions user-readable, without a traceback.
            progress.empty()
            status.empty()
            st.error(f"Conversion failed unexpectedly: {exc}")

    result = st.session_state.get("conversion_result")
    if result and result.get("source_hash") == file_hash:
        st.success("Your EPUB is ready.")
        st.subheader("Conversion summary")
        sum_col1, sum_col2, sum_col3 = st.columns(3)
        sum_col1.metric("Text characters", f"{result['character_count']:,}")
        sum_col2.metric("Words", f"{result['word_count']:,}")
        sum_col3.metric("Figures", f"{result['image_count']:,}")
        st.write(
            f"**Chapters:** {result['chapter_count']}  ·  "
            f"**Pages with selectable/OCR text:** {result['pages_with_text']}/{result['page_count']}  ·  "
            f"**OCR pages:** {result['ocr_page_count']}  ·  "
            f"**EPUB size:** {_format_bytes(len(result['epub_bytes']))}"
        )
        for warning in result["warnings"]:
            st.warning(warning)
        st.download_button(
            label="Download EPUB",
            data=result["epub_bytes"],
            file_name=result["filename"],
            mime="application/epub+zip",
            type="primary",
            width="stretch",
            on_click="ignore",
            key=f"download_epub_{file_hash}",
        )
    else:
        _show_limit_note()


def _count_epub_chapters(extracted_document: ExtractedDocument) -> int:
    from converter.pdf_extractor import detect_document_structure

    return len(detect_document_structure(extracted_document))


def _format_bytes(value: int) -> str:
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.2f} MB"


def _show_limit_note() -> None:
    st.caption(
        f"Limits: {MAX_UPLOAD_MB} MB per PDF and {MAX_PAGES} pages. "
        "The converter prioritizes readable reflowable text over exact PDF page layout."
    )


if __name__ == "__main__":
    main()
