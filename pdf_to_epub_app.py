from __future__ import annotations

import re
import uuid
from html import escape
from io import BytesIO
from pathlib import Path

import fitz  # PyMuPDF
import streamlit as st
from ebooklib import epub


st.set_page_config(
    page_title="PDF to EPUB Converter",
    page_icon="📚",
    layout="centered",
)


BOOK_CSS = """
body {
    font-family: serif;
    line-height: 1.55;
    margin: 5%;
    word-wrap: break-word;
}
h1, h2, h3 {
    font-family: sans-serif;
    line-height: 1.25;
}
h1 {
    font-size: 1.65em;
    margin: 0 0 1em;
}
h2 {
    font-size: 1.25em;
    margin: 1.5em 0 0.8em;
}
p {
    margin: 0 0 0.85em;
    text-indent: 1.2em;
}
.first-paragraph {
    text-indent: 0;
}
hr.page-separator {
    border: 0;
    border-top: 1px solid #cccccc;
    margin: 1.5em 0;
}
"""


def clean_text_block(raw_text: str) -> str:
    """Turn PDF text-block line breaks into readable, reflowable paragraphs."""
    raw_text = raw_text.replace("\u00ad", "")  # soft hyphen
    lines = [line.strip() for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    output = lines[0]
    for line in lines[1:]:
        # Rejoin words split by end-of-line hyphenation.
        if output.endswith("-") and line[:1].islower():
            output = output[:-1] + line
        else:
            output += " " + line

    return re.sub(r"\s+", " ", output).strip()


def extract_pdf_pages(pdf_bytes: bytes) -> tuple[list[list[str]], int, int]:
    """Return paragraphs grouped by page, total pages, and pages with no text."""
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[list[str]] = []
    pages_without_text = 0

    try:
        for page in document:
            paragraphs: list[str] = []
            # PyMuPDF's positional sorting usually gives a sensible reading order
            # for ordinary single-column books.
            blocks = page.get_text("blocks", sort=True)
            for block in blocks:
                if len(block) < 7:
                    continue
                block_text = block[4]
                block_type = block[6]
                if block_type != 0 or not isinstance(block_text, str):
                    continue

                paragraph = clean_text_block(block_text)
                if paragraph:
                    paragraphs.append(paragraph)

            if not paragraphs:
                pages_without_text += 1
            pages.append(paragraphs)
    finally:
        document.close()

    return pages, len(pages), pages_without_text


def build_epub(
    pages: list[list[str]],
    title: str,
    author: str,
    language: str,
    pages_per_section: int,
) -> bytes:
    book = epub.EpubBook()
    book.set_identifier(uuid.uuid4().hex)
    book.set_title(title)
    book.set_language(language)
    if author.strip():
        book.add_author(author.strip())

    style = epub.EpubItem(
        uid="book_style",
        file_name="styles/book.css",
        media_type="text/css",
        content=BOOK_CSS,
    )
    book.add_item(style)

    # Group several PDF pages into each EPUB navigation section.
    sections: list[epub.EpubHtml] = []
    total_pages = len(pages)

    for start in range(0, total_pages, pages_per_section):
        section_number = len(sections) + 1
        end = min(start + pages_per_section, total_pages)
        section_title = f"Part {section_number}"

        html_parts = [f'<h2>{escape(section_title)}</h2>']
        first_paragraph = True
        for page_index in range(start, end):
            for paragraph in pages[page_index]:
                css_class = ' class="first-paragraph"' if first_paragraph else ""
                html_parts.append(f"<p{css_class}>{escape(paragraph)}</p>")
                first_paragraph = False

        section = epub.EpubHtml(
            uid=f"section_{section_number}",
            file_name=f"text/section_{section_number:03d}.xhtml",
            title=section_title,
            lang=language,
        )
        section.content = "\n".join(html_parts)
        section.add_item(style)
        book.add_item(section)
        sections.append(section)

    if not sections:
        raise ValueError("No readable text was found in this PDF.")

    book.toc = tuple(sections)
    book.spine = ["nav", *sections]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    output = BytesIO()
    epub.write_epub(output, book)
    return output.getvalue()


st.title("📚 PDF to EPUB Converter")
st.write(
    "Convert a text-based PDF into a reflowable EPUB that is easier to read "
    "on a phone or e-reader."
)

uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_pdf is not None:
    file_stem = Path(uploaded_pdf.name).stem
    suggested_title = re.sub(r"[_]+", " ", file_stem).strip() or "Converted Book"

    with st.form("conversion_form"):
        title = st.text_input("Book title", value=suggested_title)
        author = st.text_input("Author (optional)")
        language = st.text_input(
            "Book language code",
            value="en",
            help="Use a short language code, such as 'en' for English or 'id' for Indonesian.",
        )

        pages_per_section = st.slider(
            "PDF pages per EPUB section",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="Controls how many entries appear in the EPUB table of contents.",
        )
        submitted = st.form_submit_button("Convert to EPUB", type="primary")

    if submitted:
        if not title.strip():
            st.error("Please enter a book title.")
        elif not re.fullmatch(r"[a-zA-Z0-9-]{2,12}", language.strip()):
            st.error("Use a valid language code, such as 'en' or 'id'.")
        else:
            try:
                with st.spinner("Extracting PDF text and creating EPUB…"):
                    pdf_bytes = uploaded_pdf.getvalue()
                    pages, page_count, empty_pages = extract_pdf_pages(pdf_bytes)
                    total_characters = sum(
                        len(paragraph)
                        for page in pages
                        for paragraph in page
                    )

                    if total_characters < 100:
                        st.error(
                            "Very little selectable text was found. This PDF may be "
                            "scanned or image-based. This app does not run OCR, so "
                            "it cannot convert that file reliably."
                        )
                    else:
                        epub_bytes = build_epub(
                            pages=pages,
                            title=title.strip(),
                            author=author,
                            language=language.strip(),
                            pages_per_section=pages_per_section,
                        )

                        output_name = re.sub(r"[^\w.-]+", "_", title.strip())
                        output_name = output_name.strip("._") or "converted_book"
                        output_name += ".epub"

                        st.success("EPUB created successfully.")
                        col1, col2 = st.columns(2)
                        col1.metric("PDF pages", page_count)
                        col2.metric("Extracted characters", f"{total_characters:,}")

                        if empty_pages:
                            st.warning(
                                f"{empty_pages} of {page_count} pages had no extractable text. "
                                "They may contain images, diagrams, or scanned content "
                                "that this text-only converter does not include."
                            )

                        st.download_button(
                            label="⬇️ Download EPUB",
                            data=epub_bytes,
                            file_name=output_name,
                            mime="application/epub+zip",
                            type="primary",
                        )
            except Exception as exc:
                st.error(f"Conversion failed: {exc}")

st.divider()
st.caption(
    "Note: This converts selectable text and basic paragraph structure. "
    "It does not preserve the exact PDF layout, embedded images, complex tables, "
    "or scanned pages. Always check the EPUB before relying on it."
)
