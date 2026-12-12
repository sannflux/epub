from __future__ import annotations

import io
import zipfile

import pytest

from converter.epub_generator import create_epub, validate_epub
from converter.pdf_extractor import extract_pdf_content
from converter.validators import EPUBValidationError


def make_pdf(*, add_image: bool = False) -> bytes:
    import fitz
    from PIL import Image

    document = fitz.open()
    for index in range(2):
        page = document.new_page()
        page.insert_text((60, 70), f"Chapter {index + 1}", fontsize=20)
        page.insert_textbox(
            fitz.Rect(60, 100, 530, 250),
            f"This is the body text for chapter number {index + 1}. It should remain readable in an EPUB.",
            fontsize=12,
        )
        if add_image and index == 0:
            image_buffer = io.BytesIO()
            Image.new("RGB", (90, 55), "green").save(image_buffer, format="PNG")
            page.insert_image(fitz.Rect(60, 280, 240, 390), stream=image_buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


def make_minimal_epub(*, missing_image_reference: bool = False) -> bytes:
    """Build a tiny standards-shaped archive to exercise the EPUB validator."""

    container_xml = b'''<?xml version="1.0"?>
    <container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">
      <rootfiles><rootfile full-path="EPUB/content.opf" media-type="application/oebps-package+xml" /></rootfiles>
    </container>'''
    package_xml = b'''<?xml version="1.0"?>
    <package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book-id">
      <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
        <dc:identifier id="book-id">urn:uuid:test</dc:identifier>
        <dc:title>Validator Test Book</dc:title>
        <dc:language>en</dc:language>
        <dc:creator>Test Author</dc:creator>
        <meta property="dcterms:modified">2026-12-12T00:00:00Z</meta>
      </metadata>
      <manifest>
        <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav" />
        <item id="chapter" href="chapter_001.xhtml" media-type="application/xhtml+xml" />
        <item id="style" href="book.css" media-type="text/css" />
        <item id="image" href="images/pixel.png" media-type="image/png" />
      </manifest>
      <spine><itemref idref="nav" /><itemref idref="chapter" /></spine>
    </package>'''
    chapter_image = "images/missing.png" if missing_image_reference else "images/pixel.png"
    chapter_xhtml = f'''<?xml version="1.0"?>
    <html xmlns="http://www.w3.org/1999/xhtml"><head><title>First Chapter</title>
    <link rel="stylesheet" href="book.css" /></head><body><h1>First Chapter</h1>
    <p>Readable paragraph.</p><img src="{chapter_image}" alt="Tiny image" /></body></html>'''.encode()
    nav_xhtml = b'''<?xml version="1.0"?>
    <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
      <head><title>Navigation</title></head><body><nav epub:type="toc"><h1>Contents</h1>
      <ol><li><a href="chapter_001.xhtml">First Chapter</a></li></ol></nav></body>
    </html>'''

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(
            "mimetype",
            b"application/epub+zip",
            compress_type=zipfile.ZIP_STORED,
        )
        archive.writestr("META-INF/container.xml", container_xml)
        archive.writestr("EPUB/content.opf", package_xml)
        archive.writestr("EPUB/nav.xhtml", nav_xhtml)
        archive.writestr("EPUB/chapter_001.xhtml", chapter_xhtml)
        archive.writestr("EPUB/book.css", b"body { line-height: 1.5; }")
        archive.writestr("EPUB/images/pixel.png", b"test-image-payload")
    return output.getvalue()


def test_epub_zip_structure_metadata_navigation_and_references() -> None:
    output = make_minimal_epub()
    validate_epub(output)
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        assert archive.namelist()[0] == "mimetype"
        assert archive.read("mimetype") == b"application/epub+zip"
        assert "META-INF/container.xml" in archive.namelist()
        opf = archive.read("EPUB/content.opf").decode("utf-8")
        nav = archive.read("EPUB/nav.xhtml").decode("utf-8")
        assert "Validator Test Book" in opf
        assert "Test Author" in opf
        assert 'properties="nav"' in opf
        assert "First Chapter" in nav


def test_epub_validator_rejects_missing_local_reference() -> None:
    with pytest.raises(EPUBValidationError, match="missing resource"):
        validate_epub(make_minimal_epub(missing_image_reference=True))


def test_epub_validator_rejects_malformed_archive() -> None:
    with pytest.raises(EPUBValidationError):
        validate_epub(b"not an epub zip")


def test_epub_generation_uses_ebooklib_and_validates_output() -> None:
    pytest.importorskip("ebooklib", reason="Install EbookLib with requirements.txt to run writer integration tests")
    extracted = extract_pdf_content(make_pdf())
    output = create_epub(extracted, title="Sample Book", author="Test Author")
    validate_epub(output)
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        assert archive.namelist()[0] == "mimetype"
        assert any(name.endswith(".opf") for name in archive.namelist())
        assert any(name.endswith("nav.xhtml") for name in archive.namelist())
        assert any("chapter_" in name for name in archive.namelist())
        opf_name = next(name for name in archive.namelist() if name.endswith(".opf"))
        opf = archive.read(opf_name).decode("utf-8")
        assert "Sample Book" in opf
        assert "Test Author" in opf


def test_epub_generation_embeds_images_and_validates_local_paths() -> None:
    pytest.importorskip("ebooklib", reason="Install EbookLib with requirements.txt to run writer integration tests")
    extracted = extract_pdf_content(make_pdf(add_image=True))
    output = create_epub(extracted, title="Book with Image")
    validate_epub(output)
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        assert any(name.startswith("EPUB/images/") for name in archive.namelist())
        chapter_name = next(name for name in archive.namelist() if name.endswith("chapter_001.xhtml"))
        chapter = archive.read(chapter_name).decode("utf-8")
        assert "images/" in chapter
