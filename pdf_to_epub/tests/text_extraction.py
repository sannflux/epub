from __future__ import annotations

import io

import fitz
from PIL import Image

from converter.pdf_extractor import (
    DocumentElement,
    TextSpan,
    _merge_adjacent_line_elements,
    extract_images_from_pdf,
    extract_pdf_content,
)


def make_text_pdf(page_count: int = 1, *, add_image: bool = False) -> bytes:
    document = fitz.open()
    for index in range(page_count):
        page = document.new_page(width=595, height=842)
        page.insert_text((60, 70), f"Chapter {index + 1}", fontsize=20, fontname="helv")
        page.insert_textbox(
            fitz.Rect(60, 110, 520, 220),
            "This is a sample paragraph with several words.\n"
            "The second visual line belongs to the same paragraph.\n"
            "A final line completes the paragraph.",
            fontsize=11,
            fontname="helv",
        )
        if add_image and index == 0:
            image_buffer = io.BytesIO()
            Image.new("RGB", (80, 50), "blue").save(image_buffer, format="PNG")
            page.insert_image(fitz.Rect(60, 260, 220, 360), stream=image_buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


def test_extracts_paragraph_text_and_does_not_split_every_line() -> None:
    extracted = extract_pdf_content(make_text_pdf())
    text_elements = [element for element in extracted.pages[0].elements if element.kind == "text"]
    assert extracted.character_count > 50
    assert any("second visual line belongs" in element.text for element in text_elements)
    assert len(text_elements) <= 2


def test_extracts_multiple_pages() -> None:
    extracted = extract_pdf_content(make_text_pdf(page_count=3))
    assert len(extracted.pages) == 3
    assert extracted.pages_with_text == 3
    assert "Chapter 3" in extracted.text


def test_extracts_and_deduplicates_images() -> None:
    extracted = extract_pdf_content(make_text_pdf(add_image=True))
    assert extracted.image_count == 1
    assert any(element.kind == "image" for element in extracted.pages[0].elements)


def test_blank_page_has_no_text_but_remains_extractable_for_ocr() -> None:
    document = fitz.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    extracted = extract_pdf_content(data)
    assert extracted.character_count == 0
    assert len(extracted.pages) == 1
    assert any("No selectable text" in warning for warning in extracted.warnings)


def test_multi_column_layout_reads_left_column_before_right() -> None:
    document = fitz.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((60, 100), "LEFT ONE", fontsize=11)
    page.insert_text((320, 100), "RIGHT ONE", fontsize=11)
    page.insert_text((60, 130), "LEFT TWO", fontsize=11)
    page.insert_text((320, 130), "RIGHT TWO", fontsize=11)
    data = document.tobytes()
    document.close()

    extracted = extract_pdf_content(data)
    paragraphs = [element.text for element in extracted.pages[0].elements if element.kind == "text"]
    assert len(paragraphs) == 4
    assert paragraphs.index("LEFT ONE") < paragraphs.index("LEFT TWO")
    assert paragraphs.index("LEFT TWO") < paragraphs.index("RIGHT ONE")
    assert paragraphs.index("RIGHT ONE") < paragraphs.index("RIGHT TWO")


def test_adjacent_line_blocks_are_merged_into_one_paragraph() -> None:
    first = DocumentElement(
        kind="text", bbox=(60, 50, 230, 65), page_number=1,
        spans=[TextSpan("This paragraph continues", font_size=12)],
    )
    second = DocumentElement(
        kind="text", bbox=(60, 65, 220, 80), page_number=1,
        spans=[TextSpan("on the next visual line.", font_size=12)],
    )
    result = _merge_adjacent_line_elements([first, second], page_width=600)
    assert len(result) == 1
    assert result[0].text == "This paragraph continues on the next visual line."


def test_overprinted_text_is_not_emitted_twice() -> None:
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    # Simulate a PDF with a visible text layer and an overprinted duplicate.
    page.insert_text((60, 100), "This line should appear only once.", fontsize=12)
    page.insert_text((60, 100), "This line should appear only once.", fontsize=12)
    data = document.tobytes()
    document.close()

    extracted = extract_pdf_content(data)
    assert extracted.text.count("This line should appear only once.") == 1


def test_unreadable_image_block_uses_matching_image_xref(monkeypatch) -> None:
    image_buffer = io.BytesIO()
    Image.new("RGB", (80, 50), "blue").save(image_buffer, format="PNG")
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(60, 260, 220, 360), stream=image_buffer.getvalue())

    original_get_text = fitz.Page.get_text

    def hide_inline_image_bytes(self, option="text", *args, **kwargs):
        result = original_get_text(self, option, *args, **kwargs)
        if option == "dict":
            for block in result.get("blocks", []):
                if block.get("type") == 1:
                    block["image"] = b""
                    block.pop("xref", None)
        return result

    monkeypatch.setattr(fitz.Page, "get_text", hide_inline_image_bytes)
    extracted_images = extract_images_from_pdf(document)
    document.close()

    assert len(extracted_images.assets) == 1
    assert extracted_images.elements_by_page[1][0].kind == "image"
    assert not extracted_images.warnings
