"""Extract reflowable text and embedded raster images from PDF files."""

from __future__ import annotations

import hashlib
import io
import re
import statistics
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

import fitz
from PIL import Image, ImageStat, UnidentifiedImageError

from .validators import PDFValidationError, validate_pdf

ElementKind = Literal["text", "image"]
ProgressCallback = Callable[[int, int, str], None]
MAX_SINGLE_IMAGE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_EDGE = 16_000


@dataclass(frozen=True)
class TextSpan:
    """A text run with its original basic emphasis information."""

    text: str
    bold: bool = False
    italic: bool = False
    font_size: float = 0.0
    font_name: str = ""


@dataclass
class DocumentElement:
    """A text paragraph/heading or an image in approximate reading order."""

    kind: ElementKind
    bbox: tuple[float, float, float, float]
    page_number: int
    spans: list[TextSpan] = field(default_factory=list)
    heading_level: int | None = None
    image_name: str | None = None

    @property
    def text(self) -> str:
        return "".join(span.text for span in self.spans).strip()


@dataclass
class ExtractedPage:
    page_number: int
    width: float
    height: float
    elements: list[DocumentElement] = field(default_factory=list)
    used_ocr: bool = False

    @property
    def text(self) -> str:
        return "\n".join(element.text for element in self.elements if element.kind == "text")

    @property
    def character_count(self) -> int:
        return len(re.sub(r"\s+", "", self.text))


@dataclass(frozen=True)
class ImageAsset:
    name: str
    media_type: str
    data: bytes
    page_number: int


@dataclass
class ImageExtraction:
    assets: dict[str, ImageAsset] = field(default_factory=dict)
    elements_by_page: dict[int, list[DocumentElement]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractedDocument:
    pages: list[ExtractedPage]
    images: dict[str, ImageAsset]
    # A rasterized first-page preview is embedded as the EPUB front cover.
    # The text content remains reflowable; this is only the normal cover asset.
    cover_image_data: bytes | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)

    @property
    def character_count(self) -> int:
        return len(re.sub(r"\s+", "", self.text))

    @property
    def word_count(self) -> int:
        return len(re.findall(r"\b\w+\b", self.text, flags=re.UNICODE))

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def pages_with_text(self) -> int:
        return sum(bool(page.text.strip()) for page in self.pages)

    @property
    def ocr_pages(self) -> list[int]:
        return [page.page_number for page in self.pages if page.used_ocr]


@dataclass(frozen=True)
class ChapterPlan:
    title: str
    elements: list[DocumentElement]
    start_page: int
    end_page: int


def extract_pdf_metadata(pdf_bytes: bytes) -> dict[str, str | int]:
    """Return title, author, page count, and file size for a PDF upload."""

    info = validate_pdf(pdf_bytes)
    return {
        "title": info.title,
        "author": info.author,
        "page_count": info.page_count,
        "file_size": info.file_size,
    }


def extract_images_from_pdf(document: fitz.Document) -> ImageExtraction:
    """Extract displayed images, using XObjects or a cropped-render fallback.

    Some PDFs expose an image block without its encoded bytes (for example,
    image masks or unusual inline objects). In that case, look up the image
    XObject by its page rectangle. As a final fallback, rasterize only that
    image block's rectangle. Unreadable-image warnings are grouped by page.
    """

    result = ImageExtraction()
    total_bytes = 0
    skipped_image_pages: set[int] = set()

    for page_index in range(document.page_count):
        page = document.load_page(page_index)
        page_number = page_index + 1
        try:
            page_data = page.get_text("dict", sort=False)
        except Exception:
            # Text extraction is performed separately; an image inspection
            # failure should not abort conversion of readable page text.
            result.warnings.append(
                f"Page {page_number}: image inspection failed; available text will still be converted."
            )
            continue

        for block in page_data.get("blocks", []):
            if block.get("type") != 1:
                continue

            bbox = _safe_bbox(
                block.get("bbox"), float(page.rect.width), float(page.rect.height)
            )
            normalized_image = _normalize_block_image(document, page, block, bbox)
            if normalized_image is None:
                # Low-information background textures are commonly exposed
                # by PDFs as image blocks even when they are only decorative
                # paper grain. They are not useful as stand-alone EPUB figures.
                skipped_image_pages.add(page_number)
                continue

            normalized, extension, media_type = normalized_image
            if len(normalized) > MAX_SINGLE_IMAGE_BYTES:
                result.warnings.append(
                    f"Page {page_number}: an image larger than 16 MB was skipped."
                )
                continue

            digest = hashlib.sha256(normalized).hexdigest()[:16]
            name = f"image_{digest}.{extension}"
            if name not in result.assets:
                if total_bytes + len(normalized) > MAX_TOTAL_IMAGE_BYTES:
                    result.warnings.append(
                        "Further images were skipped because the 64 MB image budget was reached."
                    )
                    continue
                result.assets[name] = ImageAsset(
                    name=name,
                    media_type=media_type,
                    data=normalized,
                    page_number=page_number,
                )
                total_bytes += len(normalized)

            image_element = DocumentElement(
                kind="image",
                bbox=bbox,
                page_number=page_number,
                image_name=name,
            )
            existing = result.elements_by_page.setdefault(page_number, [])
            if not any(
                item.kind == "image"
                and item.image_name == name
                and _bbox_overlap_ratio(item.bbox, bbox) >= 0.90
                for item in existing
            ):
                existing.append(image_element)

    for page_number in sorted(skipped_image_pages):
        result.warnings.append(
            f"Page {page_number}: a blank or unsupported image block was omitted."
        )

    return result


def _normalize_block_image(
    document: fitz.Document,
    page: fitz.Page,
    block: dict,
    bbox: tuple[float, float, float, float],
) -> tuple[bytes, str, str] | None:
    """Decode an image block, recovering vector overlays when needed.

    Some PDF pages place a low-detail texture image underneath vector artwork.
    Extracting only the raster XObject makes that figure look blank in an EPUB.
    Keep a good embedded image at its original quality, but when it is nearly
    uniform, render the displayed rectangle from the page so vector overlays,
    masks, and compositing are captured. If the rendered result is still
    nearly uniform, omit it rather than inserting a large blank rectangle.
    """

    direct_data = block.get("image")
    direct = _try_normalize_image(direct_data) if direct_data else None
    if direct is not None:
        if not _is_low_information_image(direct[0]):
            return direct

        # A near-white/near-uniform XObject is often just a paper texture or
        # transparency mask. Render the actual page area before deciding that
        # the image is blank; vector artwork may be layered over it.
        rendered = _render_image_rectangle(page, bbox)
        if rendered is not None:
            if _is_low_information_image(rendered[0]):
                return None
            return rendered
        return None

    candidate_xrefs: list[int] = []
    try:
        block_xref = int(block.get("xref") or 0)
        if block_xref > 0:
            candidate_xrefs.append(block_xref)
    except (TypeError, ValueError):
        pass

    # `get_text('dict')` does not always include an xref. Match image XObjects
    # by their placement rectangle rather than guessing from image-list order.
    try:
        for image_info in page.get_images(full=True):
            xref = int(image_info[0])
            if xref <= 0 or xref in candidate_xrefs:
                continue
            try:
                rectangles = page.get_image_rects(xref)
            except Exception:
                rectangles = []
            if any(
                _bbox_overlap_ratio(bbox, tuple(float(v) for v in rect)) >= 0.45
                for rect in rectangles
            ):
                candidate_xrefs.append(xref)
    except Exception:
        pass

    for xref in candidate_xrefs:
        try:
            extracted = document.extract_image(xref)
            decoded = _try_normalize_image(extracted.get("image"))
            if decoded is not None:
                if not _is_low_information_image(decoded[0]):
                    return decoded
                rendered = _render_image_rectangle(page, bbox)
                if rendered is not None:
                    if _is_low_information_image(rendered[0]):
                        return None
                    return rendered
                return None
        except Exception:
            continue

    # Last-resort local fallback for unusual image encodings/masks. This only
    # rasterizes the image's bounding rectangle, not the whole PDF page.
    rendered = _render_image_rectangle(page, bbox)
    if rendered is not None and _is_low_information_image(rendered[0]):
        return None
    return rendered


def _render_image_rectangle(
    page: fitz.Page,
    bbox: tuple[float, float, float, float],
) -> tuple[bytes, str, str] | None:
    """Render the visible page contents inside one image block's rectangle."""

    try:
        rectangle = fitz.Rect(bbox) & page.rect
        if rectangle.is_empty or rectangle.width <= 1 or rectangle.height <= 1:
            return None
        if rectangle.width * rectangle.height > 20_000_000:
            return None
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(1.5, 1.5),
            clip=rectangle,
            colorspace=fitz.csRGB,
            alpha=False,
        )
        return _try_normalize_image(pixmap.tobytes("png"))
    except Exception:
        return None


def _is_low_information_image(raw: bytes) -> bool:
    """Return True for near-uniform pale textures that render as blank blocks.

    A small thumbnail keeps this check inexpensive for large source images.
    The deliberately narrow threshold targets pale paper-like textures while
    retaining diagrams, photos, and even fine black line art on white.
    """

    try:
        with Image.open(io.BytesIO(raw)) as source:
            sample = source.convert("RGB")
            sample.thumbnail((128, 128))
            stats = ImageStat.Stat(sample)
            mean = stats.mean
            deviation = stats.stddev
            luminance = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2]
            return luminance >= 238 and max(deviation) <= 7.5
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def _try_normalize_image(raw: object) -> tuple[bytes, str, str] | None:
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return None
    try:
        return _normalize_image(bytes(raw))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None


def extract_text_from_pdf(
    document: fitz.Document,
    image_extraction: ImageExtraction | None = None,
    *,
    progress_callback: ProgressCallback | None = None,
) -> list[ExtractedPage]:
    """Extract paragraphs and headings while retaining span-level emphasis."""

    image_extraction = image_extraction or ImageExtraction()
    raw_pages: list[tuple[fitz.Page, list[dict], float, float]] = []
    all_font_sizes: list[float] = []

    for page_index in range(document.page_count):
        page = document.load_page(page_index)
        try:
            # TEXTFLAGS_TEXT avoids decoding image payloads a second time; the
            # image pass already stored their bytes and positioned placeholders.
            page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT, sort=False)
        except Exception as exc:
            raise PDFValidationError(
                f"Text extraction failed on page {page_index + 1}: {exc}"
            ) from exc
        blocks = page_dict.get("blocks", [])
        raw_pages.append((page, blocks, float(page.rect.width), float(page.rect.height)))
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    size = span.get("size")
                    if isinstance(size, (int, float)) and size > 0:
                        all_font_sizes.append(float(size))

    typical_font_size = statistics.median(all_font_sizes) if all_font_sizes else 10.0
    pages: list[ExtractedPage] = []
    page_total = len(raw_pages)

    for page_index, (page, blocks, width, height) in enumerate(raw_pages):
        positioned: list[tuple[DocumentElement, int]] = []
        for block_index, block in enumerate(blocks):
            bbox = _safe_bbox(block.get("bbox"), width, height)
            block_type = block.get("type")
            if block_type == 0:
                paragraphs = _block_to_paragraphs(
                    block,
                    page_number=page_index + 1,
                    page_width=width,
                    typical_font_size=typical_font_size,
                )
                for paragraph in paragraphs:
                    positioned.append((paragraph, block_index))

        for image_element in image_extraction.elements_by_page.get(page_index + 1, []):
            positioned.append((image_element, -1))

        ordered = _order_in_reading_sequence(
            [item[0] for item in positioned],
            page_width=width,
        )
        ordered = _deduplicate_overlapping_text_elements(ordered)
        ordered = _merge_adjacent_line_elements(ordered, page_width=width)
        pages.append(
            ExtractedPage(
                page_number=page_index + 1,
                width=width,
                height=height,
                elements=ordered,
            )
        )
        if progress_callback:
            progress_callback(page_index + 1, page_total, "Extracting text and layout")

    return pages


def extract_pdf_content(
    pdf_bytes: bytes,
    *,
    progress_callback: ProgressCallback | None = None,
) -> ExtractedDocument:
    """Extract a PDF into in-memory text/image data and close its PDF handle."""

    validate_pdf(pdf_bytes)
    cover_image_data: bytes | None = None
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            # Google Play Books expects a front-cover image in submitted EPUBs.
            # Rasterize only page 1 for the cover; the book body remains reflowable.
            try:
                cover_image_data = _render_front_cover(document)
            except Exception:
                # Cover recovery is non-fatal here; create_epub() can generate a
                # simple typographic cover if the PDF page cannot be rendered.
                cover_image_data = None
            images = extract_images_from_pdf(document)
            pages = extract_text_from_pdf(
                document,
                images,
                progress_callback=progress_callback,
            )
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(f"The PDF could not be extracted: {exc}") from exc

    warnings = list(images.warnings)
    if not any(page.text.strip() for page in pages):
        warnings.append(
            "No selectable text was found. Enable OCR for scanned pages, or use a PDF with text."
        )
    return ExtractedDocument(
        pages=pages,
        images=images.assets,
        cover_image_data=cover_image_data,
        warnings=warnings,
    )


def _render_front_cover(document: fitz.Document) -> bytes:
    """Render the first PDF page as a compact JPEG cover image."""

    if document.page_count < 1:
        raise ValueError("The PDF has no first page to use as a cover.")

    page = document.load_page(0)
    longest_edge = max(float(page.rect.width), float(page.rect.height))
    if longest_edge <= 0:
        raise ValueError("The first PDF page has invalid dimensions.")

    # Aim for a 1600 px longest edge while capping scale and memory use.
    scale = min(3.0, max(1.5, 1600.0 / longest_edge))
    scale = min(scale, 3200.0 / longest_edge)
    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(scale, scale),
        colorspace=fitz.csRGB,
        alpha=False,
    )
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    # Keep the front cover within a conservative size for mobile readers.
    if max(image.size) > 3200:
        ratio = 3200 / max(image.size)
        image = image.resize(
            (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True, progressive=False)
    return buffer.getvalue()


def detect_document_structure(
    document: ExtractedDocument,
    *,
    max_pages_per_fallback_chapter: int = 12,
) -> list[ChapterPlan]:
    """Create logical chapters from detected top-level headings or page ranges."""

    flat_elements = [element for page in document.pages for element in page.elements]
    if not flat_elements:
        return []

    top_heading_positions = [
        index
        for index, element in enumerate(flat_elements)
        if element.kind == "text" and element.heading_level == 1 and element.text
    ]

    # Only trust heading-driven splitting when at least two likely chapter
    # headings exist. One oversized cover/title alone is not a chapter system.
    if len(top_heading_positions) >= 2:
        plans: list[ChapterPlan] = []
        boundaries = [0, *top_heading_positions, len(flat_elements)]
        for part_index in range(len(boundaries) - 1):
            start = boundaries[part_index]
            end = boundaries[part_index + 1]
            segment = flat_elements[start:end]
            if not any(item.kind == "text" and item.text.strip() for item in segment):
                continue
            heading = next(
                (
                    item.text.strip()
                    for item in segment
                    if item.kind == "text" and item.heading_level == 1 and item.text.strip()
                ),
                "",
            )
            start_page = min(item.page_number for item in segment)
            end_page = max(item.page_number for item in segment)
            if heading:
                title = heading[:100]
            elif start == 0:
                title = "Introduction"
            else:
                title = f"Pages {start_page}–{end_page}"
            plans.append(
                ChapterPlan(
                    title=title,
                    elements=segment,
                    start_page=start_page,
                    end_page=end_page,
                )
            )
        return plans

    plans = []
    pages = document.pages
    for start_index in range(0, len(pages), max_pages_per_fallback_chapter):
        page_group = pages[start_index : start_index + max_pages_per_fallback_chapter]
        group_elements = [element for page in page_group for element in page.elements]
        if not any(item.kind == "text" and item.text.strip() for item in group_elements):
            continue
        first_heading = next(
            (
                element.text.strip()
                for element in group_elements
                if element.kind == "text" and element.heading_level in {1, 2} and element.text.strip()
            ),
            "",
        )
        start_page = page_group[0].page_number
        end_page = page_group[-1].page_number
        title = first_heading[:100] if first_heading else f"Pages {start_page}–{end_page}"
        plans.append(
            ChapterPlan(
                title=title,
                elements=group_elements,
                start_page=start_page,
                end_page=end_page,
            )
        )
    return plans


def _normalize_image(raw: bytes) -> tuple[bytes, str, str]:
    """Validate and normalize an image to a widely supported EPUB format."""

    with Image.open(io.BytesIO(raw)) as source:
        if source.width <= 0 or source.height <= 0:
            raise ValueError("image has invalid dimensions")
        if max(source.width, source.height) > MAX_IMAGE_EDGE or source.width * source.height > 20_000_000:
            raise ValueError("image dimensions exceed the safe processing limit")
        source.load()

        image_format = (source.format or "").upper()
        if image_format == "JPEG" and source.mode in {"RGB", "L"}:
            return raw, "jpg", "image/jpeg"
        if image_format == "PNG":
            return raw, "png", "image/png"

        output = io.BytesIO()
        has_alpha = "A" in source.getbands() or "transparency" in source.info
        converted = source.convert("RGBA" if has_alpha else "RGB")
        converted.save(output, format="PNG", optimize=True)
        return output.getvalue(), "png", "image/png"


def _block_to_paragraphs(
    block: dict,
    *,
    page_number: int,
    page_width: float,
    typical_font_size: float,
) -> list[DocumentElement]:
    """Turn text lines into paragraphs without making one paragraph per line."""

    lines = _deduplicate_raw_lines(block.get("lines", []))
    line_groups: list[list[dict]] = []
    previous_bottom: float | None = None
    previous_height = 0.0
    previous_x0: float | None = None

    for line in lines:
        bbox = _safe_bbox(line.get("bbox"), 0.0, 0.0)
        x0, y0, _, y1 = bbox
        line_height = max(1.0, y1 - y0)
        gap = (y0 - previous_bottom) if previous_bottom is not None else 0.0
        threshold = max(6.0, min(18.0, max(previous_height, line_height) * 0.75))
        # Some PDFs put both columns into a single text block. A large jump in
        # the line's x-origin signals a column transition, not a wrapped line.
        x_jump = (
            previous_x0 is not None
            and abs(x0 - previous_x0) > max(28.0, page_width * 0.08)
        )
        if line_groups and (gap > threshold or x_jump):
            line_groups.append([line])
        elif line_groups:
            line_groups[-1].append(line)
        else:
            line_groups.append([line])
        previous_bottom = y1
        previous_height = line_height
        previous_x0 = x0

    results: list[DocumentElement] = []
    for group in line_groups:
        group_spans: list[TextSpan] = []
        group_bbox: list[tuple[float, float, float, float]] = []
        pending_line: list[TextSpan] = []
        for line_index, line in enumerate(group):
            line_spans: list[TextSpan] = []
            for raw_span in _deduplicate_raw_spans(line.get("spans", [])):
                value = str(raw_span.get("text", ""))
                if not value:
                    continue
                flags = int(raw_span.get("flags", 0) or 0)
                font_name = str(raw_span.get("font", ""))
                font_lower = font_name.lower()
                bold = bool(flags & 16) or "bold" in font_lower or "black" in font_lower
                italic = bool(flags & 2) or "italic" in font_lower or "oblique" in font_lower
                line_spans.append(
                    TextSpan(
                        text=value,
                        bold=bold,
                        italic=italic,
                        font_size=float(raw_span.get("size", 0.0) or 0.0),
                        font_name=font_name,
                    )
                )
            if not line_spans:
                continue

            if pending_line:
                previous_text = "".join(span.text for span in pending_line)
                next_text = "".join(span.text for span in line_spans)
                if previous_text.endswith("-") and next_text[:1].isalnum():
                    last = pending_line[-1]
                    pending_line[-1] = TextSpan(
                        text=last.text[:-1],
                        bold=last.bold,
                        italic=last.italic,
                        font_size=last.font_size,
                        font_name=last.font_name,
                    )
                else:
                    pending_line.append(TextSpan(text=" "))
            pending_line.extend(line_spans)
            group_bbox.append(_safe_bbox(line.get("bbox"), 0.0, 0.0))

        group_spans = _compact_spans(pending_line)
        text = "".join(span.text for span in group_spans).strip()
        if not text:
            continue
        # Trim the paragraph edges while keeping emphasis and font metadata.
        group_spans = _trim_spans(group_spans)
        sizes = [span.font_size for span in group_spans if span.font_size > 0]
        max_size = max(sizes, default=typical_font_size)
        bold_chars = sum(len(span.text) for span in group_spans if span.bold)
        total_chars = max(1, sum(len(span.text) for span in group_spans))
        is_mostly_bold = bold_chars / total_chars >= 0.75
        line_count = len(group)

        heading_level: int | None = None
        if len(text) <= 160 and line_count <= 3:
            if max_size >= typical_font_size * 1.55:
                heading_level = 1
            elif max_size >= typical_font_size * 1.28:
                heading_level = 2
            elif is_mostly_bold and max_size >= typical_font_size * 1.08 and len(text) <= 110:
                heading_level = 3

        bbox = _union_bbox(group_bbox) if group_bbox else _safe_bbox(block.get("bbox"), 0.0, 0.0)
        results.append(
            DocumentElement(
                kind="text",
                bbox=bbox,
                page_number=page_number,
                spans=group_spans,
                heading_level=heading_level,
            )
        )

    return results


def _normalized_dedupe_text(value: str) -> str:
    """Normalize text conservatively for duplicate-layer detection."""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.replace("\u00ad", "")
    return re.sub(r"\s+", " ", normalized).strip().casefold()


def _bbox_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return intersection divided by the smaller rectangle's area."""

    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    smaller_area = min(first_area, second_area)
    return intersection / smaller_area if smaller_area > 0 else 0.0


def _deduplicate_raw_spans(spans: list[dict]) -> list[dict]:
    """Remove identical overprinted spans at the same physical position."""

    kept: list[dict] = []
    by_text: dict[str, list[dict]] = {}
    for span in spans:
        text = str(span.get("text", ""))
        key = _normalized_dedupe_text(text)
        if key:
            bbox = _safe_bbox(span.get("bbox"), 0.0, 0.0)
            if any(
                _bbox_overlap_ratio(bbox, _safe_bbox(old.get("bbox"), 0.0, 0.0)) >= 0.85
                for old in by_text.get(key, [])
            ):
                continue
            by_text.setdefault(key, []).append(span)
        kept.append(span)
    return kept


def _deduplicate_raw_lines(lines: list[dict]) -> list[dict]:
    """Remove duplicated PDF text lines when hidden text layers overlap."""

    kept: list[dict] = []
    by_text: dict[str, list[dict]] = {}
    for line in lines:
        text = "".join(str(span.get("text", "")) for span in _deduplicate_raw_spans(line.get("spans", [])))
        key = _normalized_dedupe_text(text)
        if key:
            bbox = _safe_bbox(line.get("bbox"), 0.0, 0.0)
            if any(
                _bbox_overlap_ratio(bbox, _safe_bbox(old.get("bbox"), 0.0, 0.0)) >= 0.85
                for old in by_text.get(key, [])
            ):
                continue
            by_text.setdefault(key, []).append(line)
        kept.append(line)
    return kept


def _deduplicate_overlapping_text_elements(
    elements: list[DocumentElement],
) -> list[DocumentElement]:
    """Drop exact duplicate text blocks only when their boxes overlap heavily.

    Identical phrases elsewhere on the same page are retained; this targets
    duplicate/invisible PDF text layers rather than ordinary repeated wording.
    """

    kept: list[DocumentElement] = []
    by_text: dict[str, list[DocumentElement]] = {}
    for element in elements:
        if element.kind != "text" or not element.text:
            kept.append(element)
            continue
        key = _normalized_dedupe_text(element.text)
        if key and any(
            _bbox_overlap_ratio(element.bbox, previous.bbox) >= 0.85
            for previous in by_text.get(key, [])
        ):
            continue
        if key:
            by_text.setdefault(key, []).append(element)
        kept.append(element)
    return kept


def _order_in_reading_sequence(
    elements: list[DocumentElement],
    *,
    page_width: float,
) -> list[DocumentElement]:
    """Sort page blocks top-to-bottom, or left-column then right-column.

    Column detection is heuristic: it searches for a wide horizontal gutter
    separating at least two blocks on either side. Full-width blocks become
    anchors so titles or section dividers remain in their vertical position.
    """

    if len(elements) < 3 or page_width <= 0:
        return sorted(elements, key=lambda item: (item.bbox[1], item.bbox[0]))

    useful = [item for item in elements if (item.bbox[2] - item.bbox[0]) < page_width * 0.78]
    edges = sorted(
        {
            round(value, 1)
            for item in useful
            for value in (item.bbox[0], item.bbox[2])
            if 0 < value < page_width
        }
    )
    candidates: list[tuple[float, float]] = []
    for left_edge, right_edge in zip(edges, edges[1:]):
        gap = right_edge - left_edge
        if gap < max(18.0, page_width * 0.065):
            continue
        left_count = sum(item.bbox[2] <= left_edge + 1.0 for item in useful)
        right_count = sum(item.bbox[0] >= right_edge - 1.0 for item in useful)
        if left_count >= 2 and right_count >= 2:
            candidates.append((gap, (left_edge + right_edge) / 2.0))

    if not candidates:
        return sorted(elements, key=lambda item: (item.bbox[1], item.bbox[0]))

    _, gutter_x = max(candidates, key=lambda pair: pair[0])
    anchors = [
        item
        for item in elements
        if item.bbox[0] < gutter_x < item.bbox[2]
    ]
    column_items = [item for item in elements if item not in anchors]
    anchors.sort(key=lambda item: (item.bbox[1], item.bbox[0]))

    def column_index(item: DocumentElement) -> int:
        return 0 if item.bbox[2] <= gutter_x else 1

    ordered: list[DocumentElement] = []
    zone_top = float("-inf")
    for anchor in anchors:
        anchor_top = anchor.bbox[1]
        zone = [item for item in column_items if zone_top <= item.bbox[1] < anchor_top]
        zone.sort(key=lambda item: (column_index(item), item.bbox[1], item.bbox[0]))
        ordered.extend(zone)
        column_items = [item for item in column_items if item not in zone]
        ordered.append(anchor)
        zone_top = max(zone_top, anchor.bbox[3])

    column_items.sort(key=lambda item: (column_index(item), item.bbox[1], item.bbox[0]))
    ordered.extend(column_items)
    return ordered



def _merge_adjacent_line_elements(
    elements: list[DocumentElement],
    *,
    page_width: float,
) -> list[DocumentElement]:
    """Join adjacent line-sized text blocks into paragraph elements.

    This catches PDFs that store each visual line as its own block. A merge is
    only made when horizontal alignment, font size, style, and vertical spacing
    strongly suggest a wrapped paragraph; headings, images, and list starts are
    kept separate.
    """

    merged: list[DocumentElement] = []
    for current in elements:
        if not merged or not _can_merge_lines(merged[-1], current, page_width):
            merged.append(current)
            continue

        previous = merged[-1]
        previous_text = previous.text
        current_text = current.text
        previous_spans = list(previous.spans)
        if previous_text.endswith("-") and current_text[:1].isalnum():
            if previous_spans:
                last = previous_spans[-1]
                previous_spans[-1] = TextSpan(
                    text=last.text[:-1],
                    bold=last.bold,
                    italic=last.italic,
                    font_size=last.font_size,
                    font_name=last.font_name,
                )
        else:
            previous_spans.append(TextSpan(text=" "))
        previous_spans.extend(current.spans)
        previous.spans = _trim_spans(_compact_spans(previous_spans))
        previous.bbox = _union_bbox([previous.bbox, current.bbox])

    return merged


def _can_merge_lines(
    previous: DocumentElement,
    current: DocumentElement,
    page_width: float,
) -> bool:
    if previous.kind != "text" or current.kind != "text":
        return False
    if previous.page_number != current.page_number:
        return False
    if previous.heading_level is not None or current.heading_level is not None:
        return False
    if not previous.text or not current.text:
        return False
    if re.match(r"^\s*(?:[•▪◦*-]|(?:\}\s*){2,}|\d+[.)]|[A-Za-z][.)])\s+", current.text):
        return False

    alignment_tolerance = max(4.0, page_width * 0.01)
    if abs(previous.bbox[0] - current.bbox[0]) > alignment_tolerance:
        return False

    vertical_gap = current.bbox[1] - previous.bbox[3]
    font_sizes = [span.font_size for span in (*previous.spans, *current.spans) if span.font_size > 0]
    typical_size = statistics.median(font_sizes) if font_sizes else 10.0
    if vertical_gap > max(4.0, typical_size * 0.35) or vertical_gap < -typical_size * 0.5:
        return False

    previous_sizes = [span.font_size for span in previous.spans if span.font_size > 0]
    current_sizes = [span.font_size for span in current.spans if span.font_size > 0]
    if previous_sizes and current_sizes:
        if abs(statistics.median(previous_sizes) - statistics.median(current_sizes)) > max(1.5, typical_size * 0.12):
            return False

    previous_styles = {(span.bold, span.italic) for span in previous.spans if span.text.strip()}
    current_styles = {(span.bold, span.italic) for span in current.spans if span.text.strip()}
    if previous_styles != current_styles:
        return False

    # A generous paragraph gap should be preserved even when lines align.
    if vertical_gap > typical_size * 0.25 and re.search(r"[.!?:;]$", previous.text):
        return False
    return True

def _safe_bbox(value: object, width: float, height: float) -> tuple[float, float, float, float]:
    try:
        coords = tuple(float(part) for part in value)  # type: ignore[arg-type]
        if len(coords) == 4:
            return coords  # type: ignore[return-value]
    except (TypeError, ValueError):
        pass
    return (0.0, 0.0, width, height)


def _union_bbox(boxes: Iterable[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    values = list(boxes)
    if not values:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        min(box[0] for box in values),
        min(box[1] for box in values),
        max(box[2] for box in values),
        max(box[3] for box in values),
    )


def _compact_spans(spans: list[TextSpan]) -> list[TextSpan]:
    compact: list[TextSpan] = []
    for span in spans:
        if compact and (
            compact[-1].bold,
            compact[-1].italic,
            compact[-1].font_name,
        ) == (span.bold, span.italic, span.font_name):
            last = compact[-1]
            compact[-1] = TextSpan(
                text=last.text + span.text,
                bold=last.bold,
                italic=last.italic,
                font_size=max(last.font_size, span.font_size),
                font_name=last.font_name,
            )
        else:
            compact.append(span)
    return compact


def _trim_spans(spans: list[TextSpan]) -> list[TextSpan]:
    trimmed = list(spans)
    while trimmed and not trimmed[0].text.strip():
        trimmed.pop(0)
    while trimmed and not trimmed[-1].text.strip():
        trimmed.pop()
    if trimmed:
        first = trimmed[0]
        trimmed[0] = TextSpan(
            text=first.text.lstrip(), bold=first.bold, italic=first.italic,
            font_size=first.font_size, font_name=first.font_name,
        )
        last = trimmed[-1]
        trimmed[-1] = TextSpan(
            text=last.text.rstrip(), bold=last.bold, italic=last.italic,
            font_size=last.font_size, font_name=last.font_name,
        )
    return [span for span in trimmed if span.text]
