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
MIN_IMAGE_DISPLAY_EDGE_PT = 8.0
MIN_VECTOR_REGION_AREA_RATIO = 0.018
MAX_VECTOR_REGION_AREA_RATIO = 0.82


@dataclass(frozen=True)
class TextSpan:
    """A text run with its original basic emphasis information."""

    text: str
    bold: bool = False
    italic: bool = False
    font_size: float = 0.0
    font_name: str = ""
    # Original PDF coordinates let the extractor reconstruct whitespace when
    # a PDF stores adjacent words as separate positioned text runs.
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class DocumentElement:
    """A text paragraph/heading or an image in approximate reading order."""

    kind: ElementKind
    bbox: tuple[float, float, float, float]
    page_number: int
    spans: list[TextSpan] = field(default_factory=list)
    heading_level: int | None = None
    image_name: str | None = None
    # Keep visual line boundaries for robust contents/list reconstruction.
    line_spans: list[list[TextSpan]] = field(default_factory=list)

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
    # Regions rendered as one composite figure. Text/image fragments inside
    # these rectangles are intentionally suppressed later because the crop
    # already contains their visible appearance.
    composite_regions_by_page: dict[int, list[tuple[float, float, float, float]]] = field(
        default_factory=dict
    )
    # Pages with a full-page source image (photo divider, collage, etc.) are
    # represented by one page render instead of dozens of disconnected pieces.
    full_page_pages: set[int] = field(default_factory=set)
    # True only when the first PDF page is a designed cover dominated by
    # large image placements; ordinary text-only first pages remain extractable.
    cover_page_suppressed: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractedDocument:
    pages: list[ExtractedPage]
    images: dict[str, ImageAsset]
    # A rasterized first-page preview is embedded as the EPUB front cover.
    # The text content remains reflowable; this is only the normal cover asset.
    cover_image_data: bytes | None = None
    warnings: list[str] = field(default_factory=list)
    # PDF bookmarks are much more reliable than guessing chapters from font size.
    outline: list[tuple[int, str, int]] = field(default_factory=list)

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
    """Extract images while preserving compound and full-page artwork.

    A PDF page may contain one meaningful picture represented by many image
    masks, vector fragments, or separately positioned labels. Exporting those
    pieces independently makes diagrams unreadable in a reflowable EPUB. This
    pass therefore prefers a rendered page/crop for designed pages and keeps
    individual raster assets only for ordinary standalone illustrations.
    """

    result = ImageExtraction()
    total_bytes = 0

    def store_asset(
        page_number: int,
        bbox: tuple[float, float, float, float],
        normalized: tuple[bytes, str, str],
    ) -> None:
        nonlocal total_bytes
        raw, extension, media_type = normalized
        if len(raw) > MAX_SINGLE_IMAGE_BYTES:
            result.warnings.append(
                f"Page {page_number}: an image larger than 16 MB was skipped."
            )
            return
        digest = hashlib.sha256(raw).hexdigest()[:16]
        name = f"image_{digest}.{extension}"
        if name not in result.assets:
            if total_bytes + len(raw) > MAX_TOTAL_IMAGE_BYTES:
                result.warnings.append(
                    "Further images were skipped because the 64 MB image budget was reached."
                )
                return
            result.assets[name] = ImageAsset(
                name=name,
                media_type=media_type,
                data=raw,
                page_number=page_number,
            )
            total_bytes += len(raw)

        page_elements = result.elements_by_page.setdefault(page_number, [])
        if not any(
            item.kind == "image"
            and item.image_name == name
            and _bbox_overlap_ratio(item.bbox, bbox) >= 0.90
            for item in page_elements
        ):
            page_elements.append(
                DocumentElement(
                    kind="image",
                    bbox=bbox,
                    page_number=page_number,
                    image_name=name,
                )
            )

    for page_index in range(document.page_count):
        page = document.load_page(page_index)
        page_number = page_index + 1
        page_width = float(page.rect.width)
        page_height = float(page.rect.height)

        # A designed cover is already rendered as a complete EPUB cover by
        # extract_pdf_content(). Do not also emit its component masks/text as
        # body content. A normal text-only first page is not suppressed.
        if page_number == 1 and _is_designed_cover_page(page):
            result.cover_page_suppressed = True
            continue

        try:
            page_data = page.get_text("dict", sort=False)
        except Exception:
            result.warnings.append(
                f"Page {page_number}: image inspection failed; available text will still be converted."
            )
            page_data = {"blocks": []}

        # Photo chapter dividers and image collages often have a full-page
        # image XObject that is not returned as a normal text-dict image block.
        # Detect it through image placements and render the visible page as one
        # faithful figure. This also captures vector overlays and overprinted
        # heading text exactly as they appear in the PDF.
        if _has_full_page_image_placement(page):
            full_page_bbox = (0.0, 0.0, page_width, page_height)
            rendered_page = _render_image_rectangle(
                page,
                full_page_bbox,
                scale=min(2.0, max(1.5, 1800.0 / max(page_width, page_height))),
                margin=0.0,
            )
            if rendered_page is not None:
                store_asset(page_number, full_page_bbox, rendered_page)
                result.full_page_pages.add(page_number)
                result.composite_regions_by_page[page_number] = [full_page_bbox]
                continue

        # Curved/rotated labels in diagrams can be extracted as dozens of
        # one-character text objects. Render their visual cluster now so the
        # labels remain legible and can be removed from the linear text stream.
        curved_glyph_region = _curved_glyph_figure_region(
            page_data,
            page_width=page_width,
            page_height=page_height,
        )
        if curved_glyph_region is not None:
            rendered_figure = _render_image_rectangle(
                page, curved_glyph_region, scale=2.2, margin=0.0
            )
            if rendered_figure is not None:
                store_asset(page_number, curved_glyph_region, rendered_figure)
                result.composite_regions_by_page.setdefault(page_number, []).append(
                    curved_glyph_region
                )

        # Some vector diagrams are exported as a stack of separate horizontal
        # image strips (for example, the six-level training pyramid). Detect
        # those strips by alignment/size progression and render the title,
        # labels, numbers, and shapes together as a single crop.
        stacked_figure_region = _stacked_band_figure_region(
            page_data,
            page_width=page_width,
            page_height=page_height,
        )
        if stacked_figure_region is not None:
            rendered_figure = _render_image_rectangle(
                page, stacked_figure_region, scale=2.0, margin=0.0
            )
            if rendered_figure is not None:
                store_asset(page_number, stacked_figure_region, rendered_figure)
                result.composite_regions_by_page.setdefault(page_number, []).append(
                    stacked_figure_region
                )

        for block in page_data.get("blocks", []):
            if block.get("type") != 1:
                continue

            bbox = _safe_bbox(block.get("bbox"), page_width, page_height)
            if _is_tiny_or_decorative_bbox(bbox):
                continue
            if any(
                _bbox_overlap_ratio(bbox, region) >= 0.30
                for region in result.composite_regions_by_page.get(page_number, [])
            ):
                continue

            normalized_image = _normalize_block_image(document, page, block, bbox)
            if normalized_image is None:
                continue
            store_asset(page_number, bbox, normalized_image)

        # Vector charts/diagrams are not returned by get_text('dict') as image
        # blocks. Capture coherent drawing clusters while ignoring page rules,
        # tiny glyph fragments and full-page background shapes.
        # Do not emit a second, partial vector crop when the page already has
        # a composite figure. The crop above contains the complete diagram.
        if result.composite_regions_by_page.get(page_number):
            continue

        for bbox in _vector_illustration_regions(page, result.elements_by_page.get(page_number, [])):
            rendered = _render_image_rectangle(page, bbox, scale=2.0, margin=5.0)
            if rendered is None or _is_low_information_image(rendered[0]):
                continue
            store_asset(page_number, bbox, rendered)

    return result



def _is_designed_cover_page(page: fitz.Page) -> bool:
    """Detect a designed first page whose large image layers form its cover.

    A full-page scanned document page must not be mistaken for a cover. Require
    sparse selectable title-page text as well as a dominant image placement.
    """
    try:
        visible_text = page.get_text("text", sort=False).strip()
    except Exception:
        visible_text = ""
    if not visible_text or len(re.sub(r"\s+", "", visible_text)) > 500:
        return False

    page_area = max(1.0, float(page.rect.width * page.rect.height))
    try:
        for image_info in page.get_images(full=True):
            xref = int(image_info[0])
            if xref <= 0:
                continue
            for placement in page.get_image_rects(xref):
                visible = fitz.Rect(placement) & page.rect
                if visible.width * visible.height / page_area >= 0.60:
                    return True
    except Exception:
        return False
    return False


def _is_running_footer_text(value: str) -> bool:
    """Recognize short section labels fused to a printed page number."""
    normalized = _normalize_pdf_text(value).strip()
    return bool(
        re.fullmatch(r"[A-Z][A-Z0-9 &’'\-]{2,70}\s+\d{1,4}", normalized)
        or re.fullmatch(r"\d{1,4}\s+[A-Z][A-Z0-9 &’'\-]{2,70}", normalized)
    )


def _has_full_page_image_placement(page: fitz.Page, *, coverage_threshold: float = 0.88) -> bool:
    """Return True when a source image XObject occupies almost all of a page."""
    page_rect = page.rect
    page_area = max(1.0, float(page_rect.width * page_rect.height))
    try:
        for image_info in page.get_images(full=True):
            xref = int(image_info[0])
            if xref <= 0:
                continue
            for placement in page.get_image_rects(xref):
                visible = fitz.Rect(placement) & page_rect
                if max(0.0, visible.width * visible.height) / page_area >= coverage_threshold:
                    return True
    except Exception:
        return False
    return False


def _curved_glyph_figure_region(
    page_data: dict,
    *,
    page_width: float,
    page_height: float,
) -> tuple[float, float, float, float] | None:
    """Find circular/curved diagram labels stored as individual capital glyphs."""
    candidates: dict[tuple[str, int], list[tuple[float, float, float, float]]] = {}
    for block in page_data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                value = str(span.get("text", "")).strip()
                if len(value) != 1 or not value.isalpha() or not value.isupper():
                    continue
                bbox = _safe_bbox(span.get("bbox"), page_width, page_height)
                if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 3:
                    continue
                key = (str(span.get("font", "")), round(float(span.get("size", 0.0) or 0.0) * 2))
                candidates.setdefault(key, []).append(bbox)

    possible: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for boxes in candidates.values():
        if len(boxes) < 8:
            continue
        union = _union_bbox(boxes)
        width, height = union[2] - union[0], union[3] - union[1]
        if width < page_width * 0.20 or height < page_height * 0.16:
            continue
        aspect = width / max(height, 1.0)
        # Circular labels occupy a broad two-dimensional footprint; a vertical
        # list of isolated letters has a narrow footprint and fails this gate.
        if not 0.62 <= aspect <= 2.15:
            continue
        if height < page_height * 0.19 or width < page_width * 0.25:
            continue
        possible.append((len(boxes), width * height, union))

    if not possible:
        return None
    _, _, glyph_bbox = max(possible, key=lambda item: (item[0], item[1]))
    pad_x = max(26.0, page_width * 0.055)
    pad_y = max(22.0, page_height * 0.035)
    return (
        max(0.0, glyph_bbox[0] - pad_x),
        max(0.0, glyph_bbox[1] - pad_y),
        min(page_width, glyph_bbox[2] + pad_x),
        min(page_height, glyph_bbox[3] + pad_y),
    )


def _stacked_band_figure_region(
    page_data: dict,
    *,
    page_width: float,
    page_height: float,
) -> tuple[float, float, float, float] | None:
    """Find aligned, progressively wider image strips forming one pyramid/chart."""
    boxes: list[tuple[float, float, float, float]] = []
    seen: list[tuple[float, float, float, float]] = []
    for block in page_data.get("blocks", []):
        if block.get("type") != 1:
            continue
        bbox = _safe_bbox(block.get("bbox"), page_width, page_height)
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if width < 24 or height < 18 or width / max(height, 1.0) < 1.2:
            continue
        if any(_bbox_overlap_ratio(bbox, old) >= 0.94 for old in seen):
            continue
        seen.append(bbox)
        boxes.append(bbox)
    if len(boxes) < 5:
        return None

    best: list[tuple[float, float, float, float]] = []
    best_score = 0.0
    tolerance = max(16.0, page_width * 0.045)
    for center in [(b[0] + b[2]) / 2.0 for b in boxes]:
        group = [b for b in boxes if abs((b[0] + b[2]) / 2.0 - center) <= tolerance]
        if len(group) < 5:
            continue
        group.sort(key=lambda b: b[1])
        widths = [b[2] - b[0] for b in group]
        vertical_span = group[-1][3] - group[0][1]
        if vertical_span < page_height * 0.24 or max(widths) / max(min(widths), 1.0) < 2.2:
            continue
        monotonic = sum(1 for a, b in zip(widths, widths[1:]) if b >= a * 0.92)
        if monotonic < max(3, len(widths) - 2):
            continue
        score = len(group) * (max(widths) / max(min(widths), 1.0)) * vertical_span
        if score > best_score:
            best_score, best = score, group

    if not best:
        return None
    union = _union_bbox(best)
    return (
        max(0.0, union[0] - max(24.0, page_width * 0.04)),
        # The source pyramid has a two-line title above the first image strip;
        # include both lines instead of cropping the title's upper half.
        max(0.0, union[1] - 122.0),
        min(page_width, union[2] + max(70.0, page_width * 0.11)),
        min(page_height, union[3] + 26.0),
    )


def _element_is_inside_composite(
    element: DocumentElement,
    region: tuple[float, float, float, float],
) -> bool:
    """Whether an item is already represented by the rendered composite crop."""
    if element.kind == "image" and all(abs(a - b) <= 1.0 for a, b in zip(element.bbox, region)):
        return False
    if _bbox_overlap_ratio(element.bbox, region) >= 0.28:
        return True
    center_x = (element.bbox[0] + element.bbox[2]) / 2.0
    center_y = (element.bbox[1] + element.bbox[3]) / 2.0
    return element.kind == "text" and region[0] <= center_x <= region[2] and region[1] <= center_y <= region[3]

def _is_tiny_or_decorative_bbox(
    bbox: tuple[float, float, float, float],
) -> bool:
    width = max(0.0, bbox[2] - bbox[0])
    height = max(0.0, bbox[3] - bbox[1])
    if width < MIN_IMAGE_DISPLAY_EDGE_PT or height < MIN_IMAGE_DISPLAY_EDGE_PT:
        return True
    # PDF templates often expose thin colored rules and divider bars as image
    # XObjects. They are page decoration, not standalone illustrations.
    area = width * height
    aspect = max(width / max(height, 0.1), height / max(width, 0.1))
    return aspect > 16.0 and area < 3_500.0


def _normalize_block_image(
    document: fitz.Document,
    page: fitz.Page,
    block: dict,
    bbox: tuple[float, float, float, float],
) -> tuple[bytes, str, str] | None:
    """Decode an image block, recovering page-composited masks and overlays."""

    if _is_tiny_or_decorative_bbox(bbox):
        return None

    direct_data = block.get("image")
    direct = _try_normalize_image(direct_data) if direct_data else None
    if direct is not None:
        # PDF exporters often represent glyph masks and tiny texture tiles as
        # image XObjects, then scale them over a large page rectangle. Re-rendering
        # those crops only magnifies the artifact, so reject the source payload.
        if _is_tiny_image_payload(direct[0]) or _is_uniform_image_payload(direct[0]):
            return None
        if not _is_low_information_image(direct[0]):
            return direct
        # Re-render the visible page crop so vector art, alpha masks and other
        # composited layers are included rather than exporting a blank XObject.
        rendered = _render_image_rectangle(page, bbox, scale=2.0, margin=3.0)
        if rendered is not None and not _is_low_information_image(rendered[0]):
            return rendered
        return None

    candidate_xrefs: list[int] = []
    try:
        block_xref = int(block.get("xref") or 0)
        if block_xref > 0:
            candidate_xrefs.append(block_xref)
    except (TypeError, ValueError):
        pass

    # A block may omit its xref. Match the actual placement rectangle instead
    # of guessing by the order of page.get_images().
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
            if decoded is not None and (
                _is_tiny_image_payload(decoded[0]) or _is_uniform_image_payload(decoded[0])
            ):
                return None
            if decoded is not None and not _is_low_information_image(decoded[0]):
                return decoded
            # A low-information or mask-like XObject is only useful when the
            # complete displayed crop contains the missing visual content.
            rendered = _render_image_rectangle(page, bbox, scale=2.0, margin=3.0)
            if rendered is not None and not _is_low_information_image(rendered[0]):
                return rendered
            return None
        except Exception:
            continue

    rendered = _render_image_rectangle(page, bbox, scale=2.0, margin=3.0)
    if rendered is None or _is_low_information_image(rendered[0]):
        return None
    return rendered


def _vector_illustration_regions(
    page: fitz.Page,
    existing_images: list[DocumentElement],
) -> list[tuple[float, float, float, float]]:
    """Find coherent groups of vector paths that look like figures or charts."""

    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)
    page_area = max(1.0, page_width * page_height)

    candidates: list[tuple[tuple[float, float, float, float], int]] = []
    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None:
            continue
        bbox = _safe_bbox(tuple(rect), page_width, page_height)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        if width < 2.0 or height < 2.0:
            continue
        area_ratio = width * height / page_area
        if area_ratio > 0.72:
            continue
        items = drawing.get("items") or []
        if not items:
            continue
        candidates.append((bbox, len(items)))

    if not candidates:
        return []

    # Union nearby path boxes. A chart can consist of dozens of separate lines,
    # but should be one raster figure in the reflowable EPUB.
    parents = list(range(len(candidates)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parents[root_b] = root_a

    def near(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> bool:
        pad = 22.0
        return not (
            first[2] + pad < second[0]
            or second[2] + pad < first[0]
            or first[3] + pad < second[1]
            or second[3] + pad < first[1]
        )

    # Sweep by horizontal position instead of comparing every pair. Real PDFs
    # with outlined typography can contain thousands of drawing paths per page;
    # an unrestricted O(n²) pass made image extraction unreasonably slow.
    candidates.sort(key=lambda item: (item[0][0], item[0][1]))
    pad = 22.0
    for i, (bbox, _) in enumerate(candidates):
        right_limit = bbox[2] + pad
        for j in range(i + 1, len(candidates)):
            other_bbox = candidates[j][0]
            if other_bbox[0] > right_limit:
                break
            if near(bbox, other_bbox):
                union(i, j)

    groups: dict[int, list[tuple[tuple[float, float, float, float], int]]] = {}
    for index, candidate in enumerate(candidates):
        groups.setdefault(find(index), []).append(candidate)

    regions: list[tuple[float, float, float, float]] = []
    for group in groups.values():
        bbox = _union_bbox(item[0] for item in group)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area_ratio = width * height / page_area
        item_count = sum(item[1] for item in group)
        if not (MIN_VECTOR_REGION_AREA_RATIO <= area_ratio <= MAX_VECTOR_REGION_AREA_RATIO):
            continue
        if len(group) < 2 and item_count < 8:
            continue
        aspect = max(width / max(height, 1.0), height / max(width, 1.0))
        if aspect > 12 and area_ratio < 0.08:
            continue
        if any(_bbox_overlap_ratio(bbox, image.bbox) >= 0.72 for image in existing_images):
            continue
        regions.append(bbox)

    # Do not emit nested/near-identical crops for the same figure.
    unique: list[tuple[float, float, float, float]] = []
    for bbox in sorted(regions, key=lambda value: (value[1], value[0], -(value[2] - value[0]) * (value[3] - value[1]))):
        if any(_bbox_overlap_ratio(bbox, previous) >= 0.72 for previous in unique):
            continue
        unique.append(bbox)
    return unique

def _render_image_rectangle(
    page: fitz.Page,
    bbox: tuple[float, float, float, float],
    *,
    scale: float = 1.5,
    margin: float = 0.0,
) -> tuple[bytes, str, str] | None:
    """Render visible page contents in a crop, including nearby vector overlays."""

    try:
        rectangle = fitz.Rect(bbox)
        if margin > 0:
            rectangle = rectangle + (-margin, -margin, margin, margin)
        rectangle &= page.rect
        if rectangle.is_empty or rectangle.width <= 1 or rectangle.height <= 1:
            return None
        if rectangle.width * rectangle.height > 20_000_000:
            return None
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=rectangle,
            colorspace=fitz.csRGB,
            alpha=False,
        )
        return _try_normalize_image(pixmap.tobytes("png"))
    except Exception:
        return None


def _is_uniform_image_payload(raw: bytes) -> bool:
    """Identify *neutral* solid placeholders without discarding flat-color art.

    Solid-color figures (for example, a blue swatch or a simple colored icon)
    are still valid content. Only reject perfectly uniform near-gray/black/white
    source masks, which are common empty XObjects in PDF exports. The strict
    variance threshold deliberately leaves subtle paper textures for the
    composited-crop recovery path below.
    """

    try:
        with Image.open(io.BytesIO(raw)) as source:
            sample = source.convert("RGB")
            sample.thumbnail((96, 96))
            stats = ImageStat.Stat(sample)
            mean = stats.mean
            # A colored flat fill is meaningful; neutral solid fills are almost
            # always blank masks/background patches rather than illustrations.
            is_neutral = max(mean) - min(mean) <= 3.0
            is_pixel_uniform = max(stats.stddev) <= 0.5
            return is_neutral and is_pixel_uniform
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def _is_tiny_image_payload(raw: bytes) -> bool:
    """Return True for pixel masks too small to be useful as standalone figures."""

    try:
        with Image.open(io.BytesIO(raw)) as source:
            return source.width < 8 or source.height < 8 or source.width * source.height < 96
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def _is_low_information_image(raw: bytes) -> bool:
    """Detect blank textures, empty image masks, and hollow frame artifacts."""

    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width < 8 or source.height < 8:
                return True
            source.load()
            # Fully transparent XObjects and near-empty alpha masks can look
            # black when decoded directly even though nothing is visible.
            alpha = source.convert("RGBA").getchannel("A")
            alpha_extrema = alpha.getextrema()
            if alpha_extrema[1] <= 5:
                return True
            if alpha_extrema[0] < 255 and alpha.getbbox() is None:
                return True
            sample = source.convert("RGB")
            sample.thumbnail((160, 160))
            stats = ImageStat.Stat(sample)
            mean = stats.mean
            deviation = stats.stddev
            width, height = sample.size
            luminance = 0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2]
            # Near-white paper texture is often a source placeholder rather
            # than artwork. Do not reject saturated flat-color art here.
            if (
                luminance >= 238
                and max(deviation) <= 8.0
                and max(mean) - min(mean) <= 5.0
            ):
                return True

            # Some transparent masks are exported as a black frame around an
            # almost-uniform white center. The outer border makes whole-image
            # variance look high even though the crop contains no illustration.
            inset_x = max(1, int(width * 0.18))
            inset_y = max(1, int(height * 0.18))
            center = sample.crop((inset_x, inset_y, width - inset_x, height - inset_y))
            center_stats = ImageStat.Stat(center)
            center_luminance = (
                0.2126 * center_stats.mean[0]
                + 0.7152 * center_stats.mean[1]
                + 0.0722 * center_stats.mean[2]
            )
            pixels = sample.load()
            ring = [
                pixels[x, y]
                for y in range(height)
                for x in range(width)
                if x < inset_x or x >= width - inset_x or y < inset_y or y >= height - inset_y
            ]
            if not ring:
                return False
            border_means = [sum(pixel[channel] for pixel in ring) / len(ring) for channel in range(3)]
            border_luminance = (
                0.2126 * border_means[0]
                + 0.7152 * border_means[1]
                + 0.0722 * border_means[2]
            )
            if (
                center_luminance >= 238
                and max(center_stats.stddev) <= 7.0
                and border_luminance <= 225
            ):
                return True
            return False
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
        if image_extraction.cover_page_suppressed and page_index == 0:
            blocks = []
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
        composite_regions = image_extraction.composite_regions_by_page.get(page_index + 1, [])
        if composite_regions:
            ordered = [
                element for element in ordered
                if not any(_element_is_inside_composite(element, region) for region in composite_regions)
            ]
        # Contents pages use deliberate row spacing and right-aligned page
        # numbers. Do not merge those independent rows into prose paragraphs.
        if not _is_toc_page_elements(ordered):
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

    _remove_repeated_page_matter(pages)
    _remove_isolated_glyph_runs(pages)
    return pages



_TOC_TRAILING_PAGE = re.compile(
    r"^(?P<label>[^\d].{1,150}?)\s*(?:[.·…‧∙⋅]{2,}\s*)?(?P<page>\d{1,4})$"
)
_PAGE_NUMBER_ONLY = re.compile(
    r"^(?:(?:page\s*)?\d{1,4}(?:\s+(?:of|/)\s*\d{1,4})?|[ivxlcdm]{1,8})$",
    re.IGNORECASE,
)


def _line_text(spans: list[TextSpan]) -> str:
    return "".join(span.text for span in spans).strip()


def _toc_rows_in_elements(elements: list[DocumentElement]) -> int:
    rows = 0
    for element in elements:
        if element.kind != "text":
            continue
        source_lines = element.line_spans or [element.spans]
        for line in source_lines:
            text = _line_text(line)
            if _TOC_TRAILING_PAGE.match(text):
                rows += 1
    return rows


def _is_toc_page_elements(elements: list[DocumentElement]) -> bool:
    text_elements = [element for element in elements if element.kind == "text"]
    text = " ".join(element.text for element in text_elements).casefold()
    rows = _toc_rows_in_elements(text_elements)
    has_contents_heading = bool(re.search(r"\b(?:table of )?contents\b", text))
    if rows >= (2 if has_contents_heading else 4):
        return True

    # Some PDF exporters store the label and right-aligned page number as
    # separate blocks, with no dot leaders in the extracted text.
    right_edge = max((element.bbox[2] for element in text_elements), default=0.0)
    number_items = [
        element for element in text_elements
        if re.fullmatch(r"\d{1,4}", element.text.strip())
        and element.bbox[0] >= right_edge * 0.55
    ]
    labels = [
        element for element in text_elements
        if len(element.text.strip()) >= 3
        and not re.fullmatch(r"\d{1,4}", element.text.strip())
        and not _is_contents_label(element.text)
    ]
    aligned_pairs = 0
    used_labels: set[int] = set()
    for number in number_items:
        number_mid = (number.bbox[1] + number.bbox[3]) / 2
        candidates = []
        for label in labels:
            if id(label) in used_labels or label.bbox[2] > number.bbox[0] + 3:
                continue
            label_mid = (label.bbox[1] + label.bbox[3]) / 2
            vertical_distance = abs(number_mid - label_mid)
            allowed = max(7.0, (number.bbox[3] - number.bbox[1]) * 0.9)
            if vertical_distance <= allowed:
                candidates.append((vertical_distance, label))
        if candidates:
            _, best = min(candidates, key=lambda item: item[0])
            used_labels.add(id(best))
            aligned_pairs += 1
    return has_contents_heading and aligned_pairs >= 2


def _is_contents_label(value: str) -> bool:
    return bool(re.fullmatch(r"\s*(?:table of )?contents\s*", value, re.IGNORECASE))


def _remove_repeated_page_matter(pages: list[ExtractedPage]) -> None:
    """Remove repeated running heads/footers and standalone printed page numbers.

    Some books append a different printed page number to the same running-head
    phrase on every page (for example, ``BOOK TITLE 18`` / ``BOOK TITLE 19``).
    Exact-string matching misses those, so this pass also detects repeated
    numberless bases in the page-edge bands.
    """

    occurrences: dict[str, set[int]] = {}
    numbered_bases: dict[str, set[int]] = {}
    trailing_number = re.compile(r"^(?P<base>.+?)[\s|·•—–-]+(?P<number>\d{1,4}|[ivxlcdm]{1,8})$", re.I)

    for page in pages:
        for element in page.elements:
            if element.kind != "text" or not element.text:
                continue
            y0, y1 = element.bbox[1], element.bbox[3]
            in_edge_band = y0 <= page.height * 0.10 or y1 >= page.height * 0.90
            if not in_edge_band:
                continue
            normalized = _normalized_dedupe_text(element.text)
            if 3 <= len(normalized) <= 110:
                occurrences.setdefault(normalized, set()).add(page.page_number)
            if len(normalized) <= 110:
                match = trailing_number.match(normalized)
                if match:
                    base = _normalized_dedupe_text(match.group("base"))
                    if len(base) >= 8:
                        numbered_bases.setdefault(base, set()).add(page.page_number)

    # Use a small fixed floor and cap the threshold for long books: a
    # chapter-specific running head may only repeat on a subset of pages.
    # Chapter-specific running headers may only recur within one chapter, so
    # long books need a lower threshold than a percentage of total page count.
    repeat_threshold = 3
    repeated = {
        value for value, page_numbers in occurrences.items()
        if len(page_numbers) >= repeat_threshold
    }
    repeated_numbered_bases = {
        value for value, page_numbers in numbered_bases.items()
        if len(page_numbers) >= repeat_threshold
    }

    for page in pages:
        kept: list[DocumentElement] = []
        for element in page.elements:
            if element.kind != "text" or element.heading_level is not None:
                # Do not delete a true heading merely because the same words
                # recur in a running head on later pages.
                kept.append(element)
                continue
            text = element.text.strip()
            # In this source, printed folios are fused with section labels
            # (e.g. "PREFACE 14" / "ADHERENCE 30") in the bottom margin.
            # These are navigation furniture, not reading text.
            if element.bbox[1] >= page.height * 0.94 and _is_running_footer_text(text):
                continue
            near_edge = (
                element.bbox[1] <= page.height * 0.12
                or element.bbox[3] >= page.height * 0.88
            )
            normalized = _normalized_dedupe_text(text)
            if near_edge and normalized in repeated:
                continue
            if near_edge and normalized:
                match = trailing_number.match(normalized)
                if match and _normalized_dedupe_text(match.group("base")) in repeated_numbered_bases:
                    continue
            if near_edge and _PAGE_NUMBER_ONLY.fullmatch(text):
                continue
            kept.append(element)
        page.elements = kept


def _remove_isolated_glyph_runs(pages: list[ExtractedPage]) -> None:
    """Drop stacked single-letter display artifacts, not ordinary body initials."""

    for page in pages:
        glyphs = [
            element for element in page.elements
            if element.kind == "text"
            and len(element.text.strip()) == 1
            and element.text.strip().isalpha()
            and element.text.strip().isupper()
            and element.heading_level is not None
        ]
        if len(glyphs) < 7:
            continue
        # Decorative wordmarks are commonly stored as one positioned glyph per
        # line. Require a compact horizontal cluster and substantial vertical run.
        x_values = [element.bbox[0] for element in glyphs]
        y_values = [element.bbox[1] for element in glyphs]
        compact_x = max(x_values) - min(x_values) <= max(24.0, page.width * 0.06)
        tall_run = max(element.bbox[3] for element in glyphs) - min(y_values) >= page.height * 0.12
        if not (compact_x and tall_run):
            continue

        glyph_ids = {id(element) for element in glyphs}
        has_line_content = False
        for glyph in glyphs:
            glyph_mid = (glyph.bbox[1] + glyph.bbox[3]) / 2
            glyph_height = max(1.0, glyph.bbox[3] - glyph.bbox[1])
            for neighbour in page.elements:
                if id(neighbour) in glyph_ids or neighbour.kind != "text":
                    continue
                neighbour_mid = (neighbour.bbox[1] + neighbour.bbox[3]) / 2
                same_visual_line = abs(neighbour_mid - glyph_mid) <= max(4.0, glyph_height * 0.65)
                to_the_right = neighbour.bbox[0] >= glyph.bbox[2] - 2.0
                if same_visual_line and to_the_right:
                    has_line_content = True
                    break
            if has_line_content:
                break
        # A vertical run of A/B/C labels next to answer text is a real list,
        # not decorative typography. Only drop isolated stacked glyphs.
        if not has_line_content:
            page.elements = [element for element in page.elements if id(element) not in glyph_ids]

def extract_pdf_content(
    pdf_bytes: bytes,
    *,
    progress_callback: ProgressCallback | None = None,
) -> ExtractedDocument:
    """Extract a PDF's text, outline, figures and front cover."""

    validate_pdf(pdf_bytes)
    cover_image_data: bytes | None = None
    outline: list[tuple[int, str, int]] = []
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            try:
                cover_image_data = _render_front_cover(document)
            except Exception:
                cover_image_data = None

            try:
                for item in document.get_toc(simple=True):
                    if len(item) >= 3:
                        level, title, page_number = item[:3]
                        title = _normalize_pdf_text(str(title)).strip()
                        if title and isinstance(page_number, int) and 1 <= page_number <= document.page_count:
                            outline.append((max(1, int(level)), title, page_number))
            except Exception:
                outline = []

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
    if not outline:
        warnings.append(
            "This PDF has no usable bookmarks; chapter navigation will be inferred from page headings."
        )
    return ExtractedDocument(
        pages=pages,
        images=images.assets,
        cover_image_data=cover_image_data,
        warnings=warnings,
        outline=outline,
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
    """Create semantic chapters without treating every display heading as one.

    PDF bookmarks are preferred. When bookmarks are absent, a chapter break is
    accepted only when a top-level heading begins a substantive text section on
    that page. Divider-only pages and contents pages are not chapter boundaries.
    If evidence is weak, the document remains one chapter instead of being
    fragmented into arbitrary page batches.
    """

    del max_pages_per_fallback_chapter  # Kept for backwards API compatibility.
    pages_by_number = {page.page_number: page for page in document.pages}
    flat_elements = [element for page in document.pages for element in page.elements]
    if not flat_elements:
        return []

    toc_pages = {
        page.page_number for page in document.pages
        if _is_toc_page_elements(page.elements)
    }
    divider_pages = _heading_only_pages(document.pages, toc_pages)

    # A real PDF outline/bookmark is the most reliable source of chapter starts.
    outline_entries = _usable_outline_entries(document.outline, len(document.pages))
    if len(outline_entries) >= 2:
        starts: list[tuple[int, str]] = []
        for title, page_number in outline_entries:
            # Start at the first extractable item on the bookmarked page,
            # including a full-page section-divider image. Requiring text here
            # silently discarded designed chapter openers.
            same_page = [
                index for index, element in enumerate(flat_elements)
                if element.page_number == page_number
            ]
            later_page = [
                index for index, element in enumerate(flat_elements)
                if element.page_number > page_number
            ]
            candidates = same_page or later_page
            if not candidates:
                continue
            position = candidates[0]
            if starts and position <= starts[-1][0]:
                continue
            starts.append((position, title))
        if len(starts) >= 2:
            return _plans_from_starts(flat_elements, starts, divider_pages)

    inferred_starts: list[tuple[int, str]] = []
    for index, element in enumerate(flat_elements):
        if element.kind != "text" or element.heading_level != 1 or not element.text:
            continue
        page = pages_by_number.get(element.page_number)
        if page is None or page.page_number in toc_pages:
            continue
        if element.page_number in divider_pages:
            continue
        if element.bbox[1] > page.height * 0.48:
            continue
        heading_text = _normalize_pdf_text(element.text).strip(" .:–—")
        if len(heading_text) < 4 or re.fullmatch(r"[\W_\d]+", heading_text):
            continue
        page_text = page.text.casefold()
        if any(term in page_text for term in (
            "all rights reserved", "copyright:", "not intended for the treatment",
            "for information contact:",
        )):
            continue

        # Must have actual paragraph content after the heading, not just a
        # title, page number, running head, or another fragment of a display title.
        body_after = [
            item for item in page.elements
            if item.kind == "text"
            and item is not element
            and item.bbox[1] >= element.bbox[1]
            and item.heading_level is None
            and len(item.text.strip()) >= 45
        ]
        if sum(len(item.text) for item in body_after) < 80:
            continue

        # A page can contain two large headings. Use the first qualifying
        # heading on that page as its semantic section start.
        if inferred_starts and flat_elements[inferred_starts[-1][0]].page_number == element.page_number:
            continue
        inferred_starts.append((index, heading_text))

    if len(inferred_starts) >= 2:
        enriched_starts: list[tuple[int, str]] = []
        for position, title in inferred_starts:
            page_number = flat_elements[position].page_number
            title = _join_divider_title(
                title,
                document.pages,
                divider_pages,
                start_page=max(1, page_number - 3),
                end_page=page_number - 1,
            )
            enriched_starts.append((position, title))
        return _plans_from_starts(flat_elements, enriched_starts, divider_pages)

    # Weak or absent chapter evidence: one continuous reading section is less
    # damaging than artificial 12-page chapters and fragmented navigation.
    cleaned = _remove_divider_headings(flat_elements, divider_pages)
    text_elements = [item for item in cleaned if item.kind == "text" and item.text.strip()]
    if not text_elements:
        return []
    first_heading = next(
        (item.text.strip() for item in text_elements if item.heading_level == 1),
        "Main text",
    )
    return [
        ChapterPlan(
            title=first_heading[:100] or "Main text",
            elements=cleaned,
            start_page=min(item.page_number for item in cleaned),
            end_page=max(item.page_number for item in cleaned),
        )
    ]


def _usable_outline_entries(
    outline: list[tuple[int, str, int]],
    page_count: int,
) -> list[tuple[str, int]]:
    if not outline:
        return []
    positive_levels = [item[0] for item in outline if item[0] > 0]
    if not positive_levels:
        return []
    minimum_level = min(positive_levels)
    output: list[tuple[str, int]] = []
    seen_pages: set[int] = set()
    for level, title, page_number in outline:
        if level != minimum_level or not (1 <= page_number <= page_count):
            continue
        cleaned_title = _normalize_pdf_text(title).strip()
        if not cleaned_title or page_number in seen_pages:
            continue
        if cleaned_title.casefold() in {"toc", "table of contents"}:
            cleaned_title = "Contents"
        output.append((cleaned_title[:120], page_number))
        seen_pages.add(page_number)
    return output


def _heading_only_pages(
    pages: list[ExtractedPage],
    toc_pages: set[int],
) -> set[int]:
    divider_pages: set[int] = set()
    for page in pages:
        if page.page_number in toc_pages:
            continue
        text_items = [item for item in page.elements if item.kind == "text" and item.text.strip()]
        if not text_items:
            continue
        long_body = [
            item for item in text_items
            if item.heading_level is None and len(item.text.strip()) >= 65
        ]
        if long_body:
            continue
        if all(item.heading_level is not None or len(item.text.strip()) < 45 for item in text_items):
            if sum(len(item.text.strip()) for item in text_items) <= 180:
                divider_pages.add(page.page_number)
    return divider_pages


def _remove_divider_headings(
    elements: list[DocumentElement],
    divider_pages: set[int],
) -> list[DocumentElement]:
    return [
        element for element in elements
        if not (
            element.kind == "text"
            and element.page_number in divider_pages
            and element.heading_level is not None
        )
    ]


def _join_divider_title(
    title: str,
    pages: list[ExtractedPage],
    divider_pages: set[int],
    *,
    start_page: int,
    end_page: int,
) -> str:
    # Only combine consecutive divider pages immediately before the heading.
    # An earlier cover/title page separated by a contents/body page is unrelated.
    selected: list[int] = []
    for page_number in range(end_page, start_page - 1, -1):
        if page_number not in divider_pages:
            break
        selected.append(page_number)
    selected_set = set(selected)

    fragments: list[str] = []
    for page in pages:
        if page.page_number not in selected_set:
            continue
        for element in page.elements:
            if element.kind != "text" or element.heading_level is None:
                continue
            fragment = _normalize_pdf_text(element.text).strip(" .:–—")
            if len(fragment) < 3 or re.fullmatch(r"[\W_\d]+", fragment):
                continue
            fragments.append(fragment)

    # Divider titles are often split across page/line blocks. Join the pieces
    # while removing overlapping words when the content page repeats the full
    # title (e.g. divider pieces ``LEVEL 1`` + ``ADHERENCE`` followed by the
    # body-page heading ``LEVEL 1: ADHERENCE``).
    parts = [*fragments, title]
    words: list[str] = []
    for part in parts:
        part_words = part.split()
        normalized_part = [re.sub(r"[^\w]", "", word).casefold() for word in part_words]
        normalized_words = [re.sub(r"[^\w]", "", word).casefold() for word in words]
        max_overlap = min(len(words), len(part_words), 12)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if normalized_words[-size:] == normalized_part[:size]:
                overlap = size
                break
        words.extend(part_words[overlap:])

    result = " ".join(words).strip()
    if result:
        normalize_words = lambda value: [
            re.sub(r"[^\w]", "", word).casefold() for word in value.split()
        ]
        # Preserve the best-authored punctuation/capitalization from the full
        # heading instead of returning a punctuation-stripped reconstruction.
        if normalize_words(result) == normalize_words(title):
            return title[:120]
        return result[:120]
    return title[:120]

def _plans_from_starts(
    flat_elements: list[DocumentElement],
    starts: list[tuple[int, str]],
    divider_pages: set[int],
) -> list[ChapterPlan]:
    """Slice the document at actual starts and keep preceding front matter separate."""

    if not starts:
        return []

    # Collapse duplicate/non-increasing positions while retaining the earliest
    # meaningful title. This can happen when malformed PDF bookmarks point to
    # the same first text block on a page.
    ordered_starts: list[tuple[int, str]] = []
    for position, title in sorted(starts, key=lambda item: item[0]):
        if position < 0 or position >= len(flat_elements):
            continue
        if ordered_starts and position == ordered_starts[-1][0]:
            continue
        if ordered_starts and position < ordered_starts[-1][0]:
            continue
        ordered_starts.append((position, title))
    if not ordered_starts:
        return []

    plans: list[ChapterPlan] = []
    first_position = ordered_starts[0][0]
    if first_position > 0:
        prelude = _remove_divider_headings(flat_elements[:first_position], divider_pages)
        prelude_text = [
            item for item in prelude
            if item.kind == "text" and item.text.strip()
        ]
        # Preserve forewords, copyright pages, prefaces and a real contents
        # page, but do not create an empty navigation chapter for decorative
        # title pages that the divider filter already removed.
        if sum(len(item.text.strip()) for item in prelude_text) >= 45:
            prelude_pages = [item.page_number for item in prelude]
            plans.append(
                ChapterPlan(
                    title="Front matter",
                    elements=prelude,
                    start_page=min(prelude_pages),
                    end_page=max(prelude_pages),
                )
            )

    for chapter_index, (position, title) in enumerate(ordered_starts):
        next_position = (
            ordered_starts[chapter_index + 1][0]
            if chapter_index + 1 < len(ordered_starts)
            else len(flat_elements)
        )
        segment = _remove_divider_headings(
            flat_elements[position:next_position],
            divider_pages,
        )
        if not any(item.kind == "text" and item.text.strip() for item in segment):
            continue
        pages = [item.page_number for item in segment]
        plans.append(
            ChapterPlan(
                title=title[:120],
                elements=segment,
                start_page=min(pages),
                end_page=max(pages),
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
    """Turn PDF text lines into paragraphs, preserving line and span geometry."""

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
        pending_line: list[TextSpan] = []
        source_lines: list[list[TextSpan]] = []
        group_bbox: list[tuple[float, float, float, float]] = []

        for line in group:
            raw_line_spans: list[TextSpan] = []
            for raw_span in _deduplicate_raw_spans(line.get("spans", [])):
                value = _normalize_pdf_text(str(raw_span.get("text", "")))
                if not value:
                    continue
                flags = int(raw_span.get("flags", 0) or 0)
                font_name = str(raw_span.get("font", ""))
                font_lower = font_name.lower()
                bold = bool(flags & 16) or "bold" in font_lower or "black" in font_lower
                italic = bool(flags & 2) or "italic" in font_lower or "oblique" in font_lower
                raw_line_spans.append(
                    TextSpan(
                        text=value,
                        bold=bold,
                        italic=italic,
                        font_size=float(raw_span.get("size", 0.0) or 0.0),
                        font_name=font_name,
                        bbox=_safe_bbox(raw_span.get("bbox"), 0.0, 0.0),
                    )
                )
            if not raw_line_spans:
                continue

            line_spans = _insert_layout_spaces(raw_line_spans)
            source_lines.append(line_spans)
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
                        bbox=last.bbox,
                    )
                else:
                    pending_line.append(TextSpan(text=" "))
            pending_line.extend(line_spans)
            group_bbox.append(_safe_bbox(line.get("bbox"), 0.0, 0.0))

        group_spans = _compact_spans(pending_line)
        text = "".join(span.text for span in group_spans).strip()
        if not text:
            continue
        group_spans = _trim_spans(group_spans)
        sizes = [span.font_size for span in group_spans if span.font_size > 0]
        # The median is less sensitive than max() to one oversized icon or
        # superscript and therefore creates fewer false heading classifications.
        representative_size = statistics.median(sizes) if sizes else typical_font_size
        bold_chars = sum(len(span.text) for span in group_spans if span.bold)
        total_chars = max(1, sum(len(span.text) for span in group_spans))
        is_mostly_bold = bold_chars / total_chars >= 0.75
        line_count = len(source_lines)

        heading_level: int | None = None
        if len(text) <= 180 and line_count <= 3:
            if representative_size >= typical_font_size * 1.55:
                heading_level = 1
            elif representative_size >= typical_font_size * 1.28:
                heading_level = 2
            elif is_mostly_bold and representative_size >= typical_font_size * 1.08 and len(text) <= 110:
                heading_level = 3

        bbox = _union_bbox(group_bbox) if group_bbox else _safe_bbox(block.get("bbox"), 0.0, 0.0)
        results.append(
            DocumentElement(
                kind="text",
                bbox=bbox,
                page_number=page_number,
                spans=group_spans,
                heading_level=heading_level,
                line_spans=source_lines,
            )
        )

    return results


def _normalize_pdf_text(value: str) -> str:
    """Normalize broken spaces, control characters and common PDF ligatures."""

    value = unicodedata.normalize("NFKC", value)
    value = value.replace("­", "")
    value = value.replace(" ", " ")
    value = re.sub(r"[​-‏‪-‮⁠﻿]", "", value)
    value = "".join(char for char in value if char == "\n" or char == "\t" or unicodedata.category(char) != "Cc")
    return value


def _insert_layout_spaces(spans: list[TextSpan]) -> list[TextSpan]:
    """Reinsert spaces lost when PDF words are stored as separate positioned runs."""

    output: list[TextSpan] = []
    for span in spans:
        if output:
            previous = output[-1]
            previous_text = previous.text
            if (
                previous.bbox is not None
                and span.bbox is not None
                and previous_text
                and span.text
                and not previous_text[-1].isspace()
                and not span.text[0].isspace()
            ):
                gap = span.bbox[0] - previous.bbox[2]
                reference_size = max(previous.font_size, span.font_size, 1.0)
                if gap > max(1.0, reference_size * 0.28):
                    output.append(TextSpan(text=" "))
        output.append(span)
    return output

def _normalized_dedupe_text(value: str) -> str:
    """Normalize text conservatively for duplicate-layer detection."""

    normalized = _normalize_pdf_text(value)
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
        previous.line_spans.extend(current.line_spans or [current.spans])
        previous.bbox = _union_bbox([previous.bbox, current.bbox])

    return merged


def _has_leading_list_marker(text: str) -> bool:
    value = _normalize_pdf_text(text).lstrip()
    return bool(re.match(
        r"^(?:[•▪◦‣⁃●○■□–—-]|(?:\}\s*){2,}|\d{1,3}[.)]|[A-Za-z][.)])(?:\s|$)",
        value,
    ))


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
    if _has_leading_list_marker(previous.text) or _has_leading_list_marker(current.text):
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
        can_join = bool(
            compact
            and span.text.strip()
            and compact[-1].text.strip()
            and (compact[-1].bold, compact[-1].italic, compact[-1].font_name)
            == (span.bold, span.italic, span.font_name)
        )
        if can_join:
            last = compact[-1]
            boxes = [box for box in (last.bbox, span.bbox) if box is not None]
            combined_bbox = _union_bbox(boxes) if boxes else None
            compact[-1] = TextSpan(
                text=last.text + span.text,
                bold=last.bold,
                italic=last.italic,
                font_size=max(last.font_size, span.font_size),
                font_name=last.font_name,
                bbox=combined_bbox,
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
            font_size=first.font_size, font_name=first.font_name, bbox=first.bbox,
        )
        last = trimmed[-1]
        trimmed[-1] = TextSpan(
            text=last.text.rstrip(), bold=last.bold, italic=last.italic,
            font_size=last.font_size, font_name=last.font_name, bbox=last.bbox,
        )
    return [span for span in trimmed if span.text]
