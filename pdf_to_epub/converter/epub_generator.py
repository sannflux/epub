"""Generate and structurally validate one reflowable EPUB 3 file."""

from __future__ import annotations

import html
import io
import posixpath
import re
import statistics
import uuid
import zipfile
import unicodedata
from datetime import datetime, timezone
from pathlib import PurePosixPath
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

try:
    from ebooklib import epub
except ImportError:  # Keep validation utilities importable when the optional writer is missing.
    epub = None  # type: ignore[assignment]

from .pdf_extractor import ChapterPlan, DocumentElement, ExtractedDocument, detect_document_structure
from .validators import EPUBValidationError

EPUB_LANGUAGE = "en"
CSS_CONTENT = """\
html {
  -webkit-text-size-adjust: 100%;
  text-size-adjust: 100%;
}
body {
  margin: 5%;
  line-height: 1.62;
  font-family: Georgia, "Palatino Linotype", "Book Antiqua", serif;
  font-size: 1em;
  color: #222;
  overflow-wrap: break-word;
}
h1, h2, h3 {
  line-height: 1.25;
  font-family: sans-serif;
  page-break-after: avoid;
  break-after: avoid;
  margin: 1.7em 0 0.7em;
}
h1 { font-size: 1.7em; }
h2 { font-size: 1.4em; }
h3 { font-size: 1.15em; }
p {
  margin: 0 0 0.9em;
  text-indent: 1.15em;
  orphans: 2;
  widows: 2;
}
h1 + p, h2 + p, h3 + p, figure + p { text-indent: 0; }
figure {
  margin: 1.2em auto;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}
img {
  max-width: 100%;
  max-height: 85vh;
  height: auto;
  width: auto;
  object-fit: contain;
}
figcaption {
  font-size: 0.85em;
  color: #555;
  margin-top: 0.4em;
}
table.toc-table {
  width: 100%;
  table-layout: auto;
  border-collapse: collapse;
  margin: 0 0 0.38em;
  line-height: 1.35;
  page-break-inside: avoid;
  break-inside: avoid;
}
.toc-entry td {
  padding: 0;
  vertical-align: baseline;
  text-indent: 0;
}
.toc-label {
  overflow-wrap: anywhere;
  word-break: normal;
}
.toc-leader {
  width: 100%;
  min-width: 0.6em;
  padding: 0 0.25em;
}
.toc-leader span {
  display: block;
  height: 0.8em;
  border-bottom: 1px dotted currentColor;
}
.toc-page {
  width: 1%;
  padding-left: 0.3em !important;
  text-align: right;
  white-space: nowrap;
}
ul.pdf-list {
  margin: 0.6em 0 1em;
  padding-left: 1.45em;
  line-height: 1.55;
}
ul.pdf-list li {
  margin: 0.32em 0;
  padding-left: 0.12em;
}
ul.pdf-list li p {
  margin: 0;
  text-indent: 0;
}
"""


def create_epub(
    document: ExtractedDocument,
    *,
    title: str,
    author: str = "",
    language: str = EPUB_LANGUAGE,
) -> bytes:
    """Create a single validated, reflowable EPUB 3 package in memory."""

    if epub is None:
        raise RuntimeError("EbookLib is not installed. Run 'pip install -r requirements.txt'.")

    clean_title = _clean_text(title) or "Converted PDF"
    clean_author = _clean_text(author)
    if not document.character_count:
        raise ValueError(
            "No readable text was extracted. Enable OCR for scanned pages or upload a text-based PDF."
        )

    chapter_plans = detect_document_structure(document)
    if not chapter_plans:
        raise ValueError("No text chapters could be created from this PDF.")

    book = epub.EpubBook()
    book.version = "3.0"
    book.set_identifier(f"urn:uuid:{uuid.uuid4()}")
    book.set_title(clean_title)
    book.set_language(language)
    if clean_author:
        book.add_author(clean_author)
    book.add_metadata(
        "DC",
        "description",
        "Reflowable EPUB generated from an uploaded PDF. Text, headings, and available images were extracted locally.",
    )

    # Add a real EPUB 3 cover-image resource and a cover XHTML page. Google Play
    # Books requires the EPUB to contain a front-cover image.
    cover_data = document.cover_image_data or _make_fallback_cover(clean_title, clean_author)
    book.set_cover("cover.jpg", cover_data, create_page=True)

    stylesheet = epub.EpubItem(
        uid="book-style",
        file_name="book.css",
        media_type="text/css",
        content=CSS_CONTENT.encode("utf-8"),
    )
    book.add_item(stylesheet)

    for image_name, asset in document.images.items():
        item = epub.EpubItem(
            uid=f"img-{_safe_id(image_name)}",
            file_name=f"images/{_safe_path_component(image_name)}",
            media_type=asset.media_type,
            content=asset.data,
        )
        book.add_item(item)

    chapters: list[epub.EpubHtml] = []
    for index, plan in enumerate(chapter_plans, start=1):
        chapter = epub.EpubHtml(
            title=plan.title,
            file_name=f"chapter_{index:03d}.xhtml",
            lang=language,
        )
        body_content = _render_chapter(plan, document.images)
        chapter.set_content(
            _xhtml_document(
                title=plan.title,
                body=body_content,
            )
        )
        # Follow EbookLib's documented pattern: attach styles after set_content.
        # Both files are at the package root, so the generated href is simple.
        chapter.add_item(stylesheet)
        book.add_item(chapter)
        chapters.append(chapter)

    book.toc = tuple(chapters)
    # EbookLib's EPUB 3 writer emits a spine toc="ncx" attribute even when no
    # EpubNcx item exists. Include the NCX resource so that reference resolves.
    book.add_item(epub.EpubNcx())
    book.spine = ["cover", "nav", *chapters]
    book.add_item(epub.EpubNav())

    output = io.BytesIO()
    try:
        # raise_exceptions was added to make write failures observable rather
        # than silently returning an incomplete archive in newer EbookLib.
        epub.write_epub(output, book, options={"raise_exceptions": True})
    except TypeError:
        # Compatibility with older EbookLib releases whose write_epub() does
        # not accept raise_exceptions. The project pins >=0.21 in requirements.
        output = io.BytesIO()
        epub.write_epub(output, book)
    except Exception as exc:
        raise RuntimeError(f"EPUB generation failed: {exc}") from exc

    epub_bytes = output.getvalue()
    if not epub_bytes:
        raise RuntimeError("EPUB generation returned an empty file.")
    # Normalize the final package rather than trusting a particular EbookLib
    # release to emit exactly one unrefined modification timestamp.
    epub_bytes = _normalize_modified_metadata(epub_bytes)
    validate_epub(epub_bytes)
    return epub_bytes


def _make_fallback_cover(title: str, author: str) -> bytes:
    """Create a simple JPEG cover if the source PDF page could not be rendered."""

    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1200, 1600), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 66)
        author_font = ImageFont.truetype("DejaVuSans.ttf", 38)
    except OSError:
        title_font = ImageFont.load_default()
        author_font = ImageFont.load_default()

    def wrap(text: str, font, max_width: int) -> list[str]:
        words = text.split() or ["Untitled"]
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and draw.textbbox((0, 0), candidate, font=font)[2] > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines[:8]

    title_lines = wrap(title, title_font, 960)
    line_heights = [draw.textbbox((0, 0), line, font=title_font)[3] for line in title_lines]
    total_height = sum(line_heights) + max(0, len(title_lines) - 1) * 24
    y = max(250, (1600 - total_height) // 2 - 80)
    for line, height in zip(title_lines, line_heights):
        width = draw.textbbox((0, 0), line, font=title_font)[2]
        draw.text(((1200 - width) // 2, y), line, fill="#20242b", font=title_font)
        y += height + 24

    if author:
        author_lines = wrap(author, author_font, 900)
        y = min(1390, y + 100)
        for line in author_lines:
            width = draw.textbbox((0, 0), line, font=author_font)[2]
            draw.text(((1200 - width) // 2, y), line, fill="#626a73", font=author_font)
            y += draw.textbbox((0, 0), line, font=author_font)[3] + 12

    output = io.BytesIO()
    canvas.save(output, format="JPEG", quality=88, optimize=True)
    return output.getvalue()


def validate_epub(epub_bytes: bytes) -> None:
    """Validate the EPUB ZIP, OPF manifest/spine, XHTML, and local references."""

    if not epub_bytes:
        raise EPUBValidationError("The generated EPUB is empty.")

    try:
        with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as archive:
            names = set(archive.namelist())
            if "mimetype" not in names:
                raise EPUBValidationError("EPUB is missing the mimetype file.")
            infos = archive.infolist()
            if not infos or infos[0].filename != "mimetype":
                raise EPUBValidationError("The EPUB mimetype file must be the first ZIP entry.")
            if infos[0].compress_type != zipfile.ZIP_STORED:
                raise EPUBValidationError("The EPUB mimetype file must be stored without compression.")
            if archive.read("mimetype") != b"application/epub+zip":
                raise EPUBValidationError("The EPUB mimetype value is incorrect.")
            bad_member = archive.testzip()
            if bad_member:
                raise EPUBValidationError(f"The EPUB archive contains a corrupt member: {bad_member}.")

            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = container.find(".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile")
            if rootfile is None or not rootfile.attrib.get("full-path"):
                raise EPUBValidationError("The EPUB container does not identify a package document.")
            opf_path = rootfile.attrib["full-path"]
            if opf_path not in names:
                raise EPUBValidationError("The EPUB package document is missing.")
            package = ET.fromstring(archive.read(opf_path))

            namespace = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/"}
            if package.attrib.get("version") != "3.0":
                raise EPUBValidationError("The generated package is not an EPUB 3 publication.")
            if package.find(".//dc:title", namespace) is None:
                raise EPUBValidationError("The EPUB title metadata is missing.")
            if package.find(".//dc:language", namespace) is None:
                raise EPUBValidationError("The EPUB language metadata is missing.")
            unique_identifier = package.attrib.get("unique-identifier", "")
            if not unique_identifier or package.find(
                f".//dc:identifier[@id='{unique_identifier}']", namespace
            ) is None:
                raise EPUBValidationError("The EPUB unique identifier metadata is missing.")

            # EPUB 3 requires exactly one unrefined dcterms:modified property.
            # EbookLib writes this automatically; adding another one here would
            # make the package invalid and can cause reading apps to reject it.
            modified_properties = [
                node
                for node in package.findall(".//opf:metadata/opf:meta", namespace)
                if node.attrib.get("property") == "dcterms:modified"
                and "refines" not in node.attrib
            ]
            if len(modified_properties) != 1:
                raise EPUBValidationError(
                    "The EPUB metadata must contain exactly one dcterms:modified date."
                )
            modified_value = (modified_properties[0].text or "").strip()
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", modified_value):
                raise EPUBValidationError(
                    "The EPUB dcterms:modified date must use UTC format YYYY-MM-DDThh:mm:ssZ."
                )
            from datetime import datetime

            try:
                datetime.strptime(modified_value, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError as exc:
                raise EPUBValidationError(
                    "The EPUB dcterms:modified date is not a valid UTC date and time."
                ) from exc

            manifest: dict[str, str] = {}
            manifest_types: dict[str, str] = {}
            nav_items: list[str] = []
            cover_items: list[str] = []
            for item in package.findall(".//opf:manifest/opf:item", namespace):
                item_id = item.attrib.get("id", "")
                href = item.attrib.get("href", "")
                if not item_id or not href:
                    raise EPUBValidationError("The EPUB manifest contains an incomplete item.")
                resolved = _resolve_archive_path(opf_path, href)
                if resolved not in names:
                    raise EPUBValidationError(f"An EPUB manifest resource is missing: {resolved}")
                manifest[item_id] = resolved
                manifest_types[item_id] = item.attrib.get("media-type", "")
                properties = item.attrib.get("properties", "").split()
                if "nav" in properties:
                    nav_items.append(resolved)
                if "cover-image" in properties:
                    cover_items.append(resolved)

            if not cover_items:
                raise EPUBValidationError("The EPUB is missing its required front-cover image.")
            if not nav_items:
                raise EPUBValidationError("The EPUB 3 navigation document is missing from the manifest.")
            nav_root = ET.fromstring(archive.read(nav_items[0]))
            xhtml_ns = "http://www.w3.org/1999/xhtml"
            epub_ns = "http://www.idpf.org/2007/ops"
            toc_nav = [
                node for node in nav_root.iter(f"{{{xhtml_ns}}}nav")
                if "toc" in node.attrib.get(f"{{{epub_ns}}}type", "").split()
            ]
            if not toc_nav or not any(node.iter(f"{{{xhtml_ns}}}a") for node in toc_nav):
                raise EPUBValidationError("The EPUB navigation document has no table of contents links.")

            spine = package.find(".//opf:spine", namespace)
            if spine is None:
                raise EPUBValidationError("The EPUB spine is missing.")
            toc_id = spine.attrib.get("toc")
            if toc_id and (toc_id not in manifest or manifest_types.get(toc_id) != "application/x-dtbncx+xml"):
                raise EPUBValidationError("The EPUB spine references a missing or invalid NCX table of contents.")
            spine_ids = [item.attrib.get("idref", "") for item in spine.findall("opf:itemref", namespace)]
            if not spine_ids:
                raise EPUBValidationError("The EPUB spine contains no reading content.")
            for item_id in spine_ids:
                if item_id not in manifest:
                    raise EPUBValidationError(f"The EPUB spine references an unknown item: {item_id}")
            if not any(
                item_id != next((key for key, value in manifest.items() if value == nav_items[0]), "")
                and manifest[item_id].lower().endswith((".xhtml", ".html"))
                for item_id in spine_ids
            ):
                raise EPUBValidationError("The EPUB spine contains no readable chapter documents.")

            # Parse every XHTML resource and verify its local image/link targets.
            for archive_path in manifest.values():
                if not archive_path.lower().endswith((".xhtml", ".html")):
                    continue
                try:
                    root = ET.fromstring(archive.read(archive_path))
                except ET.ParseError as exc:
                    raise EPUBValidationError(f"An EPUB XHTML file is malformed: {archive_path}") from exc
                for node in root.iter():
                    for attribute in ("href", "src"):
                        reference = node.attrib.get(attribute)
                        if not reference:
                            continue
                        parsed = urlsplit(reference)
                        if parsed.scheme or parsed.netloc or reference.startswith("#"):
                            continue
                        target = _resolve_archive_path(archive_path, parsed.path)
                        if target and target not in names:
                            raise EPUBValidationError(
                                f"An EPUB document references a missing resource: {target}"
                            )
    except EPUBValidationError:
        raise
    except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as exc:
        raise EPUBValidationError(f"The generated EPUB package is invalid: {exc}") from exc


def _normalize_modified_metadata(epub_bytes: bytes) -> bytes:
    """Ensure the final OPF has exactly one valid unrefined modified date.

    EbookLib versions and downstream packaging steps have not always agreed
    on whether this metadata is added automatically. Normalize the written
    ZIP so the EPUB 3 package is deterministic and validator-safe.
    """

    opf_ns = "http://www.idpf.org/2007/opf"
    container_ns = "urn:oasis:names:tc:opendocument:xmlns:container"
    modified_property = "dcterms:modified"
    now_utc = datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as source:
            infos = source.infolist()
            if not infos or infos[0].filename != "mimetype":
                raise EPUBValidationError("The EPUB mimetype file must be the first ZIP entry.")
            contents = {info.filename: source.read(info.filename) for info in infos}

        container = ET.fromstring(contents["META-INF/container.xml"])
        rootfile = container.find(f".//{{{container_ns}}}rootfile")
        if rootfile is None or not rootfile.get("full-path"):
            raise EPUBValidationError("The EPUB container does not identify a package document.")
        opf_path = rootfile.get("full-path")
        if opf_path not in contents:
            raise EPUBValidationError("The EPUB package document is missing.")

        package = ET.fromstring(contents[opf_path])
        metadata = package.find(f"{{{opf_ns}}}metadata")
        if metadata is None:
            raise EPUBValidationError("The EPUB metadata section is missing.")

        modified_nodes = [
            node
            for node in metadata.findall(f"{{{opf_ns}}}meta")
            if node.get("property") == modified_property and "refines" not in node.attrib
        ]
        if modified_nodes:
            keep = modified_nodes[0]
            for duplicate in modified_nodes[1:]:
                metadata.remove(duplicate)
            value = (keep.text or "").strip()
            try:
                datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                keep.text = now_utc
        else:
            keep = ET.SubElement(metadata, f"{{{opf_ns}}}meta", {"property": modified_property})
            keep.text = now_utc

        ET.register_namespace("", opf_ns)
        ET.register_namespace("dc", "http://purl.org/dc/elements/1.1/")
        ET.register_namespace("opf", opf_ns)
        contents[opf_path] = ET.tostring(
            package,
            encoding="utf-8",
            xml_declaration=True,
        )

        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as destination:
            for info in infos:
                if info.filename == "mimetype":
                    info.compress_type = zipfile.ZIP_STORED
                    contents[info.filename] = b"application/epub+zip"
                destination.writestr(info, contents[info.filename])
        return output.getvalue()
    except EPUBValidationError:
        raise
    except (KeyError, zipfile.BadZipFile, ET.ParseError, OSError, ValueError) as exc:
        raise EPUBValidationError(f"Could not normalize EPUB modification metadata: {exc}") from exc


def _render_chapter(plan: ChapterPlan, images: dict) -> str:
    """Render a semantic chapter, including resilient lists and contents rows."""

    fragments: list[str] = []
    has_own_title = False
    list_items: list[str] = []
    list_kind: str | None = None
    toc_pages = _detect_toc_page_numbers(plan.elements)
    is_contents_chapter = _is_contents_heading(plan.title)
    if is_contents_chapter:
        toc_pages.update(element.page_number for element in plan.elements)
    paired_toc_rows, consumed_toc_elements = _render_paired_toc_rows(plan.elements, toc_pages)
    toc_heading_pages: set[int] = set()

    def flush_list() -> None:
        nonlocal list_kind
        if list_items:
            tag = "ol" if list_kind == "ordered" else "ul"
            fragments.append(
                f'<{tag} class="pdf-list">'
                + "".join(f"<li>{item}</li>" for item in list_items)
                + f"</{tag}>"
            )
            list_items.clear()
        list_kind = None

    for element in plan.elements:
        if element.kind == "image":
            flush_list()
            if element.image_name not in images:
                continue
            asset = images[element.image_name]
            src = f"images/{_safe_path_component(asset.name)}"
            alt = f"Illustration from PDF page {element.page_number}"
            fragments.append(
                f'<figure><img src="{html.escape(src, quote=True)}" '
                f'alt="{html.escape(alt, quote=True)}" /></figure>'
            )
            continue

        raw_text = "".join(span.text for span in element.spans)
        if not raw_text.strip():
            continue

        # Contents pages need row-level parsing: PDF exports often put the page
        # number in a separate right-aligned span or line, and must not become
        # wrapped prose with the number orphaned underneath.
        if element.page_number in toc_pages:
            flush_list()
            if id(element) in consumed_toc_elements:
                continue
            if id(element) in paired_toc_rows:
                fragments.extend(paired_toc_rows[id(element)])
                continue
            if _is_contents_heading(raw_text):
                if element.page_number not in toc_heading_pages:
                    heading_tag = "h1" if is_contents_chapter else "h2"
                    fragments.append(f"<{heading_tag}>{_render_spans(element)}</{heading_tag}>")
                    toc_heading_pages.add(element.page_number)
                    if is_contents_chapter:
                        has_own_title = True
                continue
            toc_rows = _render_toc_entries(element)
            if toc_rows:
                fragments.extend(toc_rows)
            else:
                text = _render_spans(element)
                if text and not re.fullmatch(r"\d{1,4}", html.unescape(re.sub(r"<.*?>", "", text)).strip()):
                    fragments.append(f'<p class="toc-subentry">{text}</p>')
            continue

        marker = _leading_list_marker(raw_text)
        if marker:
            marker_length, detected_kind = marker
            if list_kind and list_kind != detected_kind:
                flush_list()
            list_kind = detected_kind
            item_html = _render_span_range(element.spans, marker_length, len(raw_text)).strip()
            if item_html:
                list_items.append(item_html)
            continue

        flush_list()

        text = _render_spans(element)
        if not text:
            continue

        if element.heading_level:
            level = min(3, max(1, element.heading_level))
            fragments.append(f"<h{level}>{text}</h{level}>")
            if level == 1 and not has_own_title:
                has_own_title = True
        else:
            fragments.append(f"<p>{text}</p>")

    flush_list()

    if not has_own_title:
        fragments.insert(0, f"<h1>{html.escape(plan.title)}</h1>")
    return "\n".join(fragments)


def _render_spans(element: DocumentElement) -> str:
    raw_text = "".join(span.text for span in element.spans)
    start = len(raw_text) - len(raw_text.lstrip())
    end = len(raw_text.rstrip())
    return _render_span_range(element.spans, start, end).strip()


def _render_span_range(spans, start: int, end: int) -> str:
    """Render a character range while preserving emphasis across PDF spans."""

    rendered: list[str] = []
    offset = 0
    for span in spans:
        span_start = offset
        span_end = offset + len(span.text)
        offset = span_end
        clip_start = max(start, span_start)
        clip_end = min(end, span_end)
        if clip_start >= clip_end:
            continue
        value = html.escape(span.text[clip_start - span_start : clip_end - span_start], quote=False)
        if not value:
            continue
        if span.italic:
            value = f"<em>{value}</em>"
        if span.bold:
            value = f"<strong>{value}</strong>"
        rendered.append(value)
    return "".join(rendered)


_LIST_MARKER = re.compile(
    r"^[\s\u200b-\u200f]*(?P<marker>(?:\}[\s\u200b-\u200f]*?){2,}|[•▪◦‣⁃●○■□*-]|\d{1,3}[.)]|[A-Za-z][.)])"
    r"(?:[\s\u00a0\u2000-\u200f\u202f\u205f\u3000]+|$)"
)
_TOC_ROW = re.compile(
    r"^(?P<label>.*?)(?:[.·…‧∙⋅]{2,}\s*|\s{1,})(?P<page>\d{1,4})$"
)


def _clean_extracted_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", value)
    value = value.replace("\u00a0", " ")
    return value


def _leading_list_marker(text: str) -> tuple[int, str] | None:
    """Recognize list markers and return their offset in the original text.

    Match against the raw string rather than its normalized copy: the returned
    character offset is applied to the original styled PDF spans, so removing
    zero-width characters before matching would shift the formatting boundary.
    """

    match = _LIST_MARKER.match(text)
    if not match:
        return None
    marker = match.group("marker")
    kind = "ordered" if re.fullmatch(r"(?:\d{1,3}[.)]|[A-Za-z][.)])", marker.strip()) else "unordered"
    return match.end(), kind


def _leading_pdf_bullet_length(text: str) -> int:
    """Backward-compatible helper used by older callers/tests."""

    marker = _leading_list_marker(text)
    if marker and marker[1] == "unordered":
        return marker[0]
    return 0


def _is_contents_heading(text: str) -> bool:
    return bool(re.fullmatch(r"\s*(?:table of )?contents\s*", _clean_extracted_text(text), re.IGNORECASE))


def _toc_line_text(spans) -> str:
    return _clean_extracted_text("".join(span.text for span in spans)).strip()


def _parse_toc_line(spans) -> tuple[int, int] | None:
    text = _toc_line_text(spans)
    match = _TOC_ROW.match(text)
    if not match:
        # A page number may touch the final title word in badly encoded PDFs.
        # Only accept this when geometry shows a right-aligned separate span.
        if len(spans) >= 2:
            last = spans[-1]
            if re.fullmatch(r"\d{1,4}", last.text.strip()) and last.bbox is not None:
                previous_boxes = [span.bbox for span in spans[:-1] if span.bbox is not None]
                if previous_boxes:
                    previous_right = max(box[2] for box in previous_boxes)
                    gap = last.bbox[0] - previous_right
                    if gap >= max(3.0, last.font_size * 0.3):
                        return len(text) - len(last.text), len(text)
        return None
    label = match.group("label").rstrip(" .·…‧∙⋅")
    if len(label.strip()) < 2:
        return None
    page_start = match.start("page")
    return page_start, len(text)


def _detect_toc_page_numbers(elements: list[DocumentElement]) -> set[int]:
    by_page: dict[int, list[DocumentElement]] = {}
    for element in elements:
        if element.kind == "text":
            by_page.setdefault(element.page_number, []).append(element)
    toc_pages: set[int] = set()
    for page_number, page_elements in by_page.items():
        has_contents_heading = any(_is_contents_heading(element.text) for element in page_elements)
        row_count = sum(
            1
            for element in page_elements
            for line in (element.line_spans or [element.spans])
            if _parse_toc_line(line) is not None
        )
        paired_count = _count_paired_toc_rows(page_elements)
        if row_count >= (2 if has_contents_heading else 4) or (
            has_contents_heading and (row_count >= 2 or paired_count >= 2)
        ):
            toc_pages.add(page_number)
    return toc_pages


def _count_paired_toc_rows(elements: list[DocumentElement]) -> int:
    text_elements = [element for element in elements if element.kind == "text"]
    right_edge = max((element.bbox[2] for element in text_elements), default=0.0)
    number_elements = [
        element for element in text_elements
        if re.fullmatch(r"\d{1,4}", element.text.strip())
        and element.bbox[0] >= right_edge * 0.55
    ]
    labels = [
        element for element in text_elements
        if len(element.text.strip()) >= 3
        and not re.fullmatch(r"\d{1,4}", element.text.strip())
        and not _is_contents_heading(element.text)
    ]
    used_labels: set[int] = set()
    count = 0
    for number in number_elements:
        number_mid = (number.bbox[1] + number.bbox[3]) / 2
        options = []
        for label in labels:
            if id(label) in used_labels or label.bbox[2] > number.bbox[0] + 3:
                continue
            label_mid = (label.bbox[1] + label.bbox[3]) / 2
            distance = abs(number_mid - label_mid)
            tolerance = max(7.0, (number.bbox[3] - number.bbox[1]) * 0.9)
            if distance <= tolerance:
                options.append((distance, label))
        if options:
            _, label = min(options, key=lambda item: item[0])
            used_labels.add(id(label))
            count += 1
    return count


def _render_paired_toc_rows(
    elements: list[DocumentElement],
    toc_pages: set[int],
) -> tuple[dict[int, list[str]], set[int]]:
    """Pair right-aligned page numbers with one- or multi-line TOC labels.

    PDF contents pages sometimes store each wrapped title line as a separate
    text block and the page number alongside only the final line. Pull adjacent
    lines back into one label cell so the title is not left behind as stray text.
    """

    rendered: dict[int, list[str]] = {}
    consumed: set[int] = set()
    by_page: dict[int, list[DocumentElement]] = {}
    for element in elements:
        if element.kind == "text" and element.page_number in toc_pages:
            by_page.setdefault(element.page_number, []).append(element)

    for page_elements in by_page.values():
        right_edge = max((element.bbox[2] for element in page_elements), default=0.0)
        number_elements = sorted(
            (
                element for element in page_elements
                if re.fullmatch(r"\d{1,4}", element.text.strip())
                and element.bbox[0] >= right_edge * 0.55
            ),
            key=lambda element: (element.bbox[1], element.bbox[0]),
        )
        labels = [
            element for element in page_elements
            if len(element.text.strip()) >= 3
            and not re.fullmatch(r"\d{1,4}", element.text.strip())
            and not _is_contents_heading(element.text)
        ]
        used_labels: set[int] = set()
        for number in number_elements:
            number_mid = (number.bbox[1] + number.bbox[3]) / 2
            options = []
            for label in labels:
                if id(label) in used_labels or label.bbox[2] > number.bbox[0] + 3:
                    continue
                label_mid = (label.bbox[1] + label.bbox[3]) / 2
                distance = abs(number_mid - label_mid)
                tolerance = max(7.0, (number.bbox[3] - number.bbox[1]) * 0.9)
                if distance <= tolerance:
                    options.append((distance, label))
            if not options:
                continue

            _, last_line = min(options, key=lambda item: item[0])
            row_lines = [last_line]
            current = last_line
            current_sizes = [span.font_size for span in current.spans if span.font_size > 0]
            reference_size = max(current_sizes) if current_sizes else 10.0

            # Walk upward through immediately adjacent, similarly indented lines.
            # Labels already paired with an earlier page number cannot be pulled
            # into the current row.
            while True:
                previous_options: list[tuple[float, DocumentElement]] = []
                for candidate in labels:
                    if id(candidate) in used_labels or candidate in row_lines:
                        continue
                    gap = current.bbox[1] - candidate.bbox[3]
                    if gap < -2.0 or gap > max(3.5, reference_size * 0.28):
                        continue
                    if abs(candidate.bbox[0] - current.bbox[0]) > max(7.0, reference_size * 0.6):
                        continue
                    candidate_sizes = [span.font_size for span in candidate.spans if span.font_size > 0]
                    if candidate_sizes and abs(statistics.median(candidate_sizes) - reference_size) > max(1.5, reference_size * 0.18):
                        continue
                    if candidate.bbox[1] >= current.bbox[1]:
                        continue
                    previous_options.append((gap, candidate))
                if not previous_options:
                    break
                _, previous_line = min(previous_options, key=lambda item: item[0])
                row_lines.insert(0, previous_line)
                current = previous_line

            label_parts = []
            for line in row_lines:
                raw_label = "".join(span.text for span in line.spans)
                trimmed_label = raw_label.rstrip(" .·…‧∙⋅")
                label_parts.append(
                    _render_span_range(line.spans, 0, len(trimmed_label)).strip()
                )
            label_html = " ".join(part for part in label_parts if part)
            number_html = _render_spans(number)
            if not label_html or not number_html:
                continue

            # Place the row at the first line in the visual sequence. The later
            # wrapped lines and the page-number block are consumed, so they do
            # not reappear as isolated paragraphs.
            row_anchor = row_lines[0]
            rendered.setdefault(id(row_anchor), []).append(_toc_row(label_html, number_html))
            used_labels.update(id(line) for line in row_lines)
            consumed.add(id(number))
            consumed.update(id(line) for line in row_lines[1:])
    return rendered, consumed

def _render_span_sequence_range(spans, start: int, end: int) -> str:
    return _render_span_range(spans, start, end)


def _toc_row(label_html: str, page_html: str) -> str:
    """Use a real table row so the label wraps while its page stays in a column."""

    return (
        '<table class="toc-table"><tbody><tr class="toc-entry">'
        f'<td class="toc-label">{label_html}</td>'
        '<td class="toc-leader" aria-hidden="true"><span></span></td>'
        f'<td class="toc-page">{page_html}</td>'
        '</tr></tbody></table>'
    )


def _render_toc_entries(element: DocumentElement) -> list[str] | None:
    """Render TOC rows, rejoining wrapped title lines before their page number.

    PDF contents pages often put the first half of a long entry on a line with
    no dotted leaders, then place the remainder and page number on the next
    line. Keeping each visual line as a separate row silently drops the title
    prefix; this joins only adjacent lines with matching indentation and type.
    """

    if not element.line_spans:
        text = _toc_line_text(element.spans)
        matches = list(re.finditer(
            r"(?P<label>.+?)[.·…‧∙⋅]{2,}\s*(?P<page>\d{1,4})(?=\s|$)",
            text,
        ))
        rows = [
            _toc_row(html.escape(match.group("label").strip()), html.escape(match.group("page")))
            for match in matches if match.group("label").strip()
        ]
        return rows or None

    lines = element.line_spans
    output: list[str] = []
    pending_prefix: list[list[TextSpan]] = []

    def line_metrics(spans: list[TextSpan]) -> tuple[float | None, float | None]:
        boxes = [span.bbox for span in spans if span.bbox is not None]
        x0 = min((box[0] for box in boxes), default=None)
        sizes = [span.font_size for span in spans if span.font_size > 0]
        size = statistics.median(sizes) if sizes else None
        return x0, size

    def render_prefix(lines_to_join: list[list[TextSpan]]) -> str:
        rendered_parts: list[str] = []
        for prefix_line in lines_to_join:
            raw = "".join(span.text for span in prefix_line).rstrip()
            if raw:
                rendered_parts.append(
                    _render_span_sequence_range(prefix_line, 0, len(raw)).strip()
                )
        return " ".join(part for part in rendered_parts if part)

    for line_spans in lines:
        line_text = _toc_line_text(line_spans)
        parsed = _parse_toc_line(line_spans)
        leader_groups = len(re.findall(r"[.·…‧∙⋅]{2,}", line_text))
        if parsed is not None and leader_groups <= 1:
            page_start, page_end = parsed
            label_text = line_text[:page_start].rstrip(" .·…‧∙⋅")
            if not label_text:
                continue
            label_html = _render_span_sequence_range(line_spans, 0, len(label_text)).strip()
            prefix_html = render_prefix(pending_prefix) if pending_prefix else ""
            if prefix_html:
                label_html = f"{prefix_html} {label_html}"
            page_html = _render_span_sequence_range(line_spans, page_start, page_end).strip()
            if not page_html:
                page_html = html.escape(line_text[page_start:page_end])
            if label_html and page_html:
                output.append(_toc_row(label_html, page_html))
            pending_prefix.clear()
            continue

        # This line has no page number/leader. Treat it as a wrapped title only
        # when the following numbered line has matching indent and font size.
        if not line_text.strip():
            continue
        if pending_prefix:
            previous_x, previous_size = line_metrics(pending_prefix[-1])
            current_x, current_size = line_metrics(line_spans)
            same_indent = (
                previous_x is None or current_x is None
                or abs(previous_x - current_x) <= max(7.0, (previous_size or 10.0) * 0.6)
            )
            same_size = (
                previous_size is None or current_size is None
                or abs(previous_size - current_size) <= max(1.5, previous_size * 0.15)
            )
            # A sequence can wrap more than once, but only continue when its
            # baseline progression remains like adjacent text lines.
            previous_boxes = [span.bbox for span in pending_prefix[-1] if span.bbox]
            current_boxes = [span.bbox for span in line_spans if span.bbox]
            adjacent = True
            if previous_boxes and current_boxes:
                previous_bottom = max(box[3] for box in previous_boxes)
                current_top = min(box[1] for box in current_boxes)
                adjacent = -2.0 <= current_top - previous_bottom <= max(8.0, (current_size or 10.0) * 1.2)
            if not (same_indent and same_size and adjacent):
                # Preserve unexpected unnumbered TOC text instead of dropping it.
                raw = "".join(span.text for span in pending_prefix[0]).strip()
                if raw:
                    output.append(f'<p class="toc-subentry">{html.escape(raw)}</p>')
                pending_prefix.clear()
        pending_prefix.append(line_spans)

    # Preserve any trailing line fragments if the source has a genuinely
    # incomplete TOC entry; do not silently discard extracted words.
    for pending in pending_prefix:
        raw = "".join(span.text for span in pending).strip()
        if raw:
            output.append(f'<p class="toc-subentry">{html.escape(raw)}</p>')

    return output or None

def _xhtml_document(*, title: str, body: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">\n'
        '<head>\n'
        '<meta charset="utf-8" />\n'
        f'<title>{html.escape(title)}</title>\n'
        '</head>\n'
        f'<body>{body}</body>\n'
        '</html>'
    )


def _resolve_archive_path(base_file: str, href: str) -> str:
    if not href:
        return ""
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(base_file), href))
    if joined.startswith("../") or joined == "..":
        return joined
    return joined.lstrip("/")


def _safe_path_component(value: str) -> str:
    name = PurePosixPath(value).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "asset.bin"


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", value)[:80] or "image"


def _clean_text(value: str) -> str:
    return " ".join(str(value or "").replace("\x00", " ").split()).strip()[:300]
