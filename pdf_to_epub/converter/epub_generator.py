"""Generate and structurally validate one reflowable EPUB 3 file."""

from __future__ import annotations

import html
import io
import posixpath
import re
import uuid
import zipfile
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
.toc-entry {
  display: flex;
  align-items: baseline;
  gap: 0.28em;
  margin: 0 0 0.38em;
  text-indent: 0;
  line-height: 1.35;
  break-inside: avoid;
}
.toc-label {
  flex: 0 1 auto;
  min-width: 0;
  overflow-wrap: anywhere;
}
.toc-leader {
  flex: 1 1 1em;
  min-width: 0.75em;
  border-bottom: 1px dotted currentColor;
  transform: translateY(-0.22em);
}
.toc-page {
  flex: 0 0 auto;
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
    fragments: list[str] = []
    has_own_title = False
    list_items: list[str] = []

    def flush_list() -> None:
        if list_items:
            fragments.append('<ul class="pdf-list">' + "".join(
                f"<li>{item}</li>" for item in list_items
            ) + "</ul>")
            list_items.clear()

    for element in plan.elements:
        if element.kind == "text":
            span_text = "".join(span.text for span in element.spans)
            marker = _leading_pdf_bullet_length(span_text)
            if marker:
                list_items.append(_render_span_range(element.spans, marker, len(span_text)).strip())
                continue

        flush_list()

        if element.kind == "image":
            if element.image_name not in images:
                continue
            asset = images[element.image_name]
            src = f"images/{_safe_path_component(asset.name)}"
            alt = f"Image from PDF page {element.page_number}"
            fragments.append(
                f'<figure><img src="{html.escape(src, quote=True)}" '
                f'alt="{html.escape(alt, quote=True)}" /></figure>'
            )
            continue

        text = _render_spans(element)
        if not text:
            continue

        toc_entries = _render_toc_entries(element)
        if toc_entries:
            fragments.extend(toc_entries)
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


_PDF_BULLET_PREFIX = re.compile(r"^\s*(?:\}\s*){2,}")
_TOC_LEADER = re.compile(r"[.·…]{3,}\s*\d{1,4}(?=\s|$)")


def _leading_pdf_bullet_length(text: str) -> int:
    """Return the length of the PDF's mis-decoded double-brace bullet marker."""

    match = _PDF_BULLET_PREFIX.match(text)
    return match.end() if match else 0


def _render_toc_entries(element: DocumentElement) -> list[str] | None:
    """Render dotted-leader TOC text as responsive label/leader/page rows.

    PyMuPDF often merges multiple visually separate TOC rows into one text
    block. Split at each dotted leader followed by a page number, while slicing
    the original spans so bold/italic formatting is retained.
    """

    text = "".join(span.text for span in element.spans)
    leading = len(text) - len(text.lstrip())
    trailing = len(text.rstrip())
    text = text[leading:trailing]
    matches = list(_TOC_LEADER.finditer(text))
    if not matches:
        return None

    entries: list[str] = []
    cursor = 0
    for match in matches:
        label_start = leading + cursor
        label_end = leading + match.start()
        while label_start < label_end and text[label_start].isspace():
            label_start += 1
        while label_end > label_start and text[label_end - 1].isspace():
            label_end -= 1
        page_match = re.search(r"\d{1,4}\s*$", match.group())
        if label_start >= label_end or page_match is None:
            cursor = match.end()
            continue

        page_start = leading + match.start() + page_match.start()
        page_end = leading + match.end()
        label_html = _render_span_range(element.spans, label_start, label_end).strip()
        page_html = _render_span_range(element.spans, page_start, page_end).strip()
        if label_html and page_html:
            entries.append(
                '<p class="toc-entry">'
                f'<span class="toc-label">{label_html}</span>'
                '<span class="toc-leader" aria-hidden="true"></span>'
                f'<span class="toc-page">{page_html}</span>'
                '</p>'
            )
        cursor = match.end()

    return entries or None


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
