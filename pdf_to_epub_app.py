"""PDF -> EPUB converter (Streamlit), layout-aware general-purpose edition.

Run:
    streamlit run pdf_to_epub_google_play_books_v7.py

Install:
    python -m pip install streamlit PyMuPDF Pillow EbookLib

The converter uses EbookLib to create the EPUB package. If EbookLib is not
installed, an optional local simple_epub.py writer can be used as a fallback.

Normal text remains reflowable. Reliable tables become responsive HTML;
complex figures and unreliable tables are preserved as local images so the
surrounding text can still reflow on an e-reader.
"""

import hashlib
import io
import math
import re
import uuid
from collections import Counter, defaultdict
from html import escape

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older installs
    import fitz

try:
    import streamlit as st
except ImportError:  # allows the conversion core to be tested without the UI package
    st = None

try:
    from ebooklib import epub
except ImportError:
    try:
        from simple_epub import epub  # optional local fallback
    except ImportError:  # the app can still be imported; conversion reports the missing writer
        epub = None

from PIL import Image


TERMINAL = tuple('.!?:;"\'”’»)…]')
MEDIA = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}
EDGE = 0.15
BAD_XML = re.compile("[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\ud800-\\udfff\\ufffe\\uffff]")
TEXT_ONLY = getattr(fitz, "TEXTFLAGS_TEXT", 0)

IT_ON, IT_OFF = "\ue000", "\ue001"
MONO_HINT = ("mono", "courier", "consolas", "typewriter")
BOX_PAD = 22
LABEL = re.compile(r"^[A-Z][\w' ]{0,40}:\s")
PAGE_NUM = re.compile(r"(page\s*)?\d{1,4}", re.I)
REFERENCE_HEADING = re.compile(r"^(?:references|bibliography|works cited)\s*$", re.I)
REFERENCE_START = re.compile(r"^\s*(?:\[\d{1,3}\]|\d{1,3}[.)])\s+\S")

CSS = """\
body { line-height: 1.4; }
p { margin: 0 0 0.5em 0; text-align: left; }
h1, h2 { text-align: center; line-height: 1.2; margin: 1.2em 0 0.6em 0;
         page-break-after: avoid; }
img { max-width: 100%; height: auto; }
p.sep { text-align: center; margin: 1.2em 0; letter-spacing: 0.4em; }
div.box { margin: 1em 0; padding: 0.65em 0.8em;
          background-color: #eeeeee; border-left: 3px solid #888888;
          font-family: sans-serif; font-size: 0.94em; }
div.box p { margin: 0 0 0.55em 0; padding: 0; text-align: left;
            text-indent: 0; }
div.box p:last-child { margin-bottom: 0; }
.printed-toc { margin: 0.5em 0 1em 0; padding: 0; }
.printed-toc p { display: block; margin: 0 0 0.42em 0; padding: 0;
                 text-align: left; text-indent: 0; }
.printed-toc .toc-level-1 { padding-left: 1.1em; }
.printed-toc .toc-level-2 { padding-left: 2.2em; }
.printed-toc .toc-level-3, .printed-toc .toc-level-4 { padding-left: 3.2em; }
.printed-toc .toc-page { float: right; padding-left: 0.5em; white-space: nowrap; }
.printed-toc .toc-title { padding-right: 0.25em; }
p.post { font-family: monospace; font-size: 0.85em; text-align: left;
         margin: 0 0 0.35em 0; padding-left: 0.8em;
         border-left: 2px solid rgba(128, 128, 128, 0.5); }
p.bullet { text-align: left; padding-left: 1.25em; text-indent: -1.1em;
           margin: 0 0 0.55em 0; }
p.numbered { text-align: left; padding-left: 1.5em; text-indent: -1.5em;
              margin: 0 0 0.65em 0; }
.table-wrap { display: block; width: 100%; max-width: 100%;
              margin: 0.8em 0 1.2em 0; page-break-inside: avoid; }
table.pdf-table { border-collapse: collapse; width: 100%; max-width: 100%;
                   table-layout: fixed; font-size: 0.76em; line-height: 1.25;
                   page-break-inside: auto; }
table.pdf-table th, table.pdf-table td { border: 1px solid #888; padding: 0.28em 0.30em;
                                          text-align: left; vertical-align: middle;
                                          white-space: normal; word-break: break-word;
                                          overflow-wrap: break-word; -webkit-hyphens: auto; }
table.pdf-table th { background: #e7edf5; font-weight: bold; }
table.pdf-table tr.table-title th { background: #cbd8eb; font-size: 1.0em; text-align: center; }
/* Dense tables wrap within the available reading width on narrow screens. */
table.pdf-table.wide { width: 100%; max-width: 100%; table-layout: fixed; }
table.pdf-table.wide th, table.pdf-table.wide td { min-width: 0; }
table.pdf-table.compact th, table.pdf-table.compact td { text-align: center; }
figure.page-art { margin: 1em 0; text-align: center; page-break-inside: avoid; }
figure.page-art img { display: block; width: 100%; max-width: 100%; height: auto; }
"""


def clean_xml(t):
    """Remove characters that are illegal in XML 1.0."""
    return BAD_XML.sub("", t or "")


def norm(t):
    """Normalise a line so 'Page 51 X' and 'Page 52 X' compare equal."""
    return re.sub(r"\d+", "#", t.strip().lower())


def plain(s):
    """Text without italic markers."""
    return s.replace(IT_ON, "").replace(IT_OFF, "")


def join_lines(prev, new):
    """Join two pieces of one paragraph, rejoining hyphenated words."""
    if plain(prev).endswith("-") and plain(new)[:1].islower():
        m = re.search("-(" + IT_OFF + "*)$", prev)
        if m:
            return prev[:m.start()] + m.group(1) + new
    return prev + " " + new


def fmt(s):
    """Marked-up paragraph text -> safe HTML."""
    s = re.sub(IT_OFF + r"(\s*)" + IT_ON, r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return escape(s).replace(IT_ON, "<i>").replace(IT_OFF, "</i>")


def _is_symbol_bullet_span(sp):
    """Recognise common bullet glyphs, including legacy symbol-font mappings."""
    font = (sp.get("font") or "").lower()
    text = (sp.get("text") or "").strip()
    if text in {"•", "●", "▪", "◦", "‣", "⁃", "∙"}:
        return True
    symbol_font = any(token in font for token in
                      ("wingdings", "webdings", "zapf", "dingbat", "symbol"))
    return symbol_font and text in ("}", "}}", "l", "n", "u")


def line_is_bullet(ln):
    return any(_is_symbol_bullet_span(sp) for sp in ln.get("spans", []))


def bullet_text_anchor(ln):
    """Return the x-coordinate where a bullet's text (not its marker) begins."""
    for sp in ln.get("spans", []):
        if _is_symbol_bullet_span(sp) or not (sp.get("text") or "").strip():
            continue
        bbox = sp.get("bbox")
        if bbox and len(bbox) >= 4:
            return float(bbox[0])
    return float(ln.get("bbox", (0, 0, 0, 0))[0])


def bullet_sentence_finished(value):
    """Whether a bullet line looks like the end of its sentence/item."""
    value = plain(value).rstrip()
    return bool(re.search(r"[.!?…][\"'”’)]*$", value))


def is_cross_block_bullet_continuation(ln, state, page_number, body_size):
    """Recognise a wrapped bullet line emitted as a separate PDF text block.

    This relies on alignment and vertical proximity rather than any book-,
    language-, or font-specific wording. The previous line must still be
    incomplete, and the new line must start at the bullet's text column.
    """
    if not state or not state.get("open") or state.get("page") != page_number:
        return False
    bbox = ln.get("bbox")
    if not bbox or len(bbox) < 4:
        return False
    x0, y0, _, _ = map(float, bbox)
    tolerance = max(5.0, body_size * 0.55)
    if abs(x0 - state["anchor"]) > tolerance:
        return False
    gap = y0 - state["bottom"]
    max_gap = max(body_size * 1.8, state["height"] * 1.7)
    if gap < -3.0 or gap > max_gap:
        return False
    # A substantially larger line is more likely to be a heading.
    if line_size(ln) > body_size * 1.22:
        return False
    return True


def line_text(ln):
    # Omit a recognized bullet glyph; pages_to_items emits a semantic bullet.
    parts = [sp["text"] for sp in ln.get("spans", [])
             if not _is_symbol_bullet_span(sp)]
    return clean_xml("".join(parts)).strip()


def is_italic(sp):
    f = (sp.get("font") or "").lower()
    return bool(sp.get("flags", 0) & 2) or "italic" in f or "oblique" in f


def line_html(ln):
    """Line text with italic runs wrapped in private markers."""
    parts = []
    for sp in ln["spans"]:
        if _is_symbol_bullet_span(sp):
            continue
        t = clean_xml(sp["text"])
        if not t:
            continue
        parts.append(IT_ON + t + IT_OFF if is_italic(sp) and t.strip() else t)
    s = "".join(parts)
    s = re.sub(IT_OFF + r"(\s*)" + IT_ON, r"\1", s)
    s = re.sub(IT_ON + r"(\s+)", r"\1" + IT_ON, s)
    s = re.sub(r"(\s+)" + IT_OFF, IT_OFF + r"\1", s)
    return s.strip()


def line_font(ln):
    for sp in ln["spans"]:
        if sp["text"].strip():
            return (sp.get("font") or "").lower()
    return ""


def line_size(ln):
    """Dominant font size by character count."""
    sizes = Counter()
    for sp in ln["spans"]:
        s = sp["text"].strip()
        if s:
            sizes[round(sp["size"], 1)] += len(s)
    return sizes.most_common(1)[0][0] if sizes else 0


def _line_starts_bold(ln):
    """Whether the first visible text run is bold (useful for callout labels)."""
    for sp in ln.get("spans", []):
        if (sp.get("text") or "").strip():
            font = (sp.get("font") or "").lower()
            return bool(sp.get("flags", 0) & 16) or "bold" in font
    return False


def line_is_bold(ln):
    """Return True when the line's dominant text is bold."""
    weighted = Counter()
    for sp in ln.get("spans", []):
        text = (sp.get("text") or "").strip()
        if not text:
            continue
        font = (sp.get("font") or "").lower()
        bold = bool(sp.get("flags", 0) & 16) or "bold" in font
        weighted[bold] += len(text)
    return bool(weighted and weighted[True] > weighted[False])


def in_edge(ln, page_h):
    return ln["bbox"][3] < page_h * EDGE or ln["bbox"][1] > page_h * (1 - EDGE)


def text_blocks(page, **kw):
    """Text-only blocks; avoids decoding image bytes during analysis passes."""
    return [b for b in page.get_text("dict", flags=TEXT_ONLY, **kw)["blocks"]
            if b.get("type") == 0]


def _text_highlight_rects(page, drawings=None, blocks=None):
    """Identify thin filled rectangles that sit directly behind text lines.

    PDF highlighter annotations are commonly exported as one small filled
    rectangle per line (or per highlighted fragment). They are decorations,
    not callout containers or illustrations. Treating them as layout objects
    breaks paragraphs and can cause whole passages to be rasterized. This
    detector uses geometry and text overlap rather than a particular color,
    so it also works with yellow, orange, green, and other highlight colors.
    """
    try:
        drawings = drawings if drawings is not None else page.get_drawings()
        blocks = blocks if blocks is not None else text_blocks(page)
    except Exception:
        return []

    text_lines = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            if not line_text(line):
                continue
            box = fitz.Rect(line.get("bbox", (0, 0, 0, 0)))
            if box.is_empty or box.height <= 0:
                continue
            text_lines.append(box)

    highlights = []
    for drawing in drawings:
        if not drawing.get("fill") or drawing.get("rect") is None:
            continue
        rect = fitz.Rect(drawing["rect"])
        if rect.is_empty or rect.height <= 0:
            continue
        # A text highlight is a long, shallow shape, not a paragraph-sized box.
        if rect.width / max(rect.height, 0.1) < 4.5:
            continue
        matched = False
        for line_box in text_lines:
            height_ratio = rect.height / max(line_box.height, 0.1)
            if not 0.55 <= height_ratio <= 1.65:
                continue
            overlap_y = max(0.0, min(rect.y1, line_box.y1) - max(rect.y0, line_box.y0))
            overlap_x = max(0.0, min(rect.x1, line_box.x1) - max(rect.x0, line_box.x0))
            y_coverage = overlap_y / max(0.1, min(rect.height, line_box.height))
            x_coverage = overlap_x / max(0.1, min(rect.width, line_box.width))
            if y_coverage >= 0.62 and x_coverage >= 0.50:
                matched = True
                break
        if matched:
            highlights.append(rect)
    return highlights


def shaded_rects(page, drawings=None):
    """Filled, non-white rectangles that look like genuine text containers.

    Excludes line-height text highlights. Those must not turn individual
    highlighted lines into separate box paragraphs.
    """
    out, seen = [], set()
    try:
        drawings = drawings if drawings is not None else page.get_drawings()
        highlight_rects = _text_highlight_rects(page, drawings=drawings)
    except Exception:
        return out
    w = page.rect.width
    for d in drawings:
        fill, raw_rect = d.get("fill"), d.get("rect")
        if not fill or raw_rect is None:
            continue
        r = fitz.Rect(raw_rect)
        if any(r == hr for hr in highlight_rects):
            continue
        if ((len(fill) in (1, 3) and min(fill) >= 0.97)
                or (len(fill) == 4 and max(fill) <= 0.03)):
            continue
        if r.width < 150 or r.height < 12 or r.width > w * 0.95:
            continue
        key = (round(r.x0), round(r.y0), round(r.x1), round(r.y1))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def rect_for(ln, rects):
    x0, y0, x1, y1 = ln["bbox"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i, r in enumerate(rects):
        if r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1:
            return i, r
    return None, None


def layout_info(doc, sample_pages=30):
    """Estimate body size, left margin, right edge, and indent style."""
    sizes, x0s, x1s = Counter(), Counter(), Counter()
    total = 0
    step = max(1, len(doc) // sample_pages)
    for i in range(0, len(doc), step):
        page = doc[i]
        h = page.rect.height
        for b in text_blocks(page):
            for ln in b["lines"]:
                if not line_text(ln) or in_edge(ln, h):
                    continue
                total += 1
                x0s[round(ln["bbox"][0])] += 1
                x1s[round(ln["bbox"][2])] += 1
                for sp in ln["spans"]:
                    sizes[round(sp["size"], 1)] += len(sp["text"].strip())
    body = sizes.most_common(1)[0][0] if sizes else 11.0
    need = max(3, int(total * 0.03))
    common0 = [x for x, c in x0s.items() if c >= need]
    common1 = [x for x, c in x1s.items() if c >= need]
    margin = min(common0) if common0 else (x0s.most_common(1)[0][0] if x0s else 0)
    right = max(common1) if common1 else (x1s.most_common(1)[0][0] if x1s else 0)
    indented = sum(c for x, c in x0s.items() if margin + 6 < x < margin + 60)
    return body, margin, right, (total > 0 and indented / total > 0.04)


def shrink_image(data, quality, max_w):
    """Re-encode as JPEG on white, downscaled to max_w pixels wide."""
    try:
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        if im.width > max_w:
            new_h = max(1, round(im.height * max_w / im.width))
            im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        out = io.BytesIO()
        bg.convert("RGB").save(out, format="JPEG", quality=int(quality), optimize=True)
        return out.getvalue()
    except Exception:
        return None


def looks_like_mask_frame(data):
    """Reject flat white clipping placeholders with dark rectangular borders.

    The original PDF includes several such masks as image blocks. They carry
    no artwork: the centre is uniformly white and only the thin outer edge is
    dark. Sampling the actual edge (rather than a 6% band) catches the thin
    border without misclassifying photos or charts.
    """
    try:
        im = Image.open(io.BytesIO(data)).convert("L")
        w, h = im.size
        if w < 60 or h < 60:
            return False
        px = im.load()
        sx, sy = max(1, w // 100), max(1, h // 100)
        band_x, band_y = max(2, int(w * 0.018)), max(2, int(h * 0.018))
        border, center = [], []
        for y in range(0, h, sy):
            for x in range(0, w, sx):
                value = px[x, y]
                if x < band_x or x >= w - band_x or y < band_y or y >= h - band_y:
                    border.append(value)
                elif w * 0.2 < x < w * 0.8 and h * 0.2 < y < h * 0.8:
                    center.append(value)
        if len(border) < 20 or len(center) < 20:
            return False
        center_mean = sum(center) / len(center)
        center_var = sum((v - center_mean) ** 2 for v in center) / len(center)
        border_mean = sum(border) / len(border)
        # Blank interior + dark thin frame is a mask, not a useful image.
        return center_mean >= 248 and center_var ** 0.5 <= 3.5 and border_mean <= 55
    except Exception:
        return False


def find_repeated_lines(doc, strip_nums, min_frac=0.2, adjacent_pages=2):
    """Find running headers/footers, including labels repeated within a chapter.

    The original whole-book frequency threshold misses chapter-specific running
    footers (for example, "INTRODUCTION" on two consecutive pages).  Those
    labels are recognized by their repeated text and stable position at the
    same page edge on adjacent pages, while ordinary body text is left alone.
    """
    n = len(doc)
    counts = Counter()
    local_positions = defaultdict(list)

    for page_index, page in enumerate(doc):
        h, w = page.rect.height, page.rect.width
        seen = set()
        page_positions = set()
        for b in text_blocks(page):
            for ln in b["lines"]:
                t = line_text(ln)
                if not t or len(t) > 120 or not in_edge(ln, h):
                    continue
                x0, y0, x1, y1 = ln["bbox"]
                cy = (y0 + y1) / 2
                side = "top" if cy < h / 2 else "bottom"
                y_bucket = int(y0 / h * 25)
                x_bucket = round(x0 / max(w, 1) * 20)
                normalized = norm(t)
                seen.add((normalized, y_bucket))
                page_positions.add((normalized, side, y_bucket, x_bucket))
        counts.update(seen)
        for key in page_positions:
            local_positions[key].append(page_index)

    need = max(3, int(n * min_frac))
    junk = {key[0] for key, count in counts.items() if count >= need}

    # A page-section footer can appear on only two or three pages in a long
    # book, so also accept an exact edge label in a stable position on
    # consecutive pages. This catches repeated footer labels without removing
    # a phrase merely because it appears in different parts of the book.
    for key, page_indexes in local_positions.items():
        page_indexes = sorted(set(page_indexes))
        run = 1
        longest = 1
        for previous, current in zip(page_indexes, page_indexes[1:]):
            run = run + 1 if current == previous + 1 else 1
            longest = max(longest, run)
        if longest >= adjacent_pages:
            junk.add(key[0])

    if not strip_nums:
        junk -= {"#", "page #"}
    return junk


def detect_tables(page, drawings=None):
    """Find credible ruled tables using PyMuPDF's line-based table detector."""
    if not hasattr(page, "find_tables"):
        return []
    try:
        drawings = drawings if drawings is not None else page.get_drawings()
        if len(drawings) < 7:
            return []
        # Prefer strict line detection to avoid treating image boundaries as grids.
        candidates = list(page.find_tables(strategy="lines_strict").tables)
        if not candidates:
            candidates = list(page.find_tables(strategy="lines").tables)
        good = []
        for table in candidates:
            rows = table_rows(table, page)
            cells = [cell for row in rows for cell in row]
            nonempty = [cell for cell in cells if str(cell or "").strip()]
            useful = [cell for cell in nonempty if len(str(cell).strip()) > 1]
            density = len(nonempty) / max(1, len(cells))
            useful_density = len(useful) / max(1, len(cells))
            char_count = sum(len(str(cell).strip()) for cell in nonempty)
            if (table.row_count >= 2 and table.col_count >= 2
                    and density >= 0.22 and useful_density >= 0.16
                    and char_count >= 16):
                good.append(table)
        return good
    except Exception:
        return []


def table_rows(table, page=None):
    """Return cleaned rows from PyMuPDF without document-specific repairs."""
    try:
        raw = table.extract() or []
    except Exception:
        return []

    rows = []
    for row in raw:
        cleaned = [clean_xml(str(cell or "")).replace("\n", " ").strip()
                   for cell in (row or [])]
        rows.append(cleaned)

    # Keep the table rectangular while dropping columns that are empty everywhere.
    width = max((len(row) for row in rows), default=0)
    for row in rows:
        row.extend([""] * (width - len(row)))
    while width and all(not row[width - 1] for row in rows):
        for row in rows:
            row.pop()
        width -= 1
    return rows


def _overlapping_text_in_region(page, bbox):
    """Detect distinct text lines that geometrically overlap inside a layout region.

    This catches cases where PDF text extraction has interleaved a nearby caption
    with a table heading. It is geometry-based and does not depend on the book's
    wording or subject.
    """
    region = fitz.Rect(*bbox)
    lines = []
    try:
        blocks = text_blocks(page)
    except Exception:
        return False
    for block in blocks:
        for line in block.get("lines", []):
            text = line_text(line)
            if not text:
                continue
            rect = fitz.Rect(line.get("bbox", (0, 0, 0, 0)))
            if not region.intersects(rect):
                continue
            lines.append((text, rect))

    for i, (text_a, a) in enumerate(lines):
        for text_b, b in lines[i + 1:]:
            if text_a.strip() == text_b.strip():
                continue
            overlap_y = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
            overlap_x = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
            min_h = max(1.0, min(a.height, b.height))
            min_w = max(1.0, min(a.width, b.width))
            if overlap_y / min_h >= 0.30 and overlap_x / min_w >= 0.18:
                return True
    return False


def table_needs_image(table, page=None):
    """Return True when a table is too wide or its extracted text is unreliable."""
    try:
        col_count = int(getattr(table, "col_count", 0) or 0)
        rows = table_rows(table, page)
        row_count = len(rows)
    except Exception:
        return True
    if not rows or row_count < 2 or col_count < 2:
        return True

    # A very wide grid is generally more accurate as a rendered region on phones.
    if col_count >= 7:
        return True

    # Overlapping source lines indicate that extracted cells would be corrupted.
    if page is not None:
        try:
            if _overlapping_text_in_region(page, table.bbox):
                return True
        except Exception:
            pass

    # Reject severely sparse or structurally incomplete detections.
    cell_count = max(1, row_count * col_count)
    nonempty = sum(bool(str(cell or "").strip()) for row in rows for cell in row)
    if nonempty / cell_count < 0.18:
        return True
    if sum(len(str(cell or "").strip()) for row in rows for cell in row) < 12:
        return True
    return False


def html_table(rows):
    """Build a semantic HTML table that can reflow on narrow screens."""
    if not rows:
        return ""
    rows = [list(row) for row in rows]
    cols = max((len(row) for row in rows), default=0)
    if cols < 1:
        return ""
    for row in rows:
        row.extend([""] * (cols - len(row)))

    table_class = "pdf-table wide" if cols >= 4 else "pdf-table compact"
    out = [f'<div class="table-wrap"><table class="{table_class}">']
    start = 0

    # A single populated first row commonly represents a merged table caption.
    first_nonempty = [str(c or "").strip() for c in rows[0] if str(c or "").strip()]
    if len(first_nonempty) == 1 and cols > 1:
        out.append(f'<thead><tr class="table-title"><th colspan="{cols}">{escape(first_nonempty[0])}</th></tr>')
        start = 1
    else:
        out.append("<thead>")

    # Preserve a header row when present; otherwise use the first row as data.
    if start < len(rows):
        header = rows[start]
        populated = [str(c or "").strip() for c in header if str(c or "").strip()]
        if populated and (start == 0 or len(populated) >= 2):
            out.append("<tr>" + "".join(
                f'<th scope="col">{escape(str(c or ""))}</th>' for c in header
            ) + "</tr>")
            start += 1
    out.append("</thead><tbody>")

    for row in rows[start:]:
        if not any(str(c or "").strip() for c in row):
            continue
        out.append("<tr>" + "".join(
            f'<td>{escape(str(c or ""))}</td>' for c in row
        ) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def add_image_to_store(data, ext, store, *, compress, quality, max_w, kind="inline"):
    """Content-deduplicate an image and return its store key."""
    key = hashlib.sha256(data).hexdigest()
    info = store.get(key)
    if info is None:
        media = MEDIA.get(ext.lower())
        if not media:
            return None
        out_data, out_ext, out_media = data, ext.lower(), media
        if compress:
            small = shrink_image(data, quality, max_w)
            if small and len(small) < len(data):
                out_data, out_ext, out_media = small, "jpg", "image/jpeg"
        info = {
            "data": out_data,
            "media": out_media,
            "ext": out_ext,
            "count": 0,
            "kind": kind,
        }
        store[key] = info
    info["count"] += 1
    # If an item is used as a full-page image anywhere, never drop it as a
    # repeated logo in the later de-duplication pass.
    if kind == "page":
        info["kind"] = "page"
    return key


def render_page_image(page, store, *, compress, quality, max_w):
    """Render a complicated page as one image so artwork is not fragmented."""
    width = max(1.0, float(page.rect.width))
    scale = min(3.0, max(1.0, float(max_w) / width))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False,
                          colorspace=fitz.csRGB)
    if compress:
        data = pix.tobytes("jpeg", jpg_quality=int(quality))
        ext = "jpg"
    else:
        data = pix.tobytes("png")
        ext = "png"
    return add_image_to_store(data, ext, store, compress=False,
                              quality=quality, max_w=max_w, kind="page")


def page_text_summary(blocks, limit=1200, clip=None):
    lines = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            if clip is not None:
                cx = (ln["bbox"][0] + ln["bbox"][2]) / 2
                cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
                if not clip.contains(fitz.Point(cx, cy)):
                    continue
            t = line_text(ln)
            if t:
                lines.append(t)
    return clean_xml(" ".join(lines))[:limit].strip()


def graphic_region_bbox(page, drawings, blocks=None):
    """Find a compact vector illustration and its nearby labels/caption.

    Unlike a page-wide drawing-count threshold, this groups nearby drawing
    objects. It therefore catches small charts and diagrams made from only a
    handful of vector paths while ignoring recurring headers and footers.
    """
    page_rect = page.rect
    candidates = []
    # Ignore highlight bars behind text. Otherwise several highlighted lines
    # can be merged into a fake diagram region and rasterize nearby paragraphs.
    highlight_rects = _text_highlight_rects(page, drawings=drawings, blocks=blocks)
    for drawing in drawings:
        raw = drawing.get("rect")
        if raw is None:
            continue
        rect = fitz.Rect(raw)
        if any(rect == hr for hr in highlight_rects):
            continue
        if rect.is_empty:
            # A path may be a single horizontal or vertical line.
            rect = fitz.Rect(rect.x0 - 2, rect.y0 - 2, rect.x1 + 2, rect.y1 + 2)
        if rect.y1 <= 55 or rect.y0 >= page_rect.height - 45:
            continue
        if rect.width < 2 and rect.height < 2:
            continue
        candidates.append(rect)

    if len(candidates) < 4:
        return None

    # Merge spatially neighbouring drawings into separate illustration groups.
    groups = []
    for rect in sorted(candidates, key=lambda r: (r.y0, r.x0)):
        rect = fitz.Rect(rect)
        matches = []
        for gi, group in enumerate(groups):
            box = group["bbox"]
            gap_x = max(0.0, max(box.x0 - rect.x1, rect.x0 - box.x1))
            gap_y = max(0.0, max(box.y0 - rect.y1, rect.y0 - box.y1))
            if gap_x <= 48 and gap_y <= 48:
                matches.append(gi)
        if not matches:
            groups.append({"bbox": rect, "count": 1})
        else:
            first = matches[0]
            groups[first]["bbox"] |= rect
            groups[first]["count"] += 1
            for gi in reversed(matches[1:]):
                groups[first]["bbox"] |= groups[gi]["bbox"]
                groups[first]["count"] += groups[gi]["count"]
                groups.pop(gi)

    viable = []
    page_area = max(1.0, page_rect.width * page_rect.height)
    for group in groups:
        box = group["bbox"]
        ratio = (box.width * box.height) / page_area
        if (group["count"] < 4 or box.width < 30 or box.height < 22
                or ratio < 0.008 or ratio > 0.65):
            continue
        viable.append(group)
    if not viable:
        return None

    # Prefer the group with the strongest compact footprint.
    group = max(viable, key=lambda g: g["bbox"].width * g["bbox"].height)
    art = fitz.Rect(group["bbox"])

    # Pull in nearby short labels and a title/caption aligned with the figure.
    if blocks is not None:
        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                text = line_text(line)
                if not text or len(text) > 160 or in_edge(line, page_rect.height):
                    continue
                r = fitz.Rect(line.get("bbox", (0, 0, 0, 0)))
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                close_horizontally = art.x0 - 95 <= cx <= art.x1 + 95
                close_vertically = (r.y1 >= art.y0 - 60 and r.y0 <= art.y1 + 40)
                if close_horizontally and close_vertically:
                    art |= r

    art.x0 = max(page_rect.x0, art.x0 - 5)
    art.y0 = max(page_rect.y0, art.y0 - 5)
    art.x1 = min(page_rect.x1, art.x1 + 5)
    art.y1 = min(page_rect.y1, art.y1 + 5)
    ratio = (art.width * art.height) / page_area
    if ratio > 0.72 or art.height < 35:
        return None
    return art


def curved_text_art_bbox(page, blocks, drawings, *, angle_threshold=8.0,
                         min_glyphs=8):
    """Find vector artwork whose curved labels PyMuPDF splits into glyph lines.

    Some PDFs draw words along circular paths.  PyMuPDF then reports each
    rotated letter as a separate text block/line.  Reflowing those fragments
    produces unreadable strings (and the coloured vector sectors can be
    mistaken for shaded callout boxes).  When a sufficiently large, compact
    collection of short, rotated, bold labels sits over multiple filled vector
    shapes, preserve that compact region as one image instead.

    The detector is intentionally conservative: ordinary rotated paragraphs,
    vertical page labels, and isolated symbols are not enough to trigger it.
    """
    glyphs = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            label = re.sub(r"[^A-Za-z0-9]", "", line_text(line))
            if not label or len(label) > 2 or not line_is_bold(line):
                continue
            if line_size(line) < 8:
                continue
            direction = line.get("dir", (1.0, 0.0))
            try:
                dx, dy = float(direction[0]), float(direction[1])
            except (TypeError, ValueError, IndexError):
                continue
            angle = math.degrees(math.atan2(dy, dx))
            # Treat text directions modulo 180 degrees; 0 means horizontal.
            deviation = abs((angle + 90.0) % 180.0 - 90.0)
            if deviation < angle_threshold:
                continue
            rect = fitz.Rect(line.get("bbox", (0, 0, 0, 0)))
            if rect.is_empty or in_edge(line, page.rect.height):
                continue
            glyphs.append(rect)

    if len(glyphs) < min_glyphs:
        return None

    # Curved labels may be separated into multiple spatial clusters by the
    # deliberate gaps between words/segments (as in a three-part cycle
    # diagram).  Use the combined compact glyph footprint; the associated
    # vector shapes below provide the second signal that these fragments form
    # one illustration rather than unrelated rotated text.
    text_bounds = fitz.Rect(
        min(r.x0 for r in glyphs), min(r.y0 for r in glyphs),
        max(r.x1 for r in glyphs), max(r.y1 for r in glyphs),
    )
    if text_bounds.width < 55 or text_bounds.height < 55:
        return None

    # Include the coloured/vector shapes behind the labels.  Their centres
    # should sit near the detected curved-text cluster, while top/bottom page
    # furniture is explicitly excluded.
    nearby = fitz.Rect(text_bounds)
    nearby.x0 -= 55
    nearby.y0 -= 55
    nearby.x1 += 55
    nearby.y1 += 55
    art_drawings = []
    filled_drawings = []
    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if raw_rect is None:
            continue
        rect = fitz.Rect(raw_rect)
        if (rect.y1 <= 55 or rect.y0 >= page.rect.height - 45
                or rect.width < 15 or rect.height < 15):
            continue
        center = fitz.Point((rect.x0 + rect.x1) / 2,
                            (rect.y0 + rect.y1) / 2)
        if nearby.contains(center):
            art_drawings.append(rect)
            if drawing.get("fill") is not None:
                filled_drawings.append(rect)

    # At least two filled shapes help distinguish actual vector artwork from
    # ordinary rotated labels in the page margin.
    if len(filled_drawings) < 2:
        return None

    all_rects = glyphs + art_drawings
    # Keep the crop clear of the running blue page header immediately above
    # some diagrams while retaining a small safety margin around the artwork.
    pad = 4.0
    region = fitz.Rect(
        max(page.rect.x0, min(r.x0 for r in all_rects) - pad),
        max(page.rect.y0, min(r.y0 for r in all_rects) - pad),
        min(page.rect.x1, max(r.x1 for r in all_rects) + pad),
        min(page.rect.y1, max(r.y1 for r in all_rects) + pad),
    )
    page_area = max(1.0, page.rect.width * page.rect.height)
    ratio = (region.width * region.height) / page_area
    if (region.width < page.rect.width * 0.15
            or region.height < page.rect.height * 0.08
            or ratio < 0.015 or ratio > 0.70):
        return None
    return region


def render_region_image(page, region, store, *, compress, quality, max_w):
    """Render only a diagram/table region, leaving surrounding prose reflowable."""
    width = max(1.0, float(region.width))
    scale = min(3.0, max(1.0, float(max_w) / width))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=region,
                          alpha=False, colorspace=fitz.csRGB)
    if compress:
        data, ext = pix.tobytes("jpeg", jpg_quality=int(quality)), "jpg"
    else:
        data, ext = pix.tobytes("png"), "png"
    return add_image_to_store(data, ext, store, compress=False,
                              quality=quality, max_w=max_w, kind="page")


TOC_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}[A-Za-z]?\s*$")
TOC_HEADING_RE = re.compile(r"^\s*(?:table\s+of\s+)?contents\s*$", re.I)
TOC_ENTRY_RE = re.compile(
    r"^(.*?)\s*(?:\.{2,}|…{2,}|·{2,}|•{2,}|_{2,}|\s{3,})\s*(\d{1,4}[A-Za-z]?)\s*$"
)


def _toc_line_records(blocks, page_height):
    records = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = line_text(line)
            if not text:
                continue
            x0, y0, x1, y1 = map(float, line.get("bbox", (0, 0, 0, 0)))
            # Ignore running headers and printed page furniture.
            if y0 < page_height * 0.035 or y1 > page_height * 0.97:
                continue
            records.append({"text": re.sub(r"\s+", " ", text).strip(),
                            "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return sorted(records, key=lambda r: (round(r["y0"], 1), r["x0"]))


def parse_contents_entries(blocks, page_width, page_height, base_indent=None):
    """Parse a printed contents page into reflowable title/page entries.

    This works from the visual text geometry and dotted-leader pattern rather
    than relying on PDF bookmark metadata or one book's exact wording.
    Wrapped titles are joined to the following line that contains the page
    number. Indentation becomes a shallow hierarchy in the EPUB.
    """
    records = _toc_line_records(blocks, page_height)
    if not records:
        return []

    heading = any(TOC_HEADING_RE.fullmatch(r["text"]) and
                  r["y0"] < page_height * 0.18 for r in records)
    matches = [r for r in records if TOC_ENTRY_RE.match(r["text"])]
    # The first contents page has an explicit heading; continuation pages are
    # recognized by many dotted-leader/page-number rows on the same page.
    if not (heading and len(matches) >= 3) and len(matches) < 8:
        return []

    # The left edge represents nesting (typically 0, 1, or 2 indents).
    xs = sorted(r["x0"] for r in records if TOC_ENTRY_RE.match(r["text"]))
    min_x = min(xs) if xs else min(r["x0"] for r in records)
    # Use the document's recurring body margin when available. Continuation
    # pages often contain only indented TOC entries, so their own minimum x
    # would incorrectly reset the hierarchy to level zero on every page.
    base_x = float(base_indent) if base_indent is not None and base_indent <= min_x + 3 else min_x
    entries = []
    pending = ""
    pending_x = base_x
    for record in records:
        text = record["text"]
        if TOC_HEADING_RE.fullmatch(text):
            continue
        match = TOC_ENTRY_RE.match(text)
        if match:
            title = match.group(1).strip(" .…·•_")
            page_no = match.group(2)
            if pending:
                title = (pending + " " + title).strip()
                x_for_level = pending_x
                pending = ""
            else:
                x_for_level = record["x0"]
            if not title:
                continue
            # Infer indent spacing from the distinct left positions, avoiding
            # hard-coded page dimensions or a fixed number of TOC levels.
            deltas = sorted(set(round(x - base_x, 1) for x in xs))
            positive = [v for v in deltas if v > 3]
            step = min(positive) if positive else 18.0
            level = max(0, min(4, int(round((x_for_level - base_x) / step))))
            entries.append((level, title, page_no))
        else:
            # A short, unnumbered line on a contents page is usually the
            # continuation of a long entry title, not a standalone paragraph.
            if len(text) > 1:
                if pending:
                    pending += " " + text
                else:
                    pending, pending_x = text, record["x0"]
    return entries


def looks_like_contents_page(blocks, page_width, page_height):
    """Detect contents pages including rows whose leaders and page number
    are extracted together as one span or one complete text line.
    """
    return bool(parse_contents_entries(blocks, page_width, page_height))


def should_rasterize_page(page, blocks, tables, drawings):
    """Return True only when separating the page into regions is impractical."""
    text_chars = sum(len(line_text(ln)) for b in blocks if b.get("type") == 0
                     for ln in b.get("lines", []))
    image_blocks = [b for b in blocks if b.get("type") == 1
                    and b.get("width", 0) >= 40 and b.get("height", 0) >= 20
                    and len(b.get("image", b"")) > 100]
    page_area = max(1.0, page.rect.width * page.rect.height)
    max_img_ratio = 0.0
    try:
        for info in page.get_image_info():
            x0, y0, x1, y1 = info.get("bbox", (0, 0, 0, 0))
            x0 = max(page.rect.x0, x0)
            y0 = max(page.rect.y0, y0)
            x1 = min(page.rect.x1, x1)
            y1 = min(page.rect.y1, y1)
            if x1 > x0 and y1 > y0:
                max_img_ratio = max(max_img_ratio, ((x1 - x0) * (y1 - y0)) / page_area)
    except Exception:
        pass

    # Preserve printed contents pages as page images. Reflowing their dotted
    # leaders and page-number columns as normal paragraphs breaks the layout.
    if looks_like_contents_page(blocks, page.rect.width, page.rect.height):
        return True
    if max_img_ratio >= 0.62 and text_chars < 2500:
        return True

    # If vector art forms a compact region, crop just that region instead of
    # sacrificing all the surrounding text to a full-page image.
    region = graphic_region_bbox(page, drawings, blocks)
    if region is not None:
        return False

    if len(image_blocks) >= 8 and text_chars < 2500:
        return True
    if len(drawings) >= 60 and text_chars < 1500:
        return True
    return False


def pages_to_items(doc, start, end, body, margin, right, indent_style, store,
                   use_images, strip_nums, junk, extra, compress, quality,
                   max_w, sort_blocks, preserve_layout=True, progress=None):
    """Return ordered (kind, content) items for pages [start, end).

    Added in this revision:
      * ruled tables become native HTML tables;
      * artwork-heavy pages become a single page image;
      * mask/clip-path fragments are filtered out;
      * compact vector diagrams and their labels are preserved as artwork;
      * unreliable tables are preserved as local images without rasterizing
        the surrounding prose;
      * line-shaped PDF text highlights remain decorations, not fake boxes
        or diagram regions.
    """
    items = []
    indent_min = body * 0.7
    box_state = None
    body_full = False
    head_block = None
    in_references = False

    for pno in range(start, end):
        page = doc[pno]
        h = page.rect.height
        try:
            blocks = page.get_text("dict", sort=False)["blocks"]
        except Exception:
            blocks = []
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        tables = detect_tables(page, drawings) if preserve_layout else []
        # Printed contents pages are rebuilt as reflowable title/page rows.
        # This preserves page-number alignment without relying on a raster
        # screenshot, and works when dotted leaders live in the same text span.
        contents_entries = parse_contents_entries(
            blocks, page.rect.width, page.rect.height, base_indent=margin
        )
        if contents_entries:
            if items and items[-1][0] == "contents":
                items[-1][1].extend(contents_entries)
            else:
                items.append(("contents", list(contents_entries)))
            box_state, body_full, head_block = None, False, None
            continue
        graphic_region = None
        rendered_graphic_region = None
        curved_art_region = None

        if preserve_layout and use_images and should_rasterize_page(page, blocks, tables, drawings):
            key = render_page_image(page, store, compress=compress,
                                    quality=quality, max_w=max_w)
            if key:
                alt = page_text_summary(blocks)
                items.append(("pageimg", (key, alt or f"Original PDF page {pno + 1}")))
            box_state, body_full, head_block = None, False, None
            continue

        if preserve_layout and use_images and not tables:
            # Prefer a precise crop for diagrams whose curved labels are
            # extracted as individual rotated glyphs; otherwise use the
            # existing general vector-art region detector.
            curved_art_region = curved_text_art_bbox(page, blocks, drawings)
            graphic_region = curved_art_region
            if graphic_region is None:
                graphic_region = graphic_region_bbox(page, drawings, blocks)

        rects = shaded_rects(page, drawings)
        events = []
        event_no = 0
        table_rects = []

        if graphic_region is not None:
            key = render_region_image(page, graphic_region, store,
                                      compress=compress, quality=quality, max_w=max_w)
            if key:
                rendered_graphic_region = graphic_region
                if curved_art_region is not None:
                    alt = f"Diagram with curved labels from PDF page {pno + 1}"
                else:
                    alt = page_text_summary(blocks, limit=600, clip=graphic_region)
                # In PDF block-order mode, place the crop near the first block
                # at its vertical position instead of forcing it to the top.
                region_block = next(
                    (bi for bi, block in enumerate(blocks)
                     if block.get("bbox", (0, 0, 0, 0))[3] >= graphic_region.y0),
                    len(blocks),
                )
                sequence = region_block * 10000 - 1
                events.append((graphic_region.y0, graphic_region.x0, sequence,
                               "regionimg", (key, alt or f"Diagram from PDF page {pno + 1}")))

        # Tables are handled independently: trustworthy grids become HTML;
        # damaged/very wide grids become local images so surrounding prose stays reflowable.
        table_entries = []
        raster_table_regions = []
        for table in tables:
            try:
                bbox = fitz.Rect(*table.bbox)
                table_rects.append(tuple(bbox))
                if use_images and table_needs_image(table, page):
                    crop = fitz.Rect(bbox)
                    crop.x0 = max(page.rect.x0, crop.x0 - 6)
                    crop.y0 = max(page.rect.y0, crop.y0 - 6)
                    crop.x1 = min(page.rect.x1, crop.x1 + 6)
                    crop.y1 = min(page.rect.y1, crop.y1 + 6)
                    key = render_region_image(page, crop, store,
                                              compress=compress, quality=quality,
                                              max_w=max_w)
                    if key:
                        alt = f"Table or complex layout from PDF page {pno + 1}"
                        events.append((crop.y0, crop.x0, -1, "regionimg", (key, alt)))
                        raster_table_regions.append(crop)
                        continue
                    # If rendering fails, keep extracted text rather than
                    # silently dropping the table from the EPUB.

                rows = table_rows(table, page)
                html = html_table(rows)
                if html:
                    table_entries.append((bbox.y0, bbox.x0, html))
            except Exception:
                continue

        for table_y, table_x, html in sorted(table_entries, key=lambda x: (x[0], x[1])):
            events.append((table_y, table_x, -1, "table", html))

        for bi, block in enumerate(blocks):
            if block.get("type") == 1:
                bw, bh = block.get("width", 0), block.get("height", 0)
                data = block.get("image", b"")
                if not data or bw <= 0 or bh <= 0:
                    continue
                if not use_images:
                    continue
                x0, y0, x1, y1 = block.get("bbox", (0, 0, 0, 0))
                if any(x0 < tx1 and x1 > tx0 and y0 < ty1 and y1 > ty0
                       for tx0, ty0, tx1, ty1 in table_rects):
                    continue
                if rendered_graphic_region is not None:
                    cx_img, cy_img = (x0 + x1) / 2, (y0 + y1) / 2
                    if rendered_graphic_region.contains(fitz.Point(cx_img, cy_img)):
                        continue

                # Only short, wide image blocks are treated as scene-break ornaments.
                if bh <= 24 and bw >= 60 and bw / max(bh, 1) >= 3:
                    events.append((y0, x0, bi * 10000, "sep", None))
                    continue
                if bw < 60 or bh < 60:
                    continue
                if block.get("ext", "png").lower() not in MEDIA:
                    continue
                if looks_like_mask_frame(data):
                    continue
                key = add_image_to_store(data, block.get("ext", "png").lower(),
                                         store, compress=compress,
                                         quality=quality, max_w=max_w)
                if key:
                    events.append((y0, x0, bi * 10000, "img", key))
                continue

            if block.get("type") != 0:
                continue
            for li, ln in enumerate(block.get("lines", [])):
                x0, y0 = ln["bbox"][0], ln["bbox"][1]
                # Ignore lines that are part of a detected table.
                cx = (ln["bbox"][0] + ln["bbox"][2]) / 2
                cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
                if any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1
                       for tx0, ty0, tx1, ty1 in table_rects):
                    continue
                if any(region.contains(fitz.Point(cx, cy)) for region in raster_table_regions):
                    continue
                if rendered_graphic_region is not None and rendered_graphic_region.contains(fitz.Point(cx, cy)):
                    continue
                events.append((y0, x0, bi * 10000 + li + 1, "line", (bi, li, ln)))

        if sort_blocks:
            events.sort(key=lambda ev: (ev[0], ev[1], ev[2]))
        else:
            # Preserve PDF block sequence when requested; tables are inserted
            # at an approximate position based on their vertical coordinate.
            events.sort(key=lambda ev: (ev[2], ev[0], ev[1]))

        seen_blocks = set()
        bullet_state = None
        for _, _, _, etype, payload in events:
            if etype == "table":
                items.append(("table", payload))
                box_state, body_full, head_block = None, False, None
                bullet_state = None
                continue
            if etype == "regionimg":
                items.append(("regionimg", payload))
                box_state, body_full, head_block = None, False, None
                bullet_state = None
                continue
            if etype == "sep":
                if not (items and items[-1][0] == "sep"):
                    items.append(("sep", None))
                box_state, body_full = None, False
                bullet_state = None
                continue
            if etype == "img":
                items.append(("img", payload))
                box_state, body_full = None, False
                bullet_state = None
                continue
            if etype != "line":
                continue

            bi, li, ln = payload
            t = line_text(ln)
            if not t:
                continue
            # Ignore isolated brace artifacts that are not recognized bullets.
            if t in ("}", "}}") and not line_is_bullet(ln):
                continue
            if in_edge(ln, h) and norm(t) in junk:
                continue
            if strip_nums and PAGE_NUM.fullmatch(t):
                continue
            if any(term in t.lower() for term in extra):
                continue
            first = bi not in seen_blocks
            seen_blocks.add(bi)

            html = line_html(ln)
            x0, x1 = ln["bbox"][0], ln["bbox"][2]
            rid, r = rect_for(ln, rects)

            # ---- shaded box (system window) ----
            if r is not None:
                bullet_state = None
                key = (pno, rid)
                same = (box_state is not None and items
                        and items[-1][0] == "box"
                        and (box_state["key"] == key
                             or (box_state["key"][0] == pno - 1
                                 and box_state["bottom"] >= h * 0.85
                                 and r.y0 <= h * 0.12)))
                current_bbox = tuple(float(v) for v in ln["bbox"])
                if same:
                    paras = items[-1][1]
                    prev_bbox = box_state.get("last_line_bbox")
                    if prev_bbox:
                        prev_height = max(1.0, prev_bbox[3] - prev_bbox[1])
                        cur_height = max(1.0, current_bbox[3] - current_bbox[1])
                        vertical_gap = current_bbox[1] - prev_bbox[3]
                        prev_center = (prev_bbox[1] + prev_bbox[3]) / 2
                        cur_center = (current_bbox[1] + current_bbox[3]) / 2
                        same_baseline = abs(cur_center - prev_center) <= max(2.5, 0.18 * max(prev_height, cur_height))
                        indent_change = abs(current_bbox[0] - prev_bbox[0]) > max(10.0, body * 0.8)
                        prev_text = box_state.get("last_line_text", "")
                        current_starts_bold = _line_starts_bold(ln)
                        # A bold label aligned on the same baseline as its
                        # value belongs on that row (e.g. "Volume: 10 sets").
                        label_value_pair = (
                            same_baseline and prev_text.rstrip().endswith(":")
                            and current_bbox[0] > prev_bbox[0] + max(12.0, body * 0.8)
                        )
                        # A value column may wrap onto the next baseline with
                        # a larger left offset (for example, the final words
                        # of a label/value row). Keep that continuation with
                        # the previous row when it follows immediately.
                        label_column_wrap = (
                            not same_baseline and ":" in prev_text
                            and current_bbox[0] > prev_bbox[0] + max(12.0, body * 0.8)
                            and -1.0 <= vertical_gap <= max(6.0, 0.68 * max(prev_height, cur_height))
                            and not current_starts_bold
                        )
                        # Bold lead-ins on a later baseline generally begin a
                        # new item/paragraph inside a callout rather than
                        # continuing the previous wrapped line.
                        new_bold_item = current_starts_bold and not same_baseline
                        close_wrapped_line = (
                            not indent_change and
                            -1.0 <= vertical_gap <= max(6.0, 0.68 * max(prev_height, cur_height))
                        )
                        cont = bool(paras) and (label_value_pair or label_column_wrap or
                                                 (close_wrapped_line and not new_bold_item))
                    else:
                        cont = False
                else:
                    paras = []
                    items.append(("box", paras))
                    cont = False
                if cont:
                    paras[-1] = join_lines(paras[-1], html)
                else:
                    paras.append(html)
                box_state = {"key": key, "bottom": r.y1,
                             "last_line_bbox": current_bbox,
                             "last_line_text": plain(html)}
                body_full = False
                continue
            box_state = None

            # ---- semantic bullet lists ----
            if line_is_bullet(ln):
                items.append(("bullet", html))
                y0_line, y1_line = float(ln["bbox"][1]), float(ln["bbox"][3])
                bullet_state = {
                    "page": pno,
                    "anchor": bullet_text_anchor(ln),
                    "bottom": y1_line,
                    "height": max(1.0, y1_line - y0_line),
                    "open": not bullet_sentence_finished(html),
                }
                body_full = False
                continue
            if not first and items and items[-1][0] == "bullet":
                items[-1] = ("bullet", join_lines(items[-1][1], html))
                if bullet_state:
                    bullet_state["bottom"] = float(ln["bbox"][3])
                    bullet_state["open"] = not bullet_sentence_finished(html)
                body_full = False
                continue
            if (first and items and items[-1][0] == "bullet"
                    and is_cross_block_bullet_continuation(ln, bullet_state, pno, body)):
                items[-1] = ("bullet", join_lines(items[-1][1], html))
                bullet_state["bottom"] = float(ln["bbox"][3])
                bullet_state["open"] = not bullet_sentence_finished(html)
                body_full = False
                continue
            bullet_state = None

            # ---- monospace (forum comments, chat) ----
            font = line_font(ln)
            if any(m in font for m in MONO_HINT):
                if items and items[-1][0] == "post" and x0 > margin + 6:
                    items[-1] = ("post", join_lines(items[-1][1], html))
                else:
                    items.append(("post", html))
                body_full = False
                continue

            # ---- headings ----
            size = line_size(ln)
            kind = None
            if size >= body * 1.6 and len(t) < 150:
                kind = "h1"
            elif (size >= body * 1.25 and len(t) < 150) or (
                    line_is_bold(ln) and size >= body * 1.10 and len(t) < 150):
                kind = "h2"
            if kind:
                heading_text = plain(html).strip()
                if items and items[-1][0] == kind and head_block == (pno, bi):
                    items[-1] = (kind, items[-1][1] + " " + heading_text)
                else:
                    items.append((kind, heading_text))
                # Reference lists use a hanging indent: wrapped lines are
                # indented, but they still belong to the preceding numbered
                # citation. Keep this mode until the next heading.
                in_references = bool(REFERENCE_HEADING.match(heading_text))
                head_block = (pno, bi)
                body_full = False
                continue

            # ---- body paragraph ----
            indented = indent_style and x0 > margin + indent_min
            prev = items[-1] if items else None
            join = False
            if prev is not None and prev[0] == "p":
                pt = plain(prev[1])
                if in_references:
                    # A numbered citation starts a new paragraph; all other
                    # lines in this section are wrapped continuation lines,
                    # including lines that begin with a hanging indent.
                    join = not bool(REFERENCE_START.match(plain(html)))
                elif indent_style:
                    if indented:
                        join = False
                    elif not first:
                        join = True
                    else:
                        join = (not pt.endswith(TERMINAL)) or body_full
                else:
                    join = (not first) or (t[:1].islower() and not pt.endswith(TERMINAL))
            if join:
                items[-1] = ("p", join_lines(prev[1], html))
            else:
                items.append(("p", html))
            body_full = bool(right) and x1 >= right - 6

        if progress:
            done = (pno - start + 1) / max(1, end - start)
            progress.progress(min(0.88, 0.88 * done),
                              text=f"Reading PDF page {pno + 1}/{len(doc)}")

    return merge_numbered_paragraphs(items)


def merge_numbered_paragraphs(items):
    """Join fragmented, sequential numbered-list paragraphs into list entries.

    PDF extraction often places a list marker in its own text block and splits
    the following sentence across several blocks. Reconnect only runs with at
    least two sequential markers; isolated numbered prose remains unchanged.
    A completed item is not allowed to absorb the next independent paragraph.
    """
    def marker(item):
        if not item or item[0] != "p":
            return None
        value = plain(item[1]).strip()
        match = re.match(r"^(\d{1,2})[.)](?:\s+|$)", value)
        if not match:
            return None
        number = int(match.group(1))
        body = re.sub(r"^\s*\d{1,2}[.)]\s*", "", item[1], count=1)
        return number, body

    result = []
    i = 0
    while i < len(items):
        first = marker(items[i])
        if first is None:
            result.append(items[i])
            i += 1
            continue

        entries = []
        cursor = i
        expected = first[0]
        while cursor < len(items):
            current = marker(items[cursor])
            if current is None or current[0] != expected:
                break
            number, body = current
            cursor += 1
            while cursor < len(items) and items[cursor][0] == "p":
                following = marker(items[cursor])
                if following is not None:
                    break
                # Do not absorb the next independent paragraph into the list
                # item just because it follows immediately in PDF block order.
                # Wrapped continuations normally follow an incomplete line or
                # begin with a lowercase character. A completed sentence
                # followed by a new uppercase paragraph is a paragraph break.
                current_text = plain(body).rstrip()
                next_text = plain(items[cursor][1]).lstrip()
                if (current_text.endswith(tuple('.!?…'))
                        and next_text[:1].isupper()):
                    break
                body = join_lines(body, items[cursor][1]) if body else items[cursor][1]
                cursor += 1
            entries.append((number, body.strip()))
            expected += 1
            if cursor >= len(items):
                break
            next_marker = marker(items[cursor])
            if next_marker is None or next_marker[0] != expected:
                break

        if len(entries) >= 2:
            for number, body in entries:
                result.append(("numbered", f"{number}. {body}".strip()))
            i = cursor
        else:
            result.append(items[i])
            i += 1

    return result


def item_len(item):
    kind, val = item
    if kind in ("img", "sep"):
        return 0
    if kind in ("pageimg", "regionimg"):
        return len(val[1])
    if kind == "box":
        return sum(len(plain(v)) for v in val)
    if kind == "table":
        return len(re.sub(r"<[^>]+>", " ", val))
    if kind == "contents":
        return sum(len(title) + len(str(page_no)) for _level, title, page_no in val)
    return len(plain(val))


def items_to_html(items, img_name):
    """img_name(key) -> EPUB image filename, or None to drop that image."""
    out = []
    for kind, val in items:
        if kind == "img":
            name = img_name(val)
            if name:
                out.append(f'<p style="text-align:center"><img src="{name}" alt=""/></p>')
        elif kind in ("pageimg", "regionimg"):
            key, alt = val
            name = img_name(key)
            if name:
                out.append(f'<figure class="page-art"><img src="{name}" alt="{escape(alt[:800])}"/></figure>')
        elif kind == "sep":
            out.append('<p class="sep">* * *</p>')
        elif kind == "contents":
            rows = []
            for level, title, page_no in val:
                rows.append(
                    f'<p class="toc-level-{int(level)}"><span class="toc-page">{escape(str(page_no))}</span>'
                    f'<span class="toc-title">{escape(str(title))}</span></p>'
                )
            if rows:
                out.append('<div class="printed-toc">' + "\n".join(rows) + '</div>')
        elif kind == "box":
            rows = "".join(f"<p>{fmt(v)}</p>" for v in val if plain(v).strip())
            if rows:
                out.append(f'<div class="box">{rows}</div>')
        elif kind == "post":
            out.append(f'<p class="post">{fmt(val)}</p>')
        elif kind == "bullet":
            out.append(f'<p class="bullet">• {fmt(val)}</p>')
        elif kind == "numbered":
            out.append(f'<p class="numbered">{fmt(val)}</p>')
        elif kind == "table":
            out.append(val)
        elif kind in ("h1", "h2"):
            out.append(f"<{kind}>{escape(plain(val))}</{kind}>")
        else:
            out.append(f"<p>{fmt(val)}</p>")
    return "\n".join(out) or "<p></p>"


def plan_chapters(doc, use_toc, pages_per_chapter):
    n = len(doc)
    if use_toc:
        toc = [t for t in doc.get_toc() if t[0] == 1 and 1 <= t[2] <= n]
        toc.sort(key=lambda t: t[2])
        if len(toc) >= 2:
            starts = []
            for t in toc:
                title, s = clean_xml(t[1]).strip() or "Untitled", t[2] - 1
                if re.fullmatch(r"(?:toc|contents|table of contents)", title, re.I):
                    title = "Contents"
                if starts and starts[-1][1] == s:
                    starts[-1] = (starts[-1][0] + " / " + title, s)
                else:
                    starts.append((title, s))
            if starts[0][1] > 0:
                starts.insert(0, ("Front matter", 0))
            plan = []
            for i, (title, s) in enumerate(starts):
                e = starts[i + 1][1] if i + 1 < len(starts) else n
                if e > s:
                    plan.append((title, s, e))
            if plan:
                return plan, True
    plan = []
    for k, s in enumerate(range(0, n, pages_per_chapter), 1):
        plan.append((f"Part {k}", s, min(s + pages_per_chapter, n)))
    return plan, False


def parse_terms(s):
    return [x.strip().lower() for x in (s or "").split(",") if x.strip()]


def guess_cover_title(doc, fallback):
    """Use large first-page text as a friendlier default when PDF metadata is blank."""
    try:
        page = doc[0]
        blocks = page.get_text("dict", flags=TEXT_ONLY)["blocks"]
        candidates = []
        max_size = 0.0
        for b in blocks:
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                t = line_text(ln)
                if not t:
                    continue
                size = line_size(ln)
                max_size = max(max_size, size)
                candidates.append((ln["bbox"][1], size, t))
        chosen = [t for _, size, t in sorted(candidates)
                  if max_size and size >= max_size * 0.42 and len(t) > 2]
        if chosen:
            value = " ".join(chosen)
            value = re.sub(r"\s+", " ", value).strip(" -–—")
            if len(value) > 6:
                return value.title()
    except Exception:
        pass
    return fallback


def convert(pdf_bytes, title, author, language, use_toc, pages_per_chapter,
            use_images, make_cover, strip_nums, auto_junk, extra_terms,
            skip_terms, compress=False, quality=70, max_w=1200,
            sort_blocks=True, preserve_layout=True, progress=None):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password protected.")
        return _convert(doc, title, author, language, use_toc,
                        pages_per_chapter, use_images, make_cover, strip_nums,
                        auto_junk, extra_terms, skip_terms, compress, quality,
                        max_w, sort_blocks, preserve_layout, progress)
    finally:
        doc.close()


def _convert(doc, title, author, language, use_toc, pages_per_chapter,
             use_images, make_cover, strip_nums, auto_junk, extra_terms,
             skip_terms, compress, quality, max_w, sort_blocks,
             preserve_layout, progress):
    if epub is None:
        raise RuntimeError(
            "No EPUB writer is available. Install EbookLib with: pip install EbookLib, "
            "or place a compatible simple_epub.py beside this script."
        )
    lang = (language or "en").strip() or "en"
    body, margin, right, indent_style = layout_info(doc)
    junk = find_repeated_lines(doc, strip_nums) if auto_junk else set()
    extra = parse_terms(extra_terms)
    skip = parse_terms(skip_terms)
    plan, from_toc = plan_chapters(doc, use_toc, pages_per_chapter)

    skipped = [p[0] for p in plan if any(t in p[0].lower() for t in skip)]
    plan = [p for p in plan if not any(t in p[0].lower() for t in skip)]
    if not plan:
        raise ValueError("No chapters remain. Change the chapter-skip terms or chapter settings.")

    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(clean_xml(title) or "Untitled")
    book.set_language(lang)
    if author:
        for name in re.split(r"\s*;\s*", clean_xml(author)):
            if name.strip():
                book.add_author(name.strip())

    if make_cover and len(doc):
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        if compress:
            book.set_cover("cover.jpg", pix.tobytes("jpeg", jpg_quality=int(quality)))
        else:
            book.set_cover("cover.png", pix.tobytes("png"))
        # The cover is already represented by cover.jpg/png; remove page 1 from
        # the body only when doing so will not erase the book's only chapter.
        first_title, first_s, first_e = plan[0]
        if first_s == 0 and first_e > 1:
            plan = [(first_title, 1, first_e)] + plan[1:]

    if not plan:
        raise ValueError("The PDF contains only a cover page after applying the selected options.")

    # Pass 1: extract content for every chapter.
    store, built, total_chars = {}, [], 0
    table_count = 0
    raster_pages = 0
    for i, (ctitle, s, e) in enumerate(plan, 1):
        before = len(store)
        items = pages_to_items(doc, s, e, body, margin, right, indent_style,
                               store, use_images, strip_nums, junk, extra,
                               compress, quality, max_w, sort_blocks,
                               preserve_layout, progress)
        total_chars += sum(item_len(it) for it in items)
        table_count += sum(it[1].count("<table") for it in items if it[0] == "table")
        raster_pages += sum(1 for it in items if it[0] in ("pageimg", "regionimg"))
        built.append((ctitle, items))
        if progress:
            progress.progress(0.88 + 0.02 * i / len(plan),
                              text=f"Prepared chapter {i}/{len(plan)}")

    # Repeated inline assets are usually logos or watermarks. Never remove
    # page-art images, which are deliberately generated per page.
    need = max(4, int(len(doc) * 0.2))
    bad_imgs = {k for k, v in store.items()
                if v.get("kind") != "page" and v["count"] >= need}
    images, names = [], {}

    def img_name(key):
        if key in bad_imgs:
            return None
        if key not in names:
            info = store[key]
            names[key] = f"images/img_{len(names) + 1}.{info['ext']}"
            images.append((names[key], info["data"], info["media"]))
        return names[key]

    # Pass 2: create XHTML chapters and styles.
    css = epub.EpubItem(uid="style", file_name="style/style.css",
                        media_type="text/css", content=CSS)
    book.add_item(css)
    chapters = []
    for i, (ctitle, items) in enumerate(built, 1):
        first_text = ""
        if items:
            first_kind, first_val = items[0]
            if first_kind in ("pageimg", "regionimg"):
                first_text = first_val[1].strip().lower()
            elif isinstance(first_val, str):
                first_text = plain(first_val).strip().lower()
        normalize_title = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())
        title_in_first = (normalize_title(ctitle) in normalize_title(first_text)
                          if first_text else False)
        head = ""
        if from_toc and not title_in_first:
            head = f"<h1>{escape(ctitle)}</h1>\n"
        ch = epub.EpubHtml(title=ctitle, file_name=f"chap_{i:03d}.xhtml",
                           lang=lang)
        ch.content = head + items_to_html(items, img_name)
        ch.add_link(href="style/style.css", rel="stylesheet", type="text/css")
        book.add_item(ch)
        chapters.append(ch)

    for name, data, media in images:
        book.add_item(epub.EpubItem(uid=name.replace("/", "_"), file_name=name,
                                    media_type=media, content=data))

    book.toc = tuple(chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + chapters

    if progress:
        progress.progress(0.95, text="Packaging EPUB...")
    buf = io.BytesIO()
    epub.write_epub(buf, book)
    stats = {
        "pages": len(doc),
        "chapters": len(chapters),
        "images": len(images),
        "chars": total_chars,
        "from_toc": from_toc,
        "skipped": skipped,
        "junk": sorted(junk),
        "junk_images": len(bad_imgs),
        "tables": table_count,
        "raster_pages": raster_pages,
    }
    return buf.getvalue(), stats


def main():
    st.set_page_config(page_title="PDF to EPUB Converter", page_icon="📚", layout="centered")
    st.title("📚 PDF → EPUB Converter")
    st.write("Turn a PDF into an EPUB ebook that is easier to read on your phone or e-reader.")
    st.caption("Most PDFs work well with the recommended settings. You can leave the advanced options alone.")

    up = st.file_uploader(
        "1. Choose your PDF file",
        type=["pdf"],
        help="Choose the PDF you want to turn into an EPUB ebook.",
    )
    if not up:
        st.session_state.pop("epub", None)
        st.session_state.pop("epub_key", None)
        st.info("Start by choosing a PDF file above. Text-based PDFs work best; scanned PDFs may need OCR first.")
        return

    pdf_bytes = up.getvalue()
    file_key = (up.name, hashlib.sha256(pdf_bytes).hexdigest())
    file_token = file_key[1][:12]
    if st.session_state.get("epub_key") != file_key:
        st.session_state.pop("epub", None)
        st.session_state["epub_key"] = file_key

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            meta = doc.metadata or {}
            guessed = guess_cover_title(doc, up.name.rsplit(".", 1)[0])
            page_count = len(doc)
            toc = doc.get_toc()
            has_bookmarks = any(
                level == 1 and 1 <= page <= page_count
                for level, _title, page in toc
            )
    except Exception as ex:
        st.error(f"I couldn't open this PDF: {ex}")
        return

    st.caption(f"**File:** {up.name}  ·  **Pages:** {page_count}  ·  **Size:** {len(pdf_bytes) / 1_000_000:.1f} MB")

    st.subheader("2. Book details")
    detail_left, detail_right = st.columns(2)
    with detail_left:
        title = st.text_input(
            "Book title",
            (meta.get("title") or guessed).strip(),
            key=f"book_title_{file_token}",
            help="This title will appear in your ebook library and as the download filename.",
        )
    with detail_right:
        author = st.text_input(
            "Author (optional)",
            (meta.get("author") or "").strip(),
            key=f"book_author_{file_token}",
            help="You can leave this blank if the author is unknown.",
        )
    language = st.text_input(
        "Book language",
        "en",
        key=f"book_language_{file_token}",
        help="Use a short language code, such as en for English or id for Indonesian.",
    )

    st.subheader("3. Choose your chapter style")
    if has_bookmarks:
        chapter_options = [
            "Use the PDF's bookmarks (recommended)",
            "Split the book every few pages",
        ]
        chapter_choice = st.radio(
            "How should chapters be made?",
            chapter_options,
            index=0,
            key=f"chapter_style_{file_token}",
            help="PDF bookmarks are usually the original chapter titles. Choose page splitting if the bookmarks are missing or incorrect.",
        )
        use_toc = chapter_choice == chapter_options[0]
    else:
        st.info("No chapter bookmarks were found in this PDF, so the book will be split by page count.")
        chapter_choice = "Split the book every few pages"
        use_toc = False

    ppc = st.number_input(
        "Pages in each chapter",
        min_value=1,
        max_value=200,
        value=10,
        step=1,
        disabled=use_toc,
        key=f"pages_per_chapter_{file_token}",
        help="Used only when splitting by page count. For example, 10 means one EPUB chapter for every 10 PDF pages.",
    )

    st.subheader("4. What should the EPUB include?")
    image_col, cover_col = st.columns(2)
    with image_col:
        use_images = st.checkbox(
            "Include pictures and diagrams",
            value=True,
            key=f"include_images_{file_token}",
            help="Turn this off to make a text-only ebook.",
        )
    with cover_col:
        make_cover = st.checkbox(
            "Use the first page as the cover",
            value=True,
            key=f"make_cover_{file_token}",
            help="The first PDF page becomes the ebook cover and is removed from the reading text when possible.",
        )
    preserve_layout = st.checkbox(
        "Keep complex page layouts and tables",
        value=True,
        key=f"preserve_layout_{file_token}",
        help="Recommended. Complex diagrams, printed contents pages, and damaged tables are kept as images; reliable tables are rebuilt as real ebook tables.",
    )

    with st.expander("Clean up page numbers, headers, and unwanted text", expanded=False):
        st.caption("These settings help remove repeated text that appears on many PDF pages.")
        strip_nums = st.checkbox(
            "Remove page numbers",
            value=True,
            key=f"strip_numbers_{file_token}",
            help="Removes lines that contain only a page number.",
        )
        auto_junk = st.checkbox(
            "Automatically remove repeated headers and footers",
            value=True,
            key=f"auto_headers_{file_token}",
            help="Can remove running titles, repeated footers, and watermarks found on many pages.",
        )
        extra_terms = st.text_input(
            "Other text to remove (optional)",
            "",
            key=f"extra_remove_{file_token}",
            placeholder="Example: sample-site.com, draft copy",
            help="Enter words or phrases separated by commas. Any line containing one of them will be removed.",
        )
        skip_terms = st.text_input(
            "Chapter titles to skip (optional)",
            "",
            key=f"skip_chapters_{file_token}",
            placeholder="Example: newsletter, advertisements",
            help="Enter words separated by commas. Chapters whose titles contain these words will be skipped. Leave blank to keep every chapter.",
        )

    with st.expander("Advanced settings", expanded=False):
        st.caption("You usually do not need to change these settings.")
        sort_blocks = st.checkbox(
            "Read text in page position order",
            value=True,
            key=f"sort_blocks_{file_token}",
            help="Usually correct. For a multi-column PDF with mixed-up reading order, try turning this off.",
        )
        compress = st.checkbox(
            "Make images smaller to reduce EPUB file size",
            value=True,
            disabled=not use_images,
            key=f"compress_images_{file_token}",
            help="Smaller files may have slightly lower image quality.",
        )
        quality = st.slider(
            "Image quality",
            min_value=40,
            max_value=90,
            value=70,
            step=5,
            disabled=(not use_images or not compress),
            key=f"image_quality_{file_token}",
            help="Higher values look clearer but make the EPUB larger. 70 is a balanced starting point.",
        )
        max_w = st.number_input(
            "Maximum image width (pixels)",
            min_value=600,
            max_value=3000,
            value=1200,
            step=100,
            disabled=not use_images,
            key=f"max_image_width_{file_token}",
            help="Limits the width of images saved in the EPUB. 1200 pixels is usually enough for e-readers.",
        )

    settings = (
        file_key, title, author, language, use_toc, int(ppc), use_images,
        make_cover, strip_nums, auto_junk, extra_terms, skip_terms,
        compress, int(quality), int(max_w), sort_blocks, preserve_layout,
    )
    settings_key = hashlib.sha256(repr(settings).encode("utf-8")).hexdigest()

    st.divider()
    if st.button("✨ Convert PDF to EPUB", type="primary", use_container_width=True):
        st.session_state.pop("epub", None)
        progress = st.progress(0.0, text="Getting your PDF ready...")
        try:
            data, stats = convert(
                pdf_bytes, title, author, language, use_toc, int(ppc),
                use_images, make_cover, strip_nums, auto_junk,
                extra_terms, skip_terms, compress, int(quality), int(max_w),
                sort_blocks, preserve_layout, progress,
            )
        except Exception as ex:
            progress.empty()
            st.error(f"Conversion failed: {ex}")
            return
        progress.empty()
        st.session_state["epub"] = {
            "data": data,
            "stats": stats,
            "title": title,
            "settings_key": settings_key,
        }

    result = st.session_state.get("epub")
    if result and result.get("settings_key") != settings_key:
        st.info("Your settings have changed since the last conversion. Press **Convert PDF to EPUB** again to apply the new settings.")
    elif result:
        data = result["data"]
        stats = result["stats"]
        output_title = result["title"]

        st.success("Your EPUB is ready!")
        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("PDF pages", stats["pages"])
        metric_b.metric("EPUB chapters", stats["chapters"])
        metric_c.metric("File size", f"{len(data) / 1_000_000:.1f} MB")

        if stats["from_toc"]:
            st.caption("Chapters were created using the PDF's bookmarks.")
        else:
            st.caption(f"Chapters were split into groups of about {int(ppc)} PDF pages.")
        st.caption(
            f"Images included: {stats['images']}  ·  "
            f"Complex layouts/contents pages kept as images: {stats['raster_pages']}  ·  "
            f"Tables rebuilt: {stats['tables']}"
        )

        if stats["chars"] < 50 * stats["pages"]:
            st.warning(
                "Very little selectable text was found. This PDF may be scanned pages. "
                "Run OCR on it first, then upload the searchable PDF again."
            )
        if stats["skipped"]:
            st.caption("Skipped chapters: " + ", ".join(stats["skipped"]))
        if stats.get("junk_images"):
            st.caption(f"Ignored {stats['junk_images']} repeated small image(s), such as logos or watermarks.")
        if stats["junk"]:
            with st.expander("See repeated text that was removed"):
                st.write(stats["junk"])

        safe_name = re.sub(r"[^\w\- ]+", "", output_title).strip() or "book"
        st.download_button(
            "⬇️ Download your EPUB",
            data,
            file_name=f"{safe_name}.epub",
            mime="application/epub+zip",
            type="primary",
            use_container_width=True,
        )


if __name__ == "__main__":
    if st is None:
        raise SystemExit("Install Streamlit to run the interface: pip install streamlit")
    main()
