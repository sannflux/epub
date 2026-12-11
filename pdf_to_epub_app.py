"""PDF -> EPUB converter (Streamlit), layout-aware edition.

Run:
    streamlit run pdf_to_epub_fixed_v3.py

Install:
    python -m pip install -r requirements.txt

The converter uses EbookLib when installed; otherwise it falls back to the
small bundled simple_epub.py writer.

This version keeps normal text reflowable, reconstructs reliable ruled PDF
tables as HTML tables, and rasterizes complex or damaged table pages when
cell extraction would lose data or reading order.
"""

import contextvars
import hashlib
import io
import logging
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
except ImportError:  # dependency-free EPUB writer fallback
    from simple_epub import epub

from PIL import Image

log = logging.getLogger(__name__)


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
div.box { margin: 1em 0; padding: 0.5em 0.8em;
          background-color: rgba(128, 128, 128, 0.18);
          border-left: 3px solid rgba(128, 128, 128, 0.7);
          font-family: sans-serif; font-size: 0.92em; }
div.box p { margin: 0 0 0.25em 0; text-align: left;
            padding-left: 1.2em; text-indent: -1.2em; }
p.post { font-family: monospace; font-size: 0.85em; text-align: left;
         margin: 0 0 0.35em 0; padding-left: 0.8em;
         border-left: 2px solid rgba(128, 128, 128, 0.5); }
p.bullet { text-align: left; padding-left: 1.25em; text-indent: -1.1em;
           margin: 0 0 0.55em 0; }
.table-wrap { width: 100%; max-width: 100%; overflow-x: auto;
              margin: 0.8em 0 1.2em 0; page-break-inside: avoid; }
table.pdf-table { border-collapse: collapse; width: 100%; max-width: 100%;
                   table-layout: auto; font-size: 0.78em; line-height: 1.25;
                   page-break-inside: avoid; }
table.pdf-table th, table.pdf-table td { border: 1px solid #888; padding: 0.28em 0.32em;
                                         text-align: center; vertical-align: middle;
                                         white-space: normal; word-break: normal;
                                         overflow-wrap: normal; hyphens: none; }
table.pdf-table th { background: #e7edf5; font-weight: bold; }
table.pdf-table tr.table-title th { background: #cbd8eb; font-size: 1.0em; }
/* Keep genuinely dense 4+ column tables intact; the wrapper can scroll them. */
table.pdf-table.wide { width: max-content; min-width: 100%; max-width: none; }
table.pdf-table.wide th, table.pdf-table.wide td { min-width: 4.2em; }
figure.page-art { margin: 1em 0; text-align: center; page-break-inside: avoid; }
figure.page-art img { width: 100%; max-width: 100%; height: auto; }
p.item { text-align: left; padding-left: 1.6em; text-indent: -1.6em;
         margin: 0 0 0.55em 0; }
p.toc { text-align: left; margin: 0 0 0.35em 0; padding-left: 1.2em;
        text-indent: -1.2em; }
p.toc1 { padding-left: 2.4em; }
p.toc2 { padding-left: 3.6em; }
p.toc3 { padding-left: 4.8em; }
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


BULLET_CHARS = set("•▪◦●■□◆◇▶►‣⁃∙·")
SYMBOL_FONTS = ("wingdings", "dingbats", "webdings")
NOT_MARKERS = set("\"'“”‘’()[]<>.,;:!?-–—/\\&@#%*_=+~^|`†‡§¶")
LIST_MARKER = re.compile(r"^(?:\d{1,3}|[A-Za-z]|[ivxIVX]{2,5})[.)]$")
BULLET_START = re.compile("^[" + re.escape("".join(BULLET_CHARS)) + r"]\s*")
# Marker glyphs learned from the current PDF (see detect_marker_glyphs).
_EXTRA_MARKERS = contextvars.ContextVar("extra_markers", default=frozenset())


def marker_span(ln):
    """The first span of a line when it is a bullet/marker glyph, else None."""
    for sp in ln.get("spans", []):
        text = (sp.get("text") or "").strip()
        if not text:
            continue
        if len(text) > 2:
            return None
        font = (sp.get("font") or "").lower()
        symbolic = (len(text) == 1 and (any(s in font for s in SYMBOL_FONTS)
                                        or ("symbol" in font and not text.isalpha())))
        learned = set(text) <= _EXTRA_MARKERS.get()
        if symbolic or text in BULLET_CHARS or learned:
            return sp
        return None
    return None


def line_is_bullet(ln):
    return marker_span(ln) is not None


def line_text(ln):
    # Marker glyphs are omitted; pages_to_items emits real semantic lists.
    skip = marker_span(ln)
    parts = [sp["text"] for sp in ln.get("spans", []) if sp is not skip]
    return clean_xml("".join(parts)).strip()


def is_italic(sp):
    f = (sp.get("font") or "").lower()
    return bool(sp.get("flags", 0) & 2) or "italic" in f or "oblique" in f


def line_html(ln):
    """Line text with italic runs wrapped in private markers."""
    parts = []
    skip = marker_span(ln)
    for sp in ln["spans"]:
        if sp is skip:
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


def shaded_rects(page, drawings=None, min_height=12):
    """Filled, non-white rectangles that look like text/system boxes."""
    out, seen = [], set()
    try:
        drawings = drawings if drawings is not None else page.get_drawings()
    except Exception:
        return out
    w = page.rect.width
    for d in drawings:
        fill, r = d.get("fill"), d.get("rect")
        if not fill or r is None:
            continue
        if ((len(fill) in (1, 3) and min(fill) >= 0.97)
                or (len(fill) == 4 and max(fill) <= 0.03)):
            continue
        if r.width < 150 or r.height < min_height or r.width > w * 0.95:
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
    """Find real ruled tables, rejecting decorative grids and photo collages."""
    if not hasattr(page, "find_tables"):
        return []
    try:
        drawings = drawings if drawings is not None else page.get_drawings()
        if len(drawings) < 14:
            return []
        # lines_strict ignores image/filled-rectangle borders that PyMuPDF's
        # ordinary line strategy can mistake for giant grids (e.g. photo collages).
        candidates = list(page.find_tables(strategy="lines_strict").tables)
        good = []
        for table in candidates:
            rows = table_rows(table, page)
            cells = [cell for row in rows for cell in row]
            nonempty = [cell for cell in cells if cell.strip()]
            useful = [cell for cell in nonempty if len(cell.strip()) > 1]
            density = len(nonempty) / max(1, len(cells))
            useful_density = len(useful) / max(1, len(cells))
            char_count = sum(len(cell.strip()) for cell in nonempty)
            if (table.row_count >= 3 and table.col_count >= 2
                    and density >= 0.28 and useful_density >= 0.22
                    and char_count >= 25):
                good.append(table)
        return good
    except Exception:
        log.warning("Table detection failed on page %s", getattr(page, "number", "?"),
                    exc_info=True)
        return []


def _repair_merged_day_row(page, table, row_index, raw_row):
    """Split a PDF cell that swallowed a data row and the next Day title.

    A few pages have a missing/overprinted horizontal rule. PyMuPDF then
    reports one full-width cell containing (for example) ``Ver Pull 3 8 NA
    6 to 8\nWeek 3 Day 3``. The text positions still line up with the adjacent
    grid columns, so recover the data cells from word coordinates and emit
    the day title as a separate row.
    """
    if page is None:
        return None
    cols = len(raw_row)
    try:
        row_obj = table.rows[row_index]
        cells = row_obj.cells
    except Exception:
        return None
    if len(cells) != cols:
        return None

    candidate_index = None
    title = None
    for ci, value in enumerate(raw_row):
        if not value:
            continue
        text = str(value).strip()
        lines = [part.strip() for part in text.splitlines() if part.strip()]
        if len(lines) < 2:
            continue
        title_match = next((re.match(_TITLE_LINE, line, re.I)
                            for line in lines if re.match(_TITLE_LINE, line, re.I)), None)
        if title_match and all(not str(v or "").strip() for j, v in enumerate(raw_row) if j != ci):
            candidate_index = ci
            title_line = next(line for line in lines
                              if re.match(_TITLE_LINE, line, re.I))
            title = re.sub(r"\s+", " ", title_line).strip()
            break
    if candidate_index is None or cells[candidate_index] is None:
        return None

    # Find an ordinary row with one rectangular cell per column to recover
    # the table's x-boundaries.
    good_cell_rows = []
    for ri, other in enumerate(table.rows):
        try:
            cc = other.cells
        except Exception:
            continue
        if len(cc) == cols and all(cell is not None for cell in cc):
            good_cell_rows.append(cc)
    if not good_cell_rows:
        return None
    merged_box = cells[candidate_index]
    mid_y = (merged_box[1] + merged_box[3]) / 2
    base_cells = min(good_cell_rows,
                     key=lambda cc: abs(((cc[0][1] + cc[0][3]) / 2) - mid_y))
    edges = [base_cells[0][0]] + [cell[2] for cell in base_cells]
    if len(edges) != cols + 1:
        return None

    try:
        words = page.get_text("words", clip=fitz.Rect(*merged_box))
    except Exception:
        return None
    if not words:
        return None

    # Group words into visual baselines. PDF extraction block/line numbers are
    # often different per table cell, so y-position is the reliable grouping.
    word_rows = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        cy = (word[1] + word[3]) / 2
        target = next((group for group in word_rows if abs(group[0] - cy) <= 2.0), None)
        if target is None:
            target = [cy, []]
            word_rows.append(target)
        target[1].append(word)
    word_rows.sort(key=lambda group: group[0])

    title_row_index = None
    for li, (_, line_words) in enumerate(word_rows):
        line_text_value = " ".join(w[4] for w in sorted(line_words, key=lambda w: w[0]))
        if re.match(_TITLE_LINE, line_text_value.strip(), re.I):
            title_row_index = li
            title = re.sub(r"\s+", " ", line_text_value).strip()
            break
    if title_row_index is None or title_row_index == 0:
        return None

    # Text before the Day title is the swallowed data row. Assign words to the
    # adjacent cell columns using the nearest known vertical grid boundaries.
    values = [[] for _ in range(cols)]
    for _, line_words in word_rows[:title_row_index]:
        for word in sorted(line_words, key=lambda w: w[0]):
            center_x = (word[0] + word[2]) / 2
            col = next((j for j in range(cols)
                        if edges[j] - 1 <= center_x <= edges[j + 1] + 1), None)
            if col is not None:
                values[col].append(word[4])
    data_row = [" ".join(parts).strip() for parts in values]
    if not any(data_row):
        return None
    return data_row, [title] + [""] * (cols - 1)


# Per-page cache of cleaned table rows. Holding the table object in the value
# keeps it alive, so its id() can't be reused while the entry exists.
_ROWS_CACHE = {}


def table_rows(table, page=None):
    """Cached wrapper: extraction and repair run once per table per page."""
    entry = _ROWS_CACHE.get(id(table))
    if entry is None or entry[0] is not table:
        entry = (table, _table_rows_uncached(table, page))
        _ROWS_CACHE[id(table)] = entry
    # Callers mutate rows (padding, blanking gutters), so hand out copies.
    return [row[:] for row in entry[1]]


def _table_rows_uncached(table, page=None):
    """Clean PyMuPDF cells, repairing merged day headers where possible."""
    try:
        raw = [list(row or []) for row in (table.extract() or [])]
    except Exception:
        return []

    repaired = []
    for ri, row in enumerate(raw):
        fix = _repair_merged_day_row(page, table, ri, row)
        if fix:
            data_row, title_row = fix
            repaired.append(data_row)
            repaired.append(title_row)
        else:
            repaired.append(row)

    rows = []
    for row in repaired:
        cleaned = [clean_xml(str(cell or "")).replace("\n", " ").strip()
                   for cell in (row or [])]
        # A short numeric value left alone in the last column is a spill-over
        # of the row above (when that row's last cell is empty), else a stray echo.
        nonempty = [(i, value) for i, value in enumerate(cleaned) if value]
        if (len(nonempty) == 1 and len(cleaned) >= 3 and rows
                and nonempty[0][0] == len(cleaned) - 1
                and NUMERIC_ORPHAN.fullmatch(nonempty[0][1])):
            above = rows[-1]
            if (len(above) == len(cleaned) and not above[-1]
                    and sum(1 for c in above if c) >= 2):
                above[-1] = nonempty[0][1]
            continue
        rows.append(cleaned)

    # Remove trailing columns that are empty in every row.
    while rows and rows[0] and all(not row[-1] for row in rows):
        for row in rows:
            row.pop()
    return rows


_TITLE_WORDS = r"(?:week|wk|day|session|workout|phase|block|cycle|round|stage)"
DAY_TITLE_RE = re.compile(
    r"^(?:" + _TITLE_WORDS + r"\s*(\d+)[\s,/&-]+)?" + _TITLE_WORDS + r"\s*(\d+)\b", re.I)
_TITLE_LINE = DAY_TITLE_RE.pattern + r".*$"
NUMERIC_ORPHAN = re.compile(r"^[\d.,/%x×+\s–\-]+(?:to\s+[\d.,/%]+)?$", re.I)


def _cells(row):
    return [str(c or "").strip() for c in row if str(c or "").strip()]


def is_title_row(row):
    """A row with exactly one filled cell: a table title or category band."""
    cells = _cells(row)
    return len(row) >= 2 and len(cells) == 1 and len(cells[0]) <= 80


DATA_CELL = re.compile(r"^[~≈≤≥<>$€£+\-–]?\s*\d")


def _looks_like_header(row):
    """Header rows are labels; data rows start with numbers or measures."""
    cells = _cells(row)
    if len(cells) < 2:
        return False
    return sum(1 for c in cells if DATA_CELL.match(c)) < 0.5 * len(cells)


def table_needs_page_raster(table, page=None):
    """Flag a table whose extracted cells are too damaged to trust.

    Tables are judged after splitting side-by-side grids at their gutters, so
    only a grid that is still too wide for a phone, or whose borders were
    lost, falls back to a page image.
    """
    try:
        sections = table_groups(table, page)
    except Exception:
        return True
    if not sections:
        return False

    for rows in sections:
        col_count = max((len(r) for r in rows), default=0)
        if col_count >= 8:
            return True

        # Column labels swallowed into one cell: a cell of three or more words
        # that each also appear as a stand-alone cell elsewhere.
        singles = {c.lower() for row in rows for c in _cells(row)
                   if len(c.split()) == 1 and len(c) >= 3}
        for row in rows[:5]:
            for cell in _cells(row):
                words = cell.lower().split()
                if len(words) >= 3 and sum(w in singles for w in words) >= 3:
                    return True

        # A title band must be followed by a header-like row; data right after
        # it means a border was lost and a data row would become the header.
        if col_count >= 3 and len(rows) >= 2 and is_title_row(rows[0]):
            nxt = rows[1]
            if not is_title_row(nxt) and not _looks_like_header(nxt):
                return True
    return False


def is_day_title_row(row):
    """Title row that names a Day/Week/Session (used only to order sections)."""
    cells = _cells(row)
    return len(cells) == 1 and bool(DAY_TITLE_RE.match(cells[0]))


def day_title_key(rows):
    if not rows:
        return None
    for row in rows[:3]:
        if is_day_title_row(row):
            title = next(str(c).strip() for c in row if str(c or "").strip())
            match = DAY_TITLE_RE.match(title)
            if match:
                week = int(match.group(1) or 0)
                day = int(match.group(2))
                return (week, day, title.lower())
    return None


def split_table_sections(rows):
    """Split a tall grid at repeated 'title row + header row' bands."""
    if not rows:
        return []
    starts = [i for i, row in enumerate(rows)
              if is_title_row(row) and i + 1 < len(rows) and _looks_like_header(rows[i + 1])]
    if len(starts) <= 1:
        return [rows]
    if starts[0] > 0:
        starts.insert(0, 0)
    sections = []
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(rows)
        part = [r[:] for r in rows[start:stop] if any(str(c or "").strip() for c in r)]
        if part:
            sections.append(part)
    return sections or [rows]


def _blank_columns(rows, cols):
    return [j for j in range(cols)
            if all(not str(r[j] or "").strip() for r in rows)]


def _column_spans(table, cols):
    """x-extent of every column, or None when it can't be read reliably."""
    try:
        spans = [None] * cols
        for row in table.rows:
            cells = list(row.cells)
            if len(cells) != cols:
                return None
            for j, c in enumerate(cells):
                if c and spans[j] is None:
                    spans[j] = (c[0], c[2])
        return spans
    except Exception:
        return None


def _is_spacer(page, table, span):
    """A blank column is a spacer (not a gutter) when a line of text runs
    across it, such as a 'Day 1 - Lower' title spanning two cells."""
    if page is None or span is None:
        return False
    x0, x1 = span
    bx0, by0, bx1, by1 = table.bbox
    try:
        for b in page.get_text("dict", sort=False)["blocks"]:
            if b.get("type") != 0:
                continue
            for ln in b.get("lines", []):
                lx0, ly0, lx1, ly1 = ln["bbox"]
                if ly1 < by0 or ly0 > by1 or lx1 < bx0 or lx0 > bx1:
                    continue
                if lx0 < x0 - 0.5 and lx1 > x1 + 0.5 and line_text(ln):
                    return True
    except Exception:
        pass
    return False


def _drop_spacers(group, spacer_cols_local):
    """Remove spacer columns, joining title text that straddled them."""
    out = [r[:] for r in group]
    for j in sorted(spacer_cols_local, reverse=True):
        for r in out:
            left = str(r[j - 1] or "").strip() if j > 0 else ""
            right = str(r[j + 1] or "").strip() if j + 1 < len(r) else ""
            filled = sum(1 for c in r if str(c or "").strip())
            if left and right and filled <= 2 and 0 < j < len(r) - 1:
                r[j - 1] = left + " " + right
                r[j + 1] = ""
        for r in out:
            del r[j]
    return out


def table_groups(table, page=None):
    """Split side-by-side grids at true gutters, then split tall grids into
    their repeated title bands.

    A blank column is a gutter between two tables unless a line of text runs
    across it (then it is only a spacer inside one table and is dropped).
    """
    rows = table_rows(table, page)
    if not rows:
        return []
    cols = max((len(r) for r in rows), default=0)
    if cols < 2:
        return split_table_sections(rows)
    for row in rows:
        row.extend([""] * (cols - len(row)))

    blank = _blank_columns(rows, cols)
    spans = _column_spans(table, cols) if blank else None
    gutters, spacers = [], []
    for j in blank:
        if j == 0 or j == cols - 1:
            gutters.append(j)
        elif spans is not None and _is_spacer(page, table, spans[j]):
            spacers.append(j)
        else:
            gutters.append(j)

    bounds, prev = [], 0
    for g in gutters:
        if g > prev:
            bounds.append((prev, g))
        prev = g + 1
    if prev < cols:
        bounds.append((prev, cols))

    groups = []
    for lo, hi in bounds:
        part = [r[lo:hi] for r in rows]
        local = [j - lo for j in spacers if lo <= j < hi]
        part = _drop_spacers(part, local) if local else part
        if part and max(len(r) for r in part) >= 2 and any(
                any(str(c or "").strip() for c in r) for r in part):
            groups.append(part)
    if not groups:
        groups = [rows]

    sections = []
    for group in groups:
        sections.extend(split_table_sections(group))
    return sections


def html_table(rows):
    """Build one accessible, reflow-friendly HTML table for a single day."""
    if not rows:
        return ""
    rows = [r[:] for r in rows]
    cols = max(len(r) for r in rows)
    for row in rows:
        row.extend([""] * (cols - len(row)))

    table_class = "pdf-table wide" if cols >= 4 else "pdf-table"
    out = [f'<div class="table-wrap"><table class="{table_class}">']
    start = 0
    if is_title_row(rows[0]):
        title = next(str(c).strip() for c in rows[0] if str(c or "").strip())
        out.append(f'<thead><tr class="table-title"><th colspan="{cols}">{escape(title)}</th></tr>')
        start = 1
    else:
        first_nonempty = [str(c).strip() for c in rows[0] if str(c or "").strip()]
        if len(first_nonempty) == 1:
            out.append(f'<thead><tr class="table-title"><th colspan="{cols}">{escape(first_nonempty[0])}</th></tr>')
            start = 1
        else:
            out.append("<thead>")

    if start < len(rows):
        header = rows[start]
        if any(str(c or "").strip() for c in header):
            out.append("<tr>" + "".join(
                f'<th scope="col">{escape(str(c or "")).replace(chr(10), "<br/>")}</th>'
                for c in header) + "</tr>")
            start += 1
    out.append("</thead><tbody>")
    for row in rows[start:]:
        if not any(str(c or "").strip() for c in row):
            continue
        if is_title_row(row):
            title = next(str(c).strip() for c in row if str(c or "").strip())
            out.append(f'<tr class="table-title"><th colspan="{cols}">{escape(title)}</th></tr>')
            continue
        out.append("<tr>" + "".join(
            f'<td>{escape(str(c or "")).replace(chr(10), "<br/>")}</td>'
            for c in row) + "</tr>")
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


def graphic_region_bbox(page, drawings):
    """Estimate a diagram/table region from a dense cluster of vector drawings."""
    rects = []
    for drawing in drawings:
        r = drawing.get("rect")
        if not r:
            continue
        # Ignore the recurring running header and footer decorations.
        if r.y1 <= page.rect.height * 0.07 or r.y0 >= page.rect.height * 0.94:
            continue
        if r.x1 <= page.rect.x0 or r.x0 >= page.rect.x1:
            continue
        rects.append(r)
    if len(rects) < 25:
        return None
    x0 = max(page.rect.x0, min(r.x0 for r in rects) - 8)
    y0 = max(page.rect.y0, min(r.y0 for r in rects) - 8)
    x1 = min(page.rect.x1, max(r.x1 for r in rects) + 8)
    y1 = min(page.rect.y1, max(r.y1 for r in rects) + 8)
    region = fitz.Rect(x0, y0, x1, y1)
    ratio = (region.width * region.height) / max(1.0, page.rect.width * page.rect.height)
    if (region.width < page.rect.width * 0.32 or region.height < 65
            or ratio < 0.035 or ratio > 0.72):
        return None
    return region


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
        if (rect.y1 <= page.rect.height * 0.07 or rect.y0 >= page.rect.height * 0.94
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


def detect_marker_glyphs(doc, sample_pages=40):
    """Learn which single glyphs this PDF uses as list markers.

    Some fonts expose a bullet as an ordinary-looking character (a brace, a
    letter in a symbol font, ...).  A glyph that repeatedly stands alone as the
    first span of a line, with real text after it, is a marker.
    """
    counts = Counter()
    step = max(1, len(doc) // sample_pages)
    for i in range(0, len(doc), step):
        try:
            blocks = text_blocks(doc[i])
        except Exception:
            continue
        for b in blocks:
            for ln in b.get("lines", []):
                spans = [sp for sp in ln.get("spans", []) if (sp.get("text") or "").strip()]
                if len(spans) < 2:
                    continue
                first = spans[0]["text"].strip()
                if (len(first) != 1 or first.isalnum() or first in NOT_MARKERS
                        or first in BULLET_CHARS):
                    continue
                rest = "".join(sp["text"] for sp in spans[1:]).strip()
                if len(rest) >= 3:
                    counts[first] += 1
    return frozenset(c for c, n in counts.items() if n >= 4)


# --------------------------------------------------------------------------
# Printed contents pages
# --------------------------------------------------------------------------

LEADER_NUM = re.compile(r"(?:[.·…]\s*){3,}\s*(\d{1,4}[A-Za-z]?|[ivxlcdm]{1,6})\s*$", re.I)


def contents_rows(blocks, page_w, page_h):
    """Group a page's text into visual rows and split off trailing page numbers."""
    lines = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            if not line_text(ln):
                continue
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            if y1 < page_h * 0.05 or y0 > page_h * 0.95:
                continue
            lines.append(ln)
    lines.sort(key=lambda l: ((l["bbox"][1] + l["bbox"][3]) / 2, l["bbox"][0]))
    groups = []
    for ln in lines:
        cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
        tol = max(2.0, line_size(ln) * 0.45)
        if groups and abs(groups[-1]["cy"] - cy) <= tol:
            groups[-1]["lines"].append(ln)
        else:
            groups.append({"cy": cy, "lines": [ln]})

    rows = []
    for g in groups:
        g_lines = sorted(g["lines"], key=lambda l: l["bbox"][0])
        spans = [sp for l in g_lines for sp in l.get("spans", [])
                 if (sp.get("text") or "").strip()]
        if not spans:
            continue
        text = clean_xml("".join(sp["text"] for sp in spans))
        leader = has_num = False
        num_x1 = None
        m = LEADER_NUM.search(text)
        if m:
            title, leader, has_num = text[:m.start()], True, True
        elif (len(spans) >= 2 and TOC_PAGE_NUMBER_RE.fullmatch(spans[-1]["text"])
              and spans[-1]["bbox"][2] >= page_w * 0.72):
            title = "".join(sp["text"] for sp in spans[:-1])
            title = re.sub(r"[\s.·…_\-–]{3,}$", "", title)
            has_num, num_x1 = True, spans[-1]["bbox"][2]
        else:
            title = text
        title = re.sub(r"\s+", " ", title).strip(" .·…_")
        rows.append({
            "title": title, "leader": leader, "has_num": has_num,
            "num_x1": num_x1, "x0": g_lines[0]["bbox"][0],
            "size": max((line_size(l) for l in g_lines), default=0),
        })
    return rows


def looks_like_contents_page(rows):
    """True when most rows are 'title ....... page' entries.

    Dot leaders (or a tidy right-aligned number column) are required; running
    text, reference lists and ellipses in dialogue do not qualify.
    """
    n = len(rows)
    if n < 5:
        return False
    dotted = sum(1 for r in rows if r["leader"])
    if dotted >= 4 and dotted >= 0.4 * n:
        return True
    aligned = [r["num_x1"] for r in rows if r["num_x1"] is not None]
    if len(aligned) >= 6 and len(aligned) >= 0.6 * n:
        common = Counter(round(x / 3) for x in aligned).most_common(1)[0][1]
        short = sum(1 for r in rows if len(r["title"]) < 80)
        return common >= 0.8 * len(aligned) and short >= 0.8 * n
    return False


def contents_items(rows):
    """Turn contents rows into ('toc', (level, text)) entries without page numbers."""
    numbered = [r for r in rows if r["has_num"]]
    if not numbered:
        return []
    sizes = sorted(r["size"] for r in numbered)
    median = sizes[len(sizes) // 2]
    out, entries, pending = [], [], []
    for r in rows:
        if not r["title"]:
            continue
        if not r["has_num"]:
            nxt = next((q for q in rows[rows.index(r) + 1:] if q["has_num"]), None)
            if (not entries and not pending and nxt is not None
                    and (r["size"] >= median * 1.2 or r["size"] > nxt["size"] + 0.4
                         or abs(r["x0"] - nxt["x0"]) > 12)):
                out.append(("h2", r["title"]))
            else:
                pending.append(r)
            continue
        parts = pending + [r]
        pending = []
        entries.append((len(out), parts[0]["x0"], " ".join(p["title"] for p in parts)))
        out.append(None)
    for p in pending:
        entries.append((len(out), p["x0"], p["title"]))
        out.append(None)
    # Indent levels: cluster x positions (gaps over 8pt start a new level).
    centers = []
    for x in sorted(x for _, x, _ in entries):
        if not centers or x - centers[-1][-1] > 8:
            centers.append([x])
        else:
            centers[-1].append(x)
    starts = [c[0] for c in centers]
    for idx, x, text in entries:
        level = sum(1 for st in starts if st <= x + 0.01) - 1
        out[idx] = ("toc", (max(0, min(3, level)), text))
    return out


def page_contents_items(blocks, page_w, page_h):
    rows = contents_rows(blocks, page_w, page_h)
    return contents_items(rows) if looks_like_contents_page(rows) else None


# --------------------------------------------------------------------------
# Reading order for multi-column pages
# --------------------------------------------------------------------------

def page_order(blocks, pw, ph):
    """Return pos(x0, y0, x1, y1) -> sortable key; understands two-column pages."""
    lines = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            if y1 < ph * 0.06 or y0 > ph * 0.94 or not line_text(ln):
                continue
            lines.append((x0, y0, x1, y1))

    gutter = None
    if len(lines) >= 14:
        narrow = [l for l in lines if l[2] - l[0] < pw * 0.55]
        if len(narrow) >= 0.7 * len(lines):
            valid = []
            for gx in range(int(pw * 0.32), int(pw * 0.68), 2):
                if any(l[0] < gx - 3 and l[2] > gx + 3 for l in narrow):
                    continue
                left = [l for l in narrow if l[2] <= gx + 3]
                right_col = [l for l in narrow if l[0] >= gx - 3]
                if len(left) < 0.25 * len(lines) or len(right_col) < 0.25 * len(lines):
                    continue
                ly0, ly1 = min(l[1] for l in left), max(l[3] for l in left)
                ry0, ry1 = min(l[1] for l in right_col), max(l[3] for l in right_col)
                overlap = min(ly1, ry1) - max(ly0, ry0)
                if overlap >= 0.4 * min(ly1 - ly0, ry1 - ry0):
                    valid.append(gx)
            if valid:
                gutter = valid[len(valid) // 2]

    if gutter is None:
        return lambda x0, y0, x1, y1: (0, 0, y0, x0)

    span_y = sorted(l[1] for l in lines if l[0] < gutter - 3 and l[2] > gutter + 3)

    def pos(x0, y0, x1, y1):
        above = sum(1 for y in span_y if y < y0 - 0.5)
        if x0 < gutter - 3 and x1 > gutter + 3:
            return (above, 2, y0, x0)
        return (above, 0 if (x0 + x1) / 2 < gutter else 1, y0, x0)

    return pos


# --------------------------------------------------------------------------
# Figures made of vector shapes / thin images plus short text labels
# --------------------------------------------------------------------------

def labeled_figure_regions(page, blocks, drawings, body, boxes, taken):
    """Find diagrams whose labels are real text sitting on/around graphics.

    Reflowing such labels produces loose words in the wrong order, so each
    figure is kept as one cropped image.  A region needs at least one
    substantial graphic, three or more short labels and no sentences inside.
    """
    pw, ph = page.rect.width, page.rect.height
    page_area = max(1.0, pw * ph)
    gr = []
    for d in drawings:
        raw = d.get("rect")
        if raw is None:
            continue
        r = fitz.Rect(raw)
        w, hh = r.width, r.height
        if r.y1 <= ph * 0.07 or r.y0 >= ph * 0.94:
            continue
        if w * hh > page_area * 0.5 or (w < 0.5 and hh < 0.5):
            continue
        if d.get("fill") is not None and hh < body * 1.8 and w > 40:
            continue  # text highlight or thin colour bar
        if any(r.x0 >= b.x0 + 4 and r.x1 <= b.x1 - 4 and r.y0 >= b.y0 + 4
               and r.y1 <= b.y1 - 4 for b in boxes):
            continue  # decoration strictly inside a shaded text box
        gr.append((r.x0, r.y0, r.x1, r.y1))
    for blk in blocks:
        if blk.get("type") == 1:
            r = fitz.Rect(blk.get("bbox", (0, 0, 0, 0)))
            if r.width < 8 or r.height < 3 or r.width * r.height > page_area * 0.5:
                continue
            gr.append((r.x0, r.y0, r.x1, r.y1))
    if not gr or len(gr) > 500:
        return []

    def touch(a, b):
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

    clusters = []
    for r in gr:
        grown = (r[0] - 10, r[1] - 10, r[2] + 10, r[3] + 10)
        big = (r[2] - r[0]) >= 40 or (r[3] - r[1]) >= 25
        hit = [c for c in clusters if touch(c["grown"], grown)]
        merged = {"rect": r, "grown": grown, "big": big, "n": 1}
        for c in hit:
            clusters.remove(c)
            merged["n"] += c["n"]
            merged["rect"] = (min(merged["rect"][0], c["rect"][0]), min(merged["rect"][1], c["rect"][1]),
                              max(merged["rect"][2], c["rect"][2]), max(merged["rect"][3], c["rect"][3]))
            merged["grown"] = (min(merged["grown"][0], c["grown"][0]), min(merged["grown"][1], c["grown"][1]),
                               max(merged["grown"][2], c["grown"][2]), max(merged["grown"][3], c["grown"][3]))
            merged["big"] = merged["big"] or c["big"]
        clusters.append(merged)

    text_lines = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            t = line_text(ln)
            x0, y0, x1, y1 = ln["bbox"]
            if t and y1 >= ph * 0.05 and y0 <= ph * 0.95:
                text_lines.append((x0, y0, x1, y1, t))

    out = []
    for c in clusters:
        # One lone rectangle is a text box or a rule, not a figure.
        if not c["big"] or c["n"] < 2:
            continue
        region = list(c["rect"])
        for _ in range(3):
            probe = (region[0] - 16, region[1] - 18, region[2] + 16, region[3] + 18)
            changed = False
            for x0, y0, x1, y1, t in text_lines:
                if len(t) > 40:
                    continue
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if probe[0] <= cx <= probe[2] and probe[1] <= cy <= probe[3]:
                    grown = [min(region[0], x0), min(region[1], y0),
                             max(region[2], x1), max(region[3], y1)]
                    if grown != region:
                        region, changed = grown, True
            if not changed:
                break
        inside = [t for x0, y0, x1, y1, t in text_lines
                  if region[0] - 1 <= (x0 + x1) / 2 <= region[2] + 1
                  and region[1] - 1 <= (y0 + y1) / 2 <= region[3] + 1]
        if len(inside) < 3 or any(len(t) > 55 for t in inside):
            continue
        rect = fitz.Rect(max(page.rect.x0, region[0] - 4), max(page.rect.y0, region[1] - 4),
                         min(page.rect.x1, region[2] + 4), min(page.rect.y1, region[3] + 4))
        if (rect.width < pw * 0.2 or rect.height < 28
                or rect.width * rect.height > page_area * 0.6):
            continue
        if any(rect.intersects(fitz.Rect(t)) for t in taken) or any(rect.intersects(o) for o in out):
            continue
        out.append(rect)
    return out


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

    if tables:
        # If even one detected grid is structurally damaged, preserve the whole
        # page as a high-resolution image rather than omit or mislabel cells.
        return any(table_needs_page_raster(table, page) for table in tables)

    if max_img_ratio >= 0.62 and text_chars < 2500:
        return True

    # If vector art forms a compact region, crop just that region instead of
    # sacrificing all the surrounding text to a full-page image.
    region = graphic_region_bbox(page, drawings)
    if region is not None:
        return False

    if len(image_blocks) >= 8 and text_chars < 2500:
        return True
    if len(drawings) >= 60 and text_chars < 1500:
        return True
    return False


def pages_to_items(doc, start, end, body, margin, right, indent_style, store,
                   use_images, strip_nums, junk, extra, compress, quality,
                   max_w, sort_blocks, preserve_layout=True, progress=None,
                   progress_base=0, progress_total=None, toc_mode="list"):
    """Return ordered (kind, content) items for pages [start, end).

    Everything is detected from the PDF itself (fonts, geometry, repeated
    elements) rather than from one book's conventions:
      * ruled tables become native HTML tables;
      * printed contents pages become clean entry lists (or are dropped);
      * artwork-heavy pages, and figures whose labels are text, are kept as
        images instead of being reflowed into loose words;
      * list markers (bullets, 1. 2. 3.) are re-attached to their text;
      * two-column pages are read column by column.
    """
    items = []
    indent_min = body * 0.7
    box_state = None
    body_full = False
    head_block = None
    in_references = False

    for pno in range(start, end):
        page = doc[pno]
        h, pw = page.rect.height, page.rect.width
        try:
            blocks = page.get_text("dict", sort=False)["blocks"]
        except Exception:
            blocks = []
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        _ROWS_CACHE.clear()

        # ---- printed contents page -> clean list (page numbers are meaningless in an EPUB)
        toc_items = page_contents_items(blocks, pw, h)
        if toc_items is not None:
            if toc_mode != "skip":
                items.extend(toc_items)
            box_state, body_full, head_block, in_references = None, False, None, False
            if progress:
                total = progress_total or max(1, end - start)
                done = (progress_base + pno - start + 1) / max(1, total)
                progress.progress(min(0.88, 0.88 * done),
                                  text=f"Reading PDF page {pno + 1}/{len(doc)}")
            continue

        tables = detect_tables(page, drawings) if preserve_layout else []

        if preserve_layout and use_images and should_rasterize_page(page, blocks, tables, drawings):
            key = render_page_image(page, store, compress=compress,
                                    quality=quality, max_w=max_w)
            if key:
                alt = page_text_summary(blocks)
                items.append(("pageimg", (key, alt or f"Original PDF page {pno + 1}")))
            box_state, body_full, head_block = None, False, None
            if progress:
                total = progress_total or max(1, end - start)
                done = (progress_base + pno - start + 1) / max(1, total)
                progress.progress(min(0.88, 0.88 * done),
                                  text=f"Reading PDF page {pno + 1}/{len(doc)}")
            continue

        # ---- figure regions kept as images: (rect, alt text or None)
        regions = []
        if preserve_layout and use_images and not tables:
            curved = curved_text_art_bbox(page, blocks, drawings)
            if curved is not None:
                regions.append((curved, f"Diagram with curved labels from PDF page {pno + 1}"))
            else:
                vector_art = graphic_region_bbox(page, drawings)
                if vector_art is not None:
                    regions.append((vector_art, None))

        # Filled rectangles about a line tall are text highlights, not boxes.
        rects = shaded_rects(page, drawings, min_height=max(12.0, body * 2.1))

        if preserve_layout and use_images and not tables:
            taken = [g for g, _ in regions]
            for found in labeled_figure_regions(page, blocks, drawings, body, rects, taken):
                regions.append((found, None))
        region_rects = [fitz.Rect(g) for g, _ in regions]

        def in_region(cx, cy):
            return any(rg.contains(fitz.Point(cx, cy)) for rg in region_rects)

        pos = page_order(blocks, pw, h)
        events = []  # (sort key, block sequence, type, payload)
        table_rects = []

        for g, alt in regions:
            key = render_region_image(page, g, store, compress=compress,
                                      quality=quality, max_w=max_w)
            if key:
                if alt is None:
                    alt = page_text_summary(blocks, limit=600, clip=g)
                region_block = next(
                    (bi for bi, block in enumerate(blocks)
                     if block.get("bbox", (0, 0, 0, 0))[3] >= g.y0),
                    len(blocks),
                )
                events.append((pos(g.x0, g.y0, g.x1, g.y1) + (g.y0, g.x0),
                               region_block * 10000 - 1, "regionimg",
                               (key, alt or f"Diagram from PDF page {pno + 1}")))

        # ---- tables
        table_entries = []
        for ti, table in enumerate(tables):
            try:
                x0, y0, x1, y1 = table.bbox
                table_rects.append((x0, y0, x1, y1))
                for gi, section in enumerate(table_groups(table, page)):
                    html = html_table(section)
                    if html:
                        table_entries.append({
                            "bbox": (x0, y0, x1, y1),
                            "html": html,
                            "key": day_title_key(section),
                            "table_index": ti,
                            "section_index": gi,
                        })
            except Exception:
                log.warning("Table conversion failed on page %s", pno + 1, exc_info=True)
                continue

        if table_entries:
            # Keep tables in their original vertical section: split at visible
            # non-table headings, then order tables only within each section.
            section_breaks = []
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for ln in block.get("lines", []):
                    t = line_text(ln)
                    if not t or len(t) > 180 or in_edge(ln, h):
                        continue
                    cx = (ln["bbox"][0] + ln["bbox"][2]) / 2
                    cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
                    if any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1
                           for tx0, ty0, tx1, ty1 in table_rects):
                        continue
                    if in_region(cx, cy):
                        continue
                    if line_size(ln) >= body * 1.10:
                        section_breaks.append((ln["bbox"][1], t))
            section_breaks = sorted(set(section_breaks), key=lambda item: item[0])

            by_section = {}
            for entry in table_entries:
                y0 = entry["bbox"][1]
                section = sum(1 for heading_y, _ in section_breaks if heading_y < y0)
                by_section.setdefault(section, []).append(entry)

            for section in sorted(by_section):
                section_entries = by_section[section]
                if all(entry["key"] is not None for entry in section_entries):
                    section_entries.sort(key=lambda entry: entry["key"])
                else:
                    section_entries.sort(key=lambda entry: (entry["bbox"][1],
                                                             entry["bbox"][0],
                                                             entry["table_index"],
                                                             entry["section_index"]))
                section_y = min(entry["bbox"][1] for entry in section_entries)
                base_block = next((bi for bi, b in enumerate(blocks)
                                   if b.get("bbox", (0, 0, 0, 0))[3] >= section_y), len(blocks))
                for rank, entry in enumerate(section_entries):
                    event_y = section_y + rank * 0.015
                    ex0, _, ex1, _ = entry["bbox"]
                    events.append((pos(ex0, event_y, ex1, event_y + 1) + (event_y, ex0),
                                   base_block * 10000 - 1 + rank, "table", entry["html"]))

        # ---- images and text lines
        for bi, block in enumerate(blocks):
            if block.get("type") == 1:
                bw, bh = block.get("width", 0), block.get("height", 0)
                data = block.get("image", b"")
                if not data or bw <= 0 or bh <= 0 or not use_images:
                    continue
                x0, y0, x1, y1 = block.get("bbox", (0, 0, 0, 0))
                if any(x0 < tx1 and x1 > tx0 and y0 < ty1 and y1 > ty0
                       for tx0, ty0, tx1, ty1 in table_rects):
                    continue
                if in_region((x0 + x1) / 2, (y0 + y1) / 2):
                    continue
                key6 = pos(x0, y0, x1, y1) + (y0, x0)
                # Only very short, wide images are scene-break ornaments.
                if bh <= 24 and bw >= 60 and bw / max(bh, 1) >= 3:
                    events.append((key6, bi * 10000, "sep", None))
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
                    events.append((key6, bi * 10000, "img", key))
                continue

            if block.get("type") != 0:
                continue
            for li, ln in enumerate(block.get("lines", [])):
                x0, y0, x1, y1 = ln["bbox"]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1
                       for tx0, ty0, tx1, ty1 in table_rects):
                    continue
                if in_region(cx, cy):
                    continue
                rid, r = rect_for(ln, rects)
                if r is not None:
                    # Lines of one shaded box stay together even when two
                    # boxes sit side by side.
                    key6 = pos(r.x0, r.y0, r.x1, r.y1) + (y0, x0)
                else:
                    key6 = pos(x0, y0, x1, y1) + (y0, x0)
                events.append((key6, bi * 10000 + li + 1, "line", [bi, li, ln, rid, r, None]))

        if sort_blocks:
            events.sort(key=lambda ev: (ev[0], ev[1]))
        else:
            events.sort(key=lambda ev: (ev[1], ev[0]))

        # ---- re-attach list markers that were extracted as their own lines
        line_ev = [i for i, ev in enumerate(events) if ev[2] == "line"]
        drop = set()
        for pi, i in enumerate(line_ev):
            ln = events[i][3][2]
            t = line_text(ln)
            glyph_only = marker_span(ln) is not None and not t
            number_only = marker_span(ln) is None and bool(LIST_MARKER.fullmatch(t or ""))
            if not (glyph_only or number_only):
                continue
            cy = (ln["bbox"][1] + ln["bbox"][3]) / 2
            tol = max(3.0, line_size(ln) * 0.6)
            target = None
            for j in line_ev[max(0, pi - 2): pi + 3]:
                if j == i or j in drop:
                    continue
                qln = events[j][3][2]
                qt = line_text(qln)
                if not qt or marker_span(qln) is not None or LIST_MARKER.fullmatch(qt):
                    continue
                qcy = (qln["bbox"][1] + qln["bbox"][3]) / 2
                if abs(qcy - cy) <= tol and qln["bbox"][0] >= ln["bbox"][0] - 1:
                    if target is None or qln["bbox"][0] < events[target][3][2]["bbox"][0]:
                        target = j
            if target is not None:
                events[target][3][5] = ("bullet" if glyph_only else "item", line_html(ln))
                drop.add(i)
            elif glyph_only:
                drop.add(i)  # stray marker glyph with no text beside it
        if drop:
            events = [ev for k, ev in enumerate(events) if k not in drop]

        seen_blocks = set()
        for _key, _seq, etype, payload in events:
            if etype == "table":
                items.append(("table", payload))
                box_state, body_full, head_block = None, False, None
                continue
            if etype == "regionimg":
                items.append(("regionimg", payload))
                box_state, body_full, head_block = None, False, None
                continue
            if etype == "sep":
                if not (items and items[-1][0] == "sep"):
                    items.append(("sep", None))
                box_state, body_full = None, False
                continue
            if etype == "img":
                items.append(("img", payload))
                box_state, body_full = None, False
                continue
            if etype != "line":
                continue

            bi, li, ln, rid, r, prefix = payload
            t = line_text(ln)
            if not t:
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

            # ---- shaded box (callout, system window, sidebar) ----
            if r is not None:
                key = (pno, rid)
                same = (box_state is not None and items
                        and items[-1][0] == "box"
                        and (box_state["key"] == key
                             or (box_state["key"][0] == pno - 1
                                 and box_state["bottom"] >= h * 0.85
                                 and r.y0 <= h * 0.12)))
                if same:
                    paras = items[-1][1]
                    hang = x0 > r.x0 + BOX_PAD + 8
                    cont = bool(paras) and (hang or
                          (box_state["full"] and not LABEL.match(t)))
                else:
                    paras = []
                    items.append(("box", paras))
                    cont = False
                if cont:
                    paras[-1] = join_lines(paras[-1], html)
                else:
                    paras.append(html)
                box_state = {"key": key, "full": x1 >= r.x1 - 30, "bottom": r.y1}
                body_full = False
                continue
            box_state = None

            # ---- lists: bullets and numbered items ----
            list_kind = prefix[0] if prefix else None
            if list_kind is None and marker_span(ln) is not None:
                list_kind = "bullet"
            if list_kind is None and BULLET_START.match(t):
                list_kind = "bullet"
                html = re.sub("^(" + IT_ON + r"?)[" + re.escape("".join(BULLET_CHARS)) + r"]\s*",
                              r"\1", html)
            if list_kind == "bullet":
                items.append(("bullet", html))
                body_full = False
                continue
            if list_kind == "item":
                items.append(("item", prefix[1] + " " + html))
                body_full = False
                continue
            prev = items[-1] if items else None
            if prev is not None and prev[0] in ("bullet", "item"):
                prev_text = plain(prev[1]).rstrip()
                if (not first) or (t[:1].islower() and not prev_text.endswith(TERMINAL)):
                    items[-1] = (prev[0], join_lines(prev[1], html))
                    body_full = False
                    continue

            # ---- monospace (forum comments, chat, code) ----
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
                ly0, ly1 = ln["bbox"][1], ln["bbox"][3]
                # A heading that wraps onto a second line (even in another text
                # block) is one heading: same kind, same size, directly below.
                wraps = (head_block is not None and head_block[0] == pno
                         and (head_block[1] == bi
                              or (-1 <= ly0 - head_block[2] <= size * 0.9
                                  and abs(size - head_block[3]) <= 0.6
                                  and not items[-1][1].rstrip().endswith(TERMINAL))))
                if items and items[-1][0] == kind and wraps:
                    items[-1] = (kind, items[-1][1] + " " + heading_text)
                else:
                    items.append((kind, heading_text))
                # Reference lists use a hanging indent: wrapped lines belong to
                # the preceding numbered citation until the next heading.
                in_references = bool(REFERENCE_HEADING.match(heading_text))
                head_block = (pno, bi, ly1, size)
                body_full = False
                continue

            # ---- body paragraph ----
            indented = indent_style and x0 > margin + indent_min
            prev = items[-1] if items else None
            join = False
            if prev is not None and prev[0] == "p":
                prev_text = plain(prev[1]).rstrip()
                ended = prev_text.endswith(TERMINAL)
                if in_references:
                    join = not bool(REFERENCE_START.match(plain(html)))
                elif t[:1].islower() and not ended:
                    # A line starting in lower case after an unfinished
                    # sentence always continues it (centred or indented text
                    # included).
                    join = True
                elif indent_style:
                    if indented:
                        join = (not ended) and body_full
                    elif not first:
                        join = True
                    else:
                        join = (not ended) or body_full
                else:
                    join = not first
            if join:
                items[-1] = ("p", join_lines(prev[1], html))
            else:
                items.append(("p", html))
            body_full = bool(right) and x1 >= right - 6

        if progress:
            total = progress_total or max(1, end - start)
            done = (progress_base + pno - start + 1) / max(1, total)
            progress.progress(min(0.88, 0.88 * done),
                              text=f"Reading PDF page {pno + 1}/{len(doc)}")

    _ROWS_CACHE.clear()
    return items


def item_len(item):
    kind, val = item
    if kind in ("img", "sep"):
        return 0
    if kind in ("pageimg", "regionimg", "toc"):
        return len(val[1])
    if kind == "box":
        return sum(len(plain(v)) for v in val)
    if kind == "table":
        return len(re.sub(r"<[^>]+>", " ", val))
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
        elif kind == "box":
            rows = "".join(f"<p>{fmt(v)}</p>" for v in val if plain(v).strip())
            if rows:
                out.append(f'<div class="box">{rows}</div>')
        elif kind == "post":
            out.append(f'<p class="post">{fmt(val)}</p>')
        elif kind == "bullet":
            out.append(f'<p class="bullet">• {fmt(val)}</p>')
        elif kind == "item":
            out.append(f'<p class="item">{fmt(val)}</p>')
        elif kind == "toc":
            level, text = val
            out.append(f'<p class="toc toc{level}">{escape(text)}</p>')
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
    lang = (language or "en").strip() or "en"
    # Learn this PDF's own list-marker glyphs before any text is read.
    _EXTRA_MARKERS.set(frozenset())
    try:
        _EXTRA_MARKERS.set(detect_marker_glyphs(doc))
    except Exception:
        log.warning("Marker detection failed", exc_info=True)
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
        if first_s == 0:
            if first_e > 1:
                plan = [(first_title, 1, first_e)] + plan[1:]
            elif len(plan) > 1:
                # The first chapter is only the cover page; drop it entirely.
                plan = plan[1:]

    if not plan:
        raise ValueError("The PDF contains only a cover page after applying the selected options.")

    # Pass 1: extract content for every chapter.
    store, built, total_chars = {}, [], 0
    table_count = 0
    raster_pages = 0
    progress_total = sum(e - s for _, s, e in plan)
    progress_base = 0
    for i, (ctitle, s, e) in enumerate(plan, 1):
        items = pages_to_items(doc, s, e, body, margin, right, indent_style,
                               store, use_images, strip_nums, junk, extra,
                               compress, quality, max_w, sort_blocks,
                               preserve_layout, progress,
                               progress_base, progress_total)
        progress_base += e - s
        total_chars += sum(item_len(it) for it in items)
        table_count += sum(it[1].count("<table") for it in items if it[0] == "table")
        raster_pages += sum(1 for it in items if it[0] in ("pageimg", "regionimg"))
        built.append((ctitle, items))
        if progress:
            # Stay on the page-based scale (0..0.88) so the bar never jumps
            # ahead and then back as the next chapter's pages are read.
            progress.progress(min(0.88, 0.88 * progress_base / max(1, progress_total)),
                              text=f"Prepared chapter {i}/{len(plan)}")

    # Repeated inline assets are usually logos or watermarks. Never remove
    # page-art images, which are deliberately generated per page.
    # Floor of 6 so a legitimately reused picture in a short PDF isn't dropped.
    need = max(6, int(len(doc) * 0.2))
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


def _inspect_pdf(identity, name, _pdf_bytes):
    """Cheap-to-reuse facts about an uploaded PDF (cached by upload identity)."""
    sha = hashlib.sha256(_pdf_bytes).hexdigest()
    with fitz.open(stream=_pdf_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        meta = dict(doc.metadata or {})
        guessed = guess_cover_title(doc, name.rsplit(".", 1)[0])
        has_bookmarks = any(level == 1 and 1 <= page <= page_count
                            for level, _title, page in doc.get_toc())
    return {"sha": sha, "meta": meta, "guessed": guessed,
            "page_count": page_count, "has_bookmarks": has_bookmarks}


# The leading underscore on _pdf_bytes tells Streamlit not to hash the bytes;
# `identity` (the upload's file_id) is the cache key instead.
inspect_pdf = (st.cache_data(show_spinner=False, max_entries=2)(_inspect_pdf)
               if st is not None else _inspect_pdf)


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
    # Hashing and metadata reads are cached so widget tweaks (which rerun the
    # whole script) don't re-hash and re-open the PDF each time.
    identity = getattr(up, "file_id", None) or (up.name, up.size)
    try:
        info = inspect_pdf(identity, up.name, pdf_bytes)
    except Exception as ex:
        st.error(f"I couldn't open this PDF: {ex}")
        return
    meta = info["meta"]
    guessed = info["guessed"]
    page_count = info["page_count"]
    has_bookmarks = info["has_bookmarks"]

    file_key = (up.name, info["sha"])
    file_token = file_key[1][:12]
    if st.session_state.get("epub_key") != file_key:
        st.session_state.pop("epub", None)
        st.session_state["epub_key"] = file_key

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
            help="Usually correct. For a two-column PDF with mixed-up reading order, try turning this off.",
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
