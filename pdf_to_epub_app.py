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


def _is_wingdings_bullet_span(sp):
    """Recognise bullet glyphs that PyMuPDF maps to braces.

    This PDF uses both Wingdings3 and a Gotham body-font brace glyph for the
    same bullet marker.  Restrict the brace rule to those known marker fonts
    so ordinary braces in prose are left alone.
    """
    font = (sp.get("font") or "").lower()
    text = (sp.get("text") or "").strip()
    marker = text in ("}", "}}", "•")
    return marker and ("wingdings" in font or "gothamhtf-book" in font)


def line_is_bullet(ln):
    return any(_is_wingdings_bullet_span(sp) for sp in ln.get("spans", []))


def line_text(ln):
    # Wingdings3 maps its bullet glyph to a literal brace in text extraction.
    # Omit that glyph; pages_to_items emits a real semantic bullet instead.
    parts = [sp["text"] for sp in ln.get("spans", [])
             if not _is_wingdings_bullet_span(sp)]
    return clean_xml("".join(parts)).strip()


def is_italic(sp):
    f = (sp.get("font") or "").lower()
    return bool(sp.get("flags", 0) & 2) or "italic" in f or "oblique" in f


def line_html(ln):
    """Line text with italic runs wrapped in private markers."""
    parts = []
    for sp in ln["spans"]:
        if _is_wingdings_bullet_span(sp):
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


def shaded_rects(page, drawings=None):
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
        title_match = next((re.match(r"^(?:week\s+\d+\s+)?day\s+\d+\b.*$", line, re.I)
                            for line in lines if re.match(r"^(?:week\s+\d+\s+)?day\s+\d+\b.*$", line, re.I)), None)
        if title_match and all(not str(v or "").strip() for j, v in enumerate(raw_row) if j != ci):
            candidate_index = ci
            title_line = next(line for line in lines
                              if re.match(r"^(?:week\s+\d+\s+)?day\s+\d+\b.*$", line, re.I))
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
        if re.match(r"^(?:week\s+\d+\s+)?day\s+\d+\b.*$", line_text_value.strip(), re.I):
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
        # PyMuPDF sometimes emits a phantom trailing row containing only an
        # RPE value after a merged/overprinted row. It has no exercise or sets.
        nonempty = [(i, value) for i, value in enumerate(cleaned) if value]
        if (len(nonempty) == 1 and nonempty[0][0] == len(cleaned) - 1
                and re.fullmatch(r"\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?", nonempty[0][1], re.I)):
            continue
        rows.append(cleaned)

    # Remove trailing columns that are empty in every row.
    while rows and rows[0] and all(not row[-1] for row in rows):
        for row in rows:
            row.pop()
    return rows


DAY_TITLE_RE = re.compile(r"^(?:week\s+(\d+)\s+)?day\s+(\d+)\b", re.I)


def table_needs_page_raster(table, page=None):
    """Flag a table whose extracted cells are too damaged to trust.

    Wide side-by-side program grids and tables with merged column labels are
    more faithfully preserved as a page image than as a misleading HTML table.
    Regular tables still become native, reflowable EPUB tables.
    """
    try:
        col_count = int(getattr(table, "col_count", 0) or 0)
        rows = table_rows(table, page)
    except Exception:
        return True
    if not rows:
        return False

    # PDF pages with two parallel 5-column workout grids are returned as one
    # 11-column table.  Their cell borders and reading order are unreliable.
    if col_count >= 8:
        return True

    # Detect column labels that have been swallowed into a single cell.
    merged_header = re.compile(
        r"\b(?:exercise|sets|reps|%\s*1rm|rpe)\b.*"
        r"\b(?:exercise|sets|reps|%\s*1rm|rpe)\b", re.I
    )
    for row in rows[:5]:
        if any(merged_header.search(str(cell or "")) for cell in row):
            return True

    # Every repeated Day heading should be followed by an Exercise header. If
    # the next extracted row is already a workout entry, a border was lost and
    # the HTML writer would accidentally promote that entry to the header.
    for i, row in enumerate(rows[:-1]):
        title_cells = [str(c or "").strip() for c in row if str(c or "").strip()]
        if len(title_cells) == 1 and DAY_TITLE_RE.match(title_cells[0]):
            next_row = [str(c or "").strip().lower() for c in rows[i + 1]]
            if not any("exercise" in cell for cell in next_row):
                return True

    # A fragment containing only "Week / Exercise / Sets" is usually a
    # broken slice of a larger program grid, not a meaningful two-column table.
    if col_count <= 2 and rows:
        first = [str(c or "").strip().lower() for c in rows[0]]
        rest = " ".join(str(c or "").strip().lower() for row in rows[1:] for c in row)
        if "week" in first and "exercise" in rest and "sets" in rest:
            return True

    return False


def is_day_title_row(row):
    nonempty = [str(c or "").strip() for c in row if str(c or "").strip()]
    return len(nonempty) == 1 and bool(DAY_TITLE_RE.match(nonempty[0]))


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
    """Split a tall program grid at repeated Day N / Week N Day N title rows."""
    if not rows:
        return []
    starts = [i for i, row in enumerate(rows) if is_day_title_row(row)]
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


def table_groups(table, page=None):
    """Split side-by-side grids, then split each column into individual days.

    Some PDF program pages are encoded as one 11-column grid: a 5-column
    program, an empty gutter, then another 5-column program. On subsequent
    rows those same columns contain Day 1/Day 2, Day 3/Day 4, etc. Splitting
    the two columns and then the repeated day bands lets us interleave every
    day in logical order and gives each day its own phone-readable table.
    """
    rows = table_rows(table, page)
    if not rows:
        return []
    cols = max((len(r) for r in rows), default=0)
    if cols < 2:
        return split_table_sections(rows)
    for row in rows:
        row.extend([""] * (cols - len(row)))

    groups = [rows]
    for sep in range(2, cols - 2):
        blank_fraction = sum(not str(row[sep] or "").strip() for row in rows) / max(1, len(rows))
        if blank_fraction >= 0.70:
            # The gutter should be blank. Any extracted text there is usually
            # a duplicated neighbouring cell or a PDF clipping artefact.
            for row in rows:
                row[sep] = ""
            left = [row[:sep] for row in rows]
            right = [row[sep + 1:] for row in rows]
            candidates = [g for g in (left, right)
                          if max((len(r) for r in g), default=0) >= 2
                          and any(any(str(c or "").strip() for c in r) for r in g)]
            if len(candidates) == 2:
                groups = candidates
                break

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
    if is_day_title_row(rows[0]):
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
        if is_day_title_row(row):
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
        if r.y1 <= 55 or r.y0 >= page.rect.height - 45:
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


def looks_like_contents_page(blocks, page_width, page_height):
    """Recognise contents pages from a repeated right-aligned page-number column.

    Do not use ellipses or dotted leaders alone as a signal: fiction commonly
    uses typographic ellipses (for example, ``……?``) in ordinary dialogue.
    A contents page must have several page numbers aligned at the right edge,
    paired with entry titles on the same baseline. This also supports PDFs that
    extract each page number as a separate text block.
    """
    aligned_number_rows = set()
    number_only_rows = []
    title_rows = []
    y_tolerance = max(3.0, page_height * 0.004)

    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = line_text(line)
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if not text or y1 < page_height * 0.06 or y0 > page_height * 0.94:
                continue
            y = (line["bbox"][1] + line["bbox"][3]) / 2
            spans = [sp for sp in line.get("spans", [])
                     if (sp.get("text") or "").strip()]
            right_numbers = [sp for sp in spans
                             if TOC_PAGE_NUMBER_RE.fullmatch(sp.get("text", ""))
                             and sp.get("bbox", (0, 0, 0, 0))[2] >= page_width * 0.72]
            title_spans = [sp for sp in spans
                           if not TOC_PAGE_NUMBER_RE.fullmatch(sp.get("text", ""))]
            if right_numbers and title_spans:
                aligned_number_rows.add(round(y / y_tolerance))
            elif TOC_PAGE_NUMBER_RE.fullmatch(text):
                x1 = line["bbox"][2]
                if x1 >= page_width * 0.72:
                    number_only_rows.append((y, line["bbox"][0]))
            elif len(text) > 2:
                title_rows.append((y, line["bbox"][0]))

    # A repeated right-aligned number/title pattern is a strong contents-page
    # signal. Ellipses by themselves are deliberately ignored.
    if len(aligned_number_rows) >= 3:
        return True

    # Handle numbers and titles stored as separate text blocks on one baseline.
    matched_rows = set()
    for number_y, _number_x in number_only_rows:
        if any(abs(number_y - title_y) <= y_tolerance
               and title_x < page_width * 0.72
               for title_y, title_x in title_rows):
            matched_rows.add(round(number_y / y_tolerance))
    return len(matched_rows) >= 3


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

    # Preserve printed contents pages as page images. Reflowing their dotted
    # leaders and page-number columns as normal paragraphs breaks the layout.
    if looks_like_contents_page(blocks, page.rect.width, page.rect.height):
        return True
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
                   progress_base=0, progress_total=None):
    """Return ordered (kind, content) items for pages [start, end).

    Added in this revision:
      * ruled tables become native HTML tables;
      * artwork-heavy pages become a single page image;
      * mask/clip-path fragments are filtered out;
      * tiny wide blue/banner graphics are no longer mistaken for scene breaks;
      * curved-text diagrams are preserved as compact artwork crops instead of
        being split into isolated letters or false shaded callout boxes.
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
        _ROWS_CACHE.clear()
        tables = detect_tables(page, drawings) if preserve_layout else []
        graphic_region = None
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
                graphic_region = graphic_region_bbox(page, drawings)

        rects = shaded_rects(page, drawings)
        events = []
        event_no = 0
        table_rects = []

        if graphic_region is not None:
            key = render_region_image(page, graphic_region, store,
                                      compress=compress, quality=quality, max_w=max_w)
            if key:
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

        # Tables are first-class layout objects. Remove their source text from
        # line extraction, then sort extracted Day/Week sections chronologically.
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
                continue

        if table_entries:
            # Keep tables in their original vertical section. A sample-program
            # page can finish one block at the top and begin another block
            # below a large heading (for example, the transition into the
            # Advanced Powerlifting Intensification Block). Sorting every Day
            # title on the page together moves lower tables above that heading.
            # Split at visible non-table headings first, then sort only within
            # each section so left/right day grids can still be interleaved.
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
                    if graphic_region is not None and graphic_region.contains(fitz.Point(cx, cy)):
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
                    # Without explicit Day labels, preserve conventional page
                    # reading order: top-to-bottom, then left-to-right.
                    section_entries.sort(key=lambda entry: (entry["bbox"][1],
                                                             entry["bbox"][0],
                                                             entry["table_index"],
                                                             entry["section_index"]))
                section_y = min(entry["bbox"][1] for entry in section_entries)
                base_block = next((bi for bi, b in enumerate(blocks)
                                   if b.get("bbox", (0, 0, 0, 0))[3] >= section_y), len(blocks))
                for rank, entry in enumerate(section_entries):
                    # Keep each section's tables contiguous immediately after
                    # its own heading, not all at the top of the PDF page.
                    event_y = section_y + rank * 0.015
                    sequence = base_block * 10000 - 1 + rank
                    events.append((event_y, page.rect.x0, sequence, "table", entry["html"]))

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
                if graphic_region is not None:
                    cx_img, cy_img = (x0 + x1) / 2, (y0 + y1) / 2
                    if graphic_region.contains(fitz.Point(cx_img, cy_img)):
                        continue

                # Only very short separators are scene-break ornaments. The
                # old 40pt cutoff incorrectly classified the 35pt blue bars
                # in the book's pyramid diagram as scene breaks.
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
                if graphic_region is not None and graphic_region.contains(fitz.Point(cx, cy)):
                    continue
                events.append((y0, x0, bi * 10000 + li + 1, "line", (bi, li, ln)))

        if sort_blocks:
            events.sort(key=lambda ev: (ev[0], ev[1], ev[2]))
        else:
            # Preserve PDF block sequence when requested; tables are inserted
            # at an approximate position based on their vertical coordinate.
            events.sort(key=lambda ev: (ev[2], ev[0], ev[1]))

        seen_blocks = set()
        for _, _, _, etype, payload in events:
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

            bi, li, ln = payload
            t = line_text(ln)
            if not t:
                continue
            # PyMuPDF may expose the same Wingdings bullet twice: once as a
            # brace-only line in the body font and once with the actual text.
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

            # ---- semantic bullet lists (Wingdings3 marker in the source PDF) ----
            if line_is_bullet(ln):
                items.append(("bullet", html))
                body_full = False
                continue
            if not first and items and items[-1][0] == "bullet":
                items[-1] = ("bullet", join_lines(items[-1][1], html))
                body_full = False
                continue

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
    if kind in ("pageimg", "regionimg"):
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
