"""PDF -> EPUB converter (Streamlit), layout-aware edition.

Run:
    streamlit run app.py

Install:
    pip install streamlit pymupdf ebooklib pillow

This version keeps normal text reflowable, reconstructs ruled PDF tables as
HTML tables, and rasterizes only pages whose artwork/layout cannot safely be
separated into independent text and image blocks (for example, collages,
complex diagrams, and full-page chapter openers).
"""

import hashlib
import io
import re
import uuid
from collections import Counter
from html import escape

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older installs
    import fitz

import streamlit as st
from ebooklib import epub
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

CSS = """\
body { line-height: 1.5; }
p { margin: 0 0 0.8em 0; text-align: justify; }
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
figure.page-art { margin: 1em 0; text-align: center; page-break-inside: avoid; }
figure.page-art img { width: 100%; max-width: 100%; height: auto; }
table.pdf-table { border-collapse: collapse; width: 100%; margin: 0.8em 0 1.2em 0;
                   font-size: 0.82em; line-height: 1.25; page-break-inside: avoid; }
table.pdf-table th, table.pdf-table td { border: 1px solid #888; padding: 0.28em 0.35em;
                                         text-align: center; vertical-align: middle; }
table.pdf-table th { background: #e7edf5; font-weight: bold; }
table.pdf-table tr.table-title th { background: #cbd8eb; font-size: 1.05em; }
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


def line_text(ln):
    return clean_xml("".join(sp["text"] for sp in ln["spans"])).strip()


def is_italic(sp):
    f = (sp.get("font") or "").lower()
    return bool(sp.get("flags", 0) & 2) or "italic" in f or "oblique" in f


def line_html(ln):
    """Line text with italic runs wrapped in private markers."""
    parts = []
    for sp in ln["spans"]:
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
    """Reject isolated soft-mask/clip-path fragments that look like blank frames.

    InDesign PDFs sometimes expose clipping masks as ordinary image blocks.
    These appear in EPUB as black/white rectangles and are not page artwork.
    """
    try:
        im = Image.open(io.BytesIO(data)).convert("L")
        w, h = im.size
        if w < 60 or h < 60:
            return False
        px = im.load()
        band_x = max(2, int(w * 0.06))
        band_y = max(2, int(h * 0.06))
        border_vals = []
        center_vals = []
        # Sample rather than scan every pixel; these are generally small images.
        sx, sy = max(1, w // 90), max(1, h // 90)
        for y in range(0, h, sy):
            for x in range(0, w, sx):
                v = px[x, y]
                if x < band_x or x >= w - band_x or y < band_y or y >= h - band_y:
                    border_vals.append(v)
                elif w * 0.2 < x < w * 0.8 and h * 0.2 < y < h * 0.8:
                    center_vals.append(v)
        if not border_vals or not center_vals:
            return False
        border_mean = sum(border_vals) / len(border_vals)
        center_mean = sum(center_vals) / len(center_vals)
        # The bad blocks in this sample PDF are white interiors surrounded by
        # a dark clipping outline. Genuine drawings generally have content in
        # the centre and do not meet this simple contrast test.
        return center_mean > 238 and border_mean < 85
    except Exception:
        return False


def find_repeated_lines(doc, strip_nums, min_frac=0.2):
    """Lines repeated in header/footer zones on many pages."""
    n = len(doc)
    counts = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for b in text_blocks(page):
            for ln in b["lines"]:
                t = line_text(ln)
                if t and len(t) <= 120 and in_edge(ln, h):
                    seen.add((norm(t), int(ln["bbox"][1] / h * 25)))
        counts.update(seen)
    need = max(3, int(n * min_frac))
    junk = {k[0] for k, c in counts.items() if c >= need}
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
            rows = table_rows(table)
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
        return []


def table_rows(table):
    """Clean PyMuPDF table cells while preserving row and column structure."""
    rows = []
    try:
        raw = table.extract() or []
    except Exception:
        return []
    for row in raw:
        cleaned = [clean_xml(str(cell or "")).replace("\n", " ").strip()
                   for cell in (row or [])]
        rows.append(cleaned)
    # Remove trailing columns that are empty in every row.
    while rows and rows[0] and all(not row[-1] for row in rows):
        for row in rows:
            row.pop()
    return rows


def table_groups(table):
    """Convert one or two side-by-side PDF tables to independent row groups."""
    rows = table_rows(table)
    if not rows:
        return []
    cols = max((len(r) for r in rows), default=0)
    if cols < 2:
        return [rows]
    for row in rows:
        row.extend([""] * (cols - len(row)))

    # Some sample-program pages contain two grids separated by one fully blank
    # column. Split those grids before writing HTML so the EPUB remains legible
    # on a phone instead of forcing an 11-column table into a narrow screen.
    for sep in range(1, cols - 1):
        blank_fraction = sum(not row[sep] for row in rows) / max(1, len(rows))
        if blank_fraction >= 0.75:
            # A PDF with adjacent grids can duplicate the neighbouring table's
            # text into one separator cell. When the remaining right-hand
            # cells already contain data, drop that duplicated separator text.
            for row in rows:
                if row[sep] and len(row[sep]) > 20 and any(row[sep + 1:]):
                    row[sep] = ""
            if all(not row[sep] for row in rows):
                left = [row[:sep] for row in rows]
                right = [row[sep + 1:] for row in rows]
                groups = [g for g in (left, right) if any(any(c for c in r) for r in g)]
                if len(groups) == 2 and max(len(r) for r in groups[0]) >= 2:
                    return groups
    return [rows]


def html_table(rows):
    """Build an accessible HTML table from one extracted table group."""
    if not rows:
        return ""
    rows = [r[:] for r in rows]
    cols = max(len(r) for r in rows)
    for row in rows:
        row.extend([""] * (cols - len(row)))

    out = ['<table class="pdf-table">']
    start = 0
    # A single non-empty cell in the first row is normally the table's title
    # band (e.g. "Day 1"), not a data row.
    first_nonempty = [c for c in rows[0] if c]
    if len(first_nonempty) == 1:
        out.append('<thead><tr class="table-title"><th colspan="%d">%s</th></tr>' %
                   (cols, escape(first_nonempty[0])))
        start = 1
    else:
        out.append("<thead>")

    if start < len(rows):
        header = rows[start]
        if any(header):
            out.append("<tr>" + "".join(f"<th>{escape(c).replace(chr(10), '<br/>')}</th>"
                                         for c in header) + "</tr>")
            start += 1
    out.append("</thead><tbody>")
    for row in rows[start:]:
        if not any(row):
            continue
        out.append("<tr>" + "".join(f"<td>{escape(c).replace(chr(10), '<br/>')}</td>"
                                     for c in row) + "</tr>")
    out.append("</tbody></table>")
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
        return False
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
                   max_w, sort_blocks, preserve_layout=True, progress=None):
    """Return ordered (kind, content) items for pages [start, end).

    Added in this revision:
      * ruled tables become native HTML tables;
      * artwork-heavy pages become a single page image;
      * mask/clip-path fragments are filtered out;
      * tiny wide blue/banner graphics are no longer mistaken for scene breaks.
    """
    items = []
    indent_min = body * 0.7
    box_state = None
    body_full = False
    head_block = None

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
        graphic_region = None

        if preserve_layout and use_images and should_rasterize_page(page, blocks, tables, drawings):
            key = render_page_image(page, store, compress=compress,
                                    quality=quality, max_w=max_w)
            if key:
                alt = page_text_summary(blocks)
                items.append(("pageimg", (key, alt or f"Original PDF page {pno + 1}")))
            box_state, body_full, head_block = None, False, None
            continue

        if preserve_layout and use_images and not tables:
            graphic_region = graphic_region_bbox(page, drawings)

        rects = shaded_rects(page, drawings)
        events = []
        event_no = 0
        table_rects = []

        if graphic_region is not None:
            key = render_region_image(page, graphic_region, store,
                                      compress=compress, quality=quality, max_w=max_w)
            if key:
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

        # Tables are first-class layout objects. Their cells are removed from
        # normal line extraction below to prevent duplicated/scrambled text.
        for ti, table in enumerate(tables):
            try:
                x0, y0, x1, y1 = table.bbox
                table_rects.append((x0, y0, x1, y1))
                groups = table_groups(table)
                html = "".join(html_table(g) for g in groups if g)
                if html:
                    next_block = next((bi for bi, b in enumerate(blocks)
                                       if b.get("bbox", (0, 0, 0, 0))[3] >= y0),
                                      len(blocks) + ti)
                    sequence = next_block * 10000 - 1 + ti
                    events.append((y0, x0, sequence, "table", html))
            except Exception:
                continue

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
            elif size >= body * 1.25 and len(t) < 150:
                kind = "h2"
            if kind:
                if items and items[-1][0] == kind and head_block == (pno, bi):
                    items[-1] = (kind, items[-1][1] + " " + plain(html))
                else:
                    items.append((kind, plain(html)))
                head_block = (pno, bi)
                body_full = False
                continue

            # ---- body paragraph ----
            indented = indent_style and x0 > margin + indent_min
            prev = items[-1] if items else None
            join = False
            if prev is not None and prev[0] == "p":
                pt = plain(prev[1])
                if indent_style:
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
    st.set_page_config(page_title="PDF to EPUB", page_icon="📚")
    st.title("📚 PDF → EPUB")

    up = st.file_uploader("Upload a PDF", type=["pdf"])
    if not up:
        st.session_state.pop("epub", None)
        st.info("Works best on text-based PDFs (not scans).")
        return

    pdf_bytes = up.getvalue()
    file_key = (up.name, hashlib.sha256(pdf_bytes).hexdigest())
    if st.session_state.get("epub_key") != file_key:
        st.session_state.pop("epub", None)
        st.session_state["epub_key"] = file_key

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as d:
            meta = d.metadata or {}
            guessed = guess_cover_title(d, up.name.rsplit(".", 1)[0])
    except Exception as ex:
        st.error(f"Can't open this PDF: {ex}")
        return

    default_title = (meta.get("title") or guessed).strip()
    title = st.text_input("Title", default_title)
    author = st.text_input("Author", (meta.get("author") or "").strip())
    language = st.text_input("Language code", "en")

    with st.expander("Options", expanded=False):
        use_toc = st.checkbox("Use PDF bookmarks as chapters (if present)", True)
        ppc = st.number_input("Otherwise: pages per chapter", 1, 200, 10)
        use_images = st.checkbox("Include images", True)
        make_cover = st.checkbox("Use page 1 as cover (removed from body)", True)
        strip_nums = st.checkbox("Remove standalone page numbers", True)
        auto_junk = st.checkbox("Auto-remove repeated headers/footers/watermarks", True)
        extra_terms = st.text_input(
            "Also remove lines containing (comma separated)", "",
            placeholder="e.g. mp4directs, some watermark")
        skip_terms = st.text_input(
            "Skip chapters whose title contains (comma separated)",
            "jnovels, newsletter")
        sort_blocks = st.checkbox(
            "Sort text blocks by position", True,
            help="Turn off for two-column PDFs if the reading order is wrong")
        preserve_layout = st.checkbox(
            "Preserve complex pages and reconstruct PDF tables", True,
            help="Keeps diagrams/collages/chapter openers as page images and turns ruled tables into real EPUB tables.")
        compress = st.checkbox("Compress images (smaller file)", True)
        quality = st.slider("JPEG quality", 40, 90, 70,
                            help="Lower = smaller file, blurrier images")
        max_w = st.number_input("Max image width (px)", 600, 3000, 1200, step=100)

    if st.button("Convert", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            data, stats = convert(pdf_bytes, title, author, language, use_toc,
                                  int(ppc), use_images, make_cover, strip_nums,
                                  auto_junk, extra_terms, skip_terms,
                                  compress, int(quality), int(max_w),
                                  sort_blocks, preserve_layout, bar)
        except Exception as ex:
            bar.empty()
            st.error(f"Conversion failed: {ex}")
            return
        bar.empty()
        st.session_state["epub"] = (data, stats, title)

    if "epub" in st.session_state:
        data, stats, t = st.session_state["epub"]
        if stats["chars"] < 50 * stats["pages"]:
            st.warning("Very little text found. This is probably a scanned PDF; "
                       "run OCR on it first (e.g. ocrmypdf), then convert.")
        st.success(f"{stats['pages']} pages → {stats['chapters']} chapters, "
                   f"{stats['images']} images, {len(data) / 1e6:.1f} MB"
                   + (" (chapters from bookmarks)" if stats["from_toc"] else ""))
        st.caption(f"Layout preserved: {stats['raster_pages']} diagram/page region(s) as images; "
                   f"{stats['tables']} table(s) reconstructed.")
        if stats["skipped"]:
            st.caption("Skipped chapters: " + ", ".join(stats["skipped"]))
        if stats.get("junk_images"):
            st.caption(f"Dropped {stats['junk_images']} repeated inline image(s) "
                       "(logos/watermarks).")
        if stats["junk"]:
            with st.expander("Removed repeated lines"):
                st.write(stats["junk"])
        fname = re.sub(r"[^\w\- ]+", "", t).strip() or "book"
        st.download_button("⬇️ Download EPUB", data, f"{fname}.epub",
                           "application/epub+zip")


if __name__ == "__main__":
    main()
