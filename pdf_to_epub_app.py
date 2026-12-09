"""PDF -> EPUB converter (Streamlit).

Run:  streamlit run app.py
Deps: pip install -r requirements.txt

Works on text-based PDFs. Scanned PDFs (images of pages) have no text to
extract and would need OCR first (e.g. ocrmypdf).

v4 changes (fixes for novels with shaded "system message" boxes etc.):
- FIX: left margin is now measured over the whole document (smallest common
  line start). Before, it was the most common line start per page, which on
  pages full of indented one-line paragraphs/dialogue was the *indent itself*,
  so indents were never seen and dialogue lines were merged into one paragraph
- shaded boxes (grey system windows, status screens ...) are detected from the
  PDF drawings and exported as <div class="box">, one line per entry, with
  wrapped lines re-joined; boxes that continue over a page break are merged
- monospace text (forum comments, chat logs) becomes <p class="post">, one
  post per paragraph
- tiny wide images (the "* * *" scene-break ornament) become a real scene break
  instead of being dropped
- italics are kept (inner thoughts etc.)
- a line that is full width at a page break now continues the paragraph even
  if it ends with a period

v3 changes:
- strips XML-invalid control characters
- text-analysis passes skip image decoding (much faster on big PDFs)
- images are de-duplicated by content; images repeated on many pages
  (logos, watermarks) are dropped
- bundled stylesheet, bookmarks sorted by page, dominant-size heading
  detection, words hyphenated across a page break re-joined
- optional "sort blocks" switch for two-column PDFs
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

TERMINAL = tuple('.!?:;"\'”’»)…]')
MEDIA = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "gif": "image/gif", "webp": "image/webp"}
EDGE = 0.15  # top/bottom 15% of a page counts as header/footer zone
BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
TEXT_ONLY = getattr(fitz, "TEXTFLAGS_TEXT", 0)  # skips image decoding

IT_ON, IT_OFF = "\ue000", "\ue001"  # private markers for italic runs
MONO_HINT = ("mono", "courier", "consolas", "typewriter")
BOX_PAD = 22  # text inset inside a shaded box (pt)
LABEL = re.compile(r"^[A-Z][\w' ]{0,40}:\s")  # "Name: ...", "Summary: ..."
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
    """Join two pieces of one paragraph (re-joins words hyphenated at a break)."""
    if plain(prev).endswith("-") and plain(new)[:1].islower():
        m = re.search("-(" + IT_OFF + "*)$", prev)
        if m:
            return prev[:m.start()] + m.group(1) + new
    return prev + " " + new


def fmt(s):
    """Marked-up paragraph text -> safe HTML."""
    s = re.sub(IT_OFF + r"(\s*)" + IT_ON, r"\1", s)  # merge adjacent italics
    s = re.sub(r"\s+", " ", s).strip()
    return escape(s).replace(IT_ON, "<i>").replace(IT_OFF, "</i>")


def line_text(ln):
    return clean_xml("".join(sp["text"] for sp in ln["spans"])).strip()


def is_italic(sp):
    f = (sp.get("font") or "").lower()
    return bool(sp.get("flags", 0) & 2) or "italic" in f or "oblique" in f


def line_html(ln):
    """Line text with italic runs wrapped in markers."""
    parts = []
    for sp in ln["spans"]:
        t = clean_xml(sp["text"])
        if not t:
            continue
        parts.append(IT_ON + t + IT_OFF if is_italic(sp) and t.strip() else t)
    s = "".join(parts)
    s = re.sub(IT_OFF + r"(\s*)" + IT_ON, r"\1", s)
    s = re.sub(IT_ON + r"(\s+)", r"\1" + IT_ON, s)   # no spaces inside <i>
    s = re.sub(r"(\s+)" + IT_OFF, IT_OFF + r"\1", s)
    return s.strip()


def line_font(ln):
    for sp in ln["spans"]:
        if sp["text"].strip():
            return (sp.get("font") or "").lower()
    return ""


def line_size(ln):
    """Dominant font size by character count (a drop cap or one big word
    doesn't turn a normal paragraph into a heading)."""
    sizes = Counter()
    for sp in ln["spans"]:
        s = sp["text"].strip()
        if s:
            sizes[round(sp["size"], 1)] += len(s)
    return sizes.most_common(1)[0][0] if sizes else 0


def in_edge(ln, page_h):
    return ln["bbox"][3] < page_h * EDGE or ln["bbox"][1] > page_h * (1 - EDGE)


def text_blocks(page, **kw):
    """Text-only blocks of a page (no image bytes decoded)."""
    return [b for b in page.get_text("dict", flags=TEXT_ONLY, **kw)["blocks"]
            if b.get("type") == 0]


def shaded_rects(page):
    """Filled, non-white rectangles that look like text boxes."""
    out, seen = [], set()
    try:
        drawings = page.get_drawings()
    except Exception:
        return out
    w = page.rect.width
    for d in drawings:
        fill, r = d.get("fill"), d.get("rect")
        if not fill or r is None:
            continue
        if ((len(fill) in (1, 3) and min(fill) >= 0.97)
                or (len(fill) == 4 and max(fill) <= 0.03)):
            continue  # white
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
    """(body font size, left margin, right edge, paragraphs-marked-by-indent).
    Measured over pages spread across the whole document. The margin is the
    SMALLEST common line start: the most common one can be the paragraph
    indent itself when most paragraphs are one indented line (dialogue)."""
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
    """Re-encode as JPEG, downscaled to max_w px wide. None on any failure."""
    try:
        pix = fitz.Pixmap(data)
        if pix.alpha:
            pix = fitz.Pixmap(pix, 0)
        if pix.colorspace is not None and pix.colorspace.n not in (1, 3):
            pix = fitz.Pixmap(fitz.csRGB, pix)
        if pix.width > max_w:
            pix = fitz.Pixmap(pix, max_w,
                              max(1, round(pix.height * max_w / pix.width)))
        return pix.tobytes("jpeg", jpg_quality=quality)
    except Exception:
        return None


def find_repeated_lines(doc, strip_nums, min_frac=0.2):
    """Lines that sit in the header/footer zone on many pages (watermarks,
    running titles, page numbers). Returned as normalised strings."""
    n = len(doc)
    counts = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for b in text_blocks(page):
            for ln in b["lines"]:
                t = line_text(ln)
                if t and len(t) <= 120 and in_edge(ln, h):
                    # same text AND same vertical spot = real header/footer;
                    # a body line that merely repeats won't sit still
                    seen.add((norm(t), int(ln["bbox"][1] / h * 25)))
        counts.update(seen)
    need = max(3, int(n * min_frac))
    junk = {k[0] for k, c in counts.items() if c >= need}
    if not strip_nums:
        junk -= {"#", "page #"}
    return junk


def pages_to_items(doc, start, end, body, margin, right, indent_style, store,
                   use_images, strip_nums, junk, extra, compress, quality,
                   max_w, sort_blocks):
    """Return list of (kind, content) for pages [start, end).
    kinds: h1 h2 p (marked-up text), post (text), box (list of paragraph
    strings), sep (scene break), img (key into `store`).
    Images are kept once in `store` (keyed by content hash)."""
    items = []
    indent_min = body * 0.7
    box_state = None   # {"key": (page, rect idx), "full": bool, "bottom": y}
    body_full = False  # last body line reached the right edge
    head_block = None  # (page, block) of the heading being built

    for pno in range(start, end):
        page = doc[pno]
        h = page.rect.height
        rects = shaded_rects(page)
        blocks = page.get_text("dict", sort=sort_blocks)["blocks"]
        for bi, b in enumerate(blocks):
            if b["type"] == 1:
                bw, bh = b["width"], b["height"]
                # tiny wide image = scene-break ornament ("* * *")
                if bh < 40 and bw >= 60 and bw / max(bh, 1) >= 3:
                    if not (items and items[-1][0] == "sep"):
                        items.append(("sep", None))
                    box_state, body_full = None, False
                    continue
                if not use_images or bw < 60 or bh < 60:
                    continue
                ext = b.get("ext", "png").lower()
                if ext not in MEDIA:
                    continue
                key = hashlib.md5(b["image"]).hexdigest()
                info = store.get(key)
                if info is None:
                    data, media = b["image"], MEDIA[ext]
                    if compress:
                        small = shrink_image(b["image"], quality, max_w)
                        if small and len(small) < len(b["image"]):
                            data, media, ext = small, "image/jpeg", "jpg"
                    info = store[key] = {"data": data, "media": media,
                                         "ext": ext, "count": 0}
                info["count"] += 1
                items.append(("img", key))
                box_state, body_full = None, False
                continue
            if b["type"] != 0:
                continue

            first = True  # first usable line of this block
            for ln in b["lines"]:
                t = line_text(ln)
                if not t:
                    continue
                if in_edge(ln, h) and norm(t) in junk:
                    continue
                if any(x in t.lower() for x in extra):
                    continue
                if strip_nums and PAGE_NUM.fullmatch(t):
                    continue  # bare page numbers
                html = line_html(ln)
                x0, x1 = ln["bbox"][0], ln["bbox"][2]
                rid, r = rect_for(ln, rects)

                # ---- shaded box (system window) ----
                if r is not None:
                    key = (pno, rid)
                    same = (box_state is not None and items
                            and items[-1][0] == "box"
                            and (box_state["key"] == key
                                 # box that ran to the bottom of the previous
                                 # page and restarts at the top of this one
                                 or (box_state["key"][0] == pno - 1
                                     and box_state["bottom"] >= h * 0.85
                                     and r.y0 <= h * 0.12)))
                    if same:
                        paras = items[-1][1]
                        hang = x0 > r.x0 + BOX_PAD + 8
                        cont = bool(paras) and (
                            hang or (box_state["full"] and not LABEL.match(t)))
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
                    first = False
                    continue
                box_state = None

                # ---- monospace (forum comments, chat) ----
                font = line_font(ln)
                if any(m in font for m in MONO_HINT):
                    if (items and items[-1][0] == "post"
                            and x0 > margin + 6):
                        items[-1] = ("post", join_lines(items[-1][1], html))
                    else:
                        items.append(("post", html))
                    body_full = False
                    first = False
                    continue

                # ---- headings ----
                size = line_size(ln)
                kind = None
                if size >= body * 1.6 and len(t) < 150:
                    kind = "h1"
                elif size >= body * 1.25 and len(t) < 150:
                    kind = "h2"
                if kind:
                    if (items and items[-1][0] == kind
                            and head_block == (pno, bi)):
                        items[-1] = (kind, items[-1][1] + " " + plain(html))
                    else:
                        items.append((kind, plain(html)))
                    head_block = (pno, bi)
                    body_full = False
                    first = False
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
                        else:  # first line of a block / page
                            join = (not pt.endswith(TERMINAL)) or body_full
                    else:
                        join = (not first) or (
                            t[:1].islower() and not pt.endswith(TERMINAL))
                if join:
                    items[-1] = ("p", join_lines(prev[1], html))
                else:
                    items.append(("p", html))
                body_full = bool(right) and x1 >= right - 6
                first = False
    return items


def item_len(item):
    kind, val = item
    if kind in ("img", "sep"):
        return 0
    if kind == "box":
        return sum(len(plain(v)) for v in val)
    return len(plain(val))


def items_to_html(items, img_name):
    """img_name(key) -> file name, or None to drop that image."""
    out = []
    for kind, val in items:
        if kind == "img":
            name = img_name(val)
            if name:
                out.append(f'<p style="text-align:center">'
                           f'<img src="{name}" alt=""/></p>')
        elif kind == "sep":
            out.append('<p class="sep">* * *</p>')
        elif kind == "box":
            rows = "".join(f"<p>{fmt(v)}</p>" for v in val if plain(v).strip())
            if rows:
                out.append(f'<div class="box">{rows}</div>')
        elif kind == "post":
            out.append(f'<p class="post">{fmt(val)}</p>')
        elif kind in ("h1", "h2"):
            out.append(f"<{kind}>{escape(plain(val))}</{kind}>")
        else:
            out.append(f"<p>{fmt(val)}</p>")
    return "\n".join(out) or "<p></p>"


def plan_chapters(doc, use_toc, pages_per_chapter):
    n = len(doc)
    if use_toc:
        toc = [t for t in doc.get_toc() if t[0] == 1 and 1 <= t[2] <= n]
        toc.sort(key=lambda t: t[2])  # bookmarks are not always in page order
        if len(toc) >= 2:
            starts = []
            for t in toc:
                title, s = clean_xml(t[1]).strip() or "Untitled", t[2] - 1
                if starts and starts[-1][1] == s:
                    # several bookmarks on one page: keep every title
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


def convert(pdf_bytes, title, author, language, use_toc, pages_per_chapter,
            use_images, make_cover, strip_nums, auto_junk, extra_terms,
            skip_terms, compress=False, quality=70, max_w=1200,
            sort_blocks=True, progress=None):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password protected.")
        return _convert(doc, title, author, language, use_toc,
                        pages_per_chapter, use_images, make_cover, strip_nums,
                        auto_junk, extra_terms, skip_terms, compress, quality,
                        max_w, sort_blocks, progress)
    finally:
        doc.close()


def _convert(doc, title, author, language, use_toc, pages_per_chapter,
             use_images, make_cover, strip_nums, auto_junk, extra_terms,
             skip_terms, compress, quality, max_w, sort_blocks, progress):
    lang = (language or "en").strip() or "en"
    body, margin, right, indent_style = layout_info(doc)
    junk = find_repeated_lines(doc, strip_nums) if auto_junk else set()
    extra = parse_terms(extra_terms)
    skip = parse_terms(skip_terms)
    plan, from_toc = plan_chapters(doc, use_toc, pages_per_chapter)

    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(clean_xml(title) or "Untitled")
    book.set_language(lang)
    if author:
        book.add_author(clean_xml(author))

    if make_cover and len(doc):
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        if compress:
            book.set_cover("cover.jpg", pix.tobytes("jpeg", jpg_quality=quality))
        else:
            book.set_cover("cover.png", pix.tobytes("png"))
        # page 1 is now the cover; keep it out of the body to avoid a duplicate
        first_title, first_s, first_e = plan[0]
        if first_s == 0:
            plan = ([(first_title, 1, first_e)] if first_e > 1 else []) + plan[1:]

    skipped = [p[0] for p in plan if any(t in p[0].lower() for t in skip)]
    plan = [p for p in plan if not any(t in p[0].lower() for t in skip)]

    # Pass 1: extract items for every chapter
    store, built, total_chars = {}, [], 0
    for i, (ctitle, s, e) in enumerate(plan, 1):
        items = pages_to_items(doc, s, e, body, margin, right, indent_style,
                               store, use_images, strip_nums, junk, extra,
                               compress, quality, max_w, sort_blocks)
        total_chars += sum(item_len(it) for it in items)
        built.append((ctitle, items))
        if progress:
            progress.progress(0.9 * i / len(plan),
                              text=f"Reading chapter {i}/{len(plan)}")

    # Images that repeat on many pages are logos/watermarks: drop them
    need = max(4, int(len(doc) * 0.2))
    bad_imgs = {k for k, v in store.items() if v["count"] >= need}
    images, names = [], {}

    def img_name(key):
        if key in bad_imgs:
            return None
        if key not in names:
            info = store[key]
            names[key] = f"images/img_{len(names) + 1}.{info['ext']}"
            images.append((names[key], info["data"], info["media"]))
        return names[key]

    # Pass 2: build XHTML
    css = epub.EpubItem(uid="style", file_name="style/style.css",
                        media_type="text/css", content=CSS)
    book.add_item(css)
    chapters = []
    for i, (ctitle, items) in enumerate(built, 1):
        # use the TOC title as heading unless the text already starts with it
        first_text = ""
        if items and isinstance(items[0][1], str):
            first_text = plain(items[0][1]).strip().lower()
        head = ""
        if from_toc and first_text != ctitle.lower():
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
    stats = {"pages": len(doc), "chapters": len(chapters), "images": len(images),
             "chars": total_chars, "from_toc": from_toc, "skipped": skipped,
             "junk": sorted(junk), "junk_images": len(bad_imgs)}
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
    file_key = (up.name, len(pdf_bytes))
    if st.session_state.get("epub_key") != file_key:
        st.session_state.pop("epub", None)  # different PDF: drop old result
        st.session_state["epub_key"] = file_key

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as d:
            meta = d.metadata or {}
    except Exception as ex:
        st.error(f"Can't open this PDF: {ex}")
        return

    default_title = (meta.get("title") or up.name.rsplit(".", 1)[0]).strip()
    title = st.text_input("Title", default_title)
    author = st.text_input("Author", (meta.get("author") or "").strip())
    language = st.text_input("Language code", "en")

    with st.expander("Options", expanded=False):
        use_toc = st.checkbox("Use PDF bookmarks as chapters (if present)", True)
        ppc = st.number_input("Otherwise: pages per chapter", 1, 200, 10)
        use_images = st.checkbox("Include images", True)
        make_cover = st.checkbox("Use page 1 as cover (removed from body)", True)
        strip_nums = st.checkbox("Remove standalone page numbers", True)
        auto_junk = st.checkbox(
            "Auto-remove repeated headers/footers/watermarks", True)
        extra_terms = st.text_input(
            "Also remove lines containing (comma separated)", "",
            placeholder="e.g. mp4directs, some watermark")
        skip_terms = st.text_input(
            "Skip chapters whose title contains (comma separated)",
            "jnovels, newsletter")
        sort_blocks = st.checkbox(
            "Sort text blocks by position", True,
            help="Turn off for two-column PDFs if the reading order is wrong")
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
                                  sort_blocks, bar)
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
        if stats["skipped"]:
            st.caption("Skipped chapters: " + ", ".join(stats["skipped"]))
        if stats.get("junk_images"):
            st.caption(f"Dropped {stats['junk_images']} repeated image(s) "
                       "(logos/watermarks).")
        if stats["junk"]:
            with st.expander("Removed repeated lines"):
                st.write(stats["junk"])
        fname = re.sub(r"[^\w\- ]+", "", t).strip() or "book"
        st.download_button("⬇️ Download EPUB", data, f"{fname}.epub",
                           "application/epub+zip")


if __name__ == "__main__":
    main()
