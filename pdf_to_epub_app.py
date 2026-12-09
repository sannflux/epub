"""PDF -> EPUB converter (Streamlit).

Run:  streamlit run app.py
Deps: pip install -r requirements.txt

Works on text-based PDFs. Scanned PDFs (images of pages) have no text to
extract and would need OCR first (e.g. ocrmypdf).

v3 changes:
- strips XML-invalid control characters (fixes "All strings must be XML
  compatible" crashes)
- text-analysis passes skip image decoding (much faster / lighter on big PDFs)
- images are de-duplicated by content; images repeated on many pages
  (logos, watermarks) are dropped
- bundled stylesheet (images fit the screen, justified text, heading spacing)
- bookmarks are sorted by page; bookmarks on the same page are merged
- heading detection uses the dominant font size (drop caps no longer become
  headings)
- words hyphenated across a page break are re-joined
- optional "sort blocks" switch for two-column PDFs
- stale result is cleared when a different PDF is uploaded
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
BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")
TEXT_ONLY = getattr(fitz, "TEXTFLAGS_TEXT", 0)  # skips image decoding

CSS = """\
body { line-height: 1.5; }
p { margin: 0 0 0.8em 0; text-align: justify; }
h1, h2 { text-align: center; line-height: 1.2; margin: 1.2em 0 0.6em 0;
         page-break-after: avoid; }
img { max-width: 100%; height: auto; }
"""


def clean_xml(t):
    """Remove characters that are illegal in XML 1.0."""
    return BAD_XML.sub("", t or "")


def norm(t):
    """Normalise a line so 'Page 51 X' and 'Page 52 X' compare equal."""
    return re.sub(r"\d+", "#", t.strip().lower())


def line_text(ln):
    return clean_xml("".join(sp["text"] for sp in ln["spans"])).strip()


def in_edge(ln, page_h):
    return ln["bbox"][3] < page_h * EDGE or ln["bbox"][1] > page_h * (1 - EDGE)


def text_blocks(page, **kw):
    """Text-only blocks of a page (no image bytes decoded)."""
    return [b for b in page.get_text("dict", flags=TEXT_ONLY, **kw)["blocks"]
            if b.get("type") == 0]


def page_margin(lines):
    """Left margin of a page = the most common line start."""
    xs = Counter(round(ln["bbox"][0]) for ln in lines)
    return xs.most_common(1)[0][0] if xs else 0


def layout_info(doc, sample_pages=30):
    """(body font size, whether paragraphs are marked by first-line indent)."""
    sizes = Counter()
    indented = total = 0
    for i in range(min(len(doc), sample_pages)):
        lines = []
        for b in text_blocks(doc[i]):
            for ln in b["lines"]:
                if not line_text(ln):
                    continue
                lines.append(ln)
                for sp in ln["spans"]:
                    sizes[round(sp["size"], 1)] += len(sp["text"].strip())
        if lines:
            m = page_margin(lines)
            for ln in lines:
                total += 1
                if m + 6 < ln["bbox"][0] < m + 60:
                    indented += 1
    body = sizes.most_common(1)[0][0] if sizes else 11.0
    return body, (total > 0 and indented / total > 0.04)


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


def clean_block(block, page_h, junk, extra, margin, indent_min):
    """Split a text block into paragraphs, minus junk lines.
    Returns [(text, dominant_font_size, starts_indented)]. When indent_min is
    set, a line indented past the margin starts a new paragraph."""
    paras = []
    for ln in block["lines"]:
        t = line_text(ln)
        if not t:
            continue
        if in_edge(ln, page_h) and norm(t) in junk:
            continue
        if any(x in t.lower() for x in extra):
            continue
        indented = indent_min is not None and ln["bbox"][0] > margin + indent_min
        if not paras or indented:
            paras.append({"parts": [], "sizes": Counter(), "indented": indented})
        cur = paras[-1]
        for sp in ln["spans"]:
            s = sp["text"].strip()
            if s:
                cur["sizes"][round(sp["size"], 1)] += len(s)
        if cur["parts"] and cur["parts"][-1].endswith("-") and t[:1].islower():
            cur["parts"][-1] = cur["parts"][-1][:-1] + t  # de-hyphenate
        else:
            cur["parts"].append(t)
    out = []
    for p in paras:
        text = re.sub(r"\s+", " ", " ".join(p["parts"])).strip()
        if text:
            # dominant size by character count, so a drop cap or one big word
            # doesn't turn a normal paragraph into a heading
            size = p["sizes"].most_common(1)[0][0] if p["sizes"] else 0
            out.append((text, size, p["indented"]))
    return out


def pages_to_items(doc, start, end, body, indent_style, store, use_images,
                   strip_nums, junk, extra, compress, quality, max_w,
                   sort_blocks):
    """Return list of (kind, content) for pages [start, end).
    Images are kept once in `store` (keyed by content hash); items refer to
    them by that hash."""
    items = []
    indent_min = body * 0.7 if indent_style else None
    for pno in range(start, end):
        page = doc[pno]
        h = page.rect.height
        blocks = page.get_text("dict", sort=sort_blocks)["blocks"]
        margin = page_margin([ln for b in blocks if b["type"] == 0
                              for ln in b["lines"] if line_text(ln)])
        for b in blocks:
            if b["type"] == 1 and use_images:
                if b["width"] < 60 or b["height"] < 60:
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
            elif b["type"] == 0:
                for text, size, indented in clean_block(
                        b, h, junk, extra, margin, indent_min):
                    if strip_nums and re.fullmatch(r"(page\s*)?\d{1,4}", text, re.I):
                        continue  # bare page numbers
                    if size >= body * 1.6 and len(text) < 150:
                        items.append(("h1", text))
                    elif size >= body * 1.25 and len(text) < 150:
                        items.append(("h2", text))
                    elif (items and items[-1][0] == "p"
                          and not items[-1][1].endswith(TERMINAL)
                          and ((indent_style and not indented)
                               or (not indent_style and text[:1].islower()))):
                        # sentence continued across a page/column break
                        prev = items[-1][1]
                        if prev.endswith("-") and text[:1].islower():
                            items[-1] = ("p", prev[:-1] + text)
                        else:
                            items[-1] = ("p", prev + " " + text)
                    else:
                        items.append(("p", text))
    return items


def items_to_html(items, img_name):
    """img_name(key) -> file name, or None to drop that image."""
    out = []
    for kind, val in items:
        if kind == "img":
            name = img_name(val)
            if name:
                out.append(f'<p style="text-align:center">'
                           f'<img src="{name}" alt=""/></p>')
        else:
            out.append(f"<{kind}>{escape(val)}</{kind}>")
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
    body, indent_style = layout_info(doc)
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
        items = pages_to_items(doc, s, e, body, indent_style, store, use_images,
                               strip_nums, junk, extra, compress, quality,
                               max_w, sort_blocks)
        total_chars += sum(len(v) for k, v in items if k != "img")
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
        head = ""
        if from_toc and not (items and items[0][1].strip().lower() == ctitle.lower()):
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
