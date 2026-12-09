"""PDF -> EPUB converter (Streamlit).

Run:  streamlit run pdf_to_epub_app.py
Deps: pip install streamlit pymupdf ebooklib

Works on text-based PDFs. Scanned PDFs (images of pages) have no text to
extract and would need OCR first.

v2: auto-removes running headers/footers/watermarks (lines repeated at the
top or bottom of many pages), optional "remove lines containing" phrases,
skip chapters by title, and a proper cover.
"""
import io
import re
import uuid
from collections import Counter
from html import escape

import fitz  # PyMuPDF
import streamlit as st
from ebooklib import epub

TERMINAL = tuple('.!?:;"\'”’»)…]')
MEDIA = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "gif": "image/gif", "webp": "image/webp"}
EDGE = 0.15  # top/bottom 15% of a page counts as header/footer zone


def norm(t):
    """Normalise a line so 'Page 51 X' and 'Page 52 X' compare equal."""
    return re.sub(r"\d+", "#", t.strip().lower())


def line_text(ln):
    return "".join(sp["text"] for sp in ln["spans"]).strip()


def in_edge(ln, page_h):
    return ln["bbox"][3] < page_h * EDGE or ln["bbox"][1] > page_h * (1 - EDGE)


def body_font_size(doc, sample_pages=30):
    """Most common font size (weighted by characters) = body text size."""
    counts = Counter()
    for i in range(min(len(doc), sample_pages)):
        for b in doc[i].get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
            for ln in b["lines"]:
                for sp in ln["spans"]:
                    counts[round(sp["size"], 1)] += len(sp["text"].strip())
    return counts.most_common(1)[0][0] if counts else 11.0


def find_repeated_lines(doc, strip_nums, min_frac=0.2):
    """Lines that sit in the header/footer zone on many pages (watermarks,
    running titles, page numbers). Returned as normalised strings."""
    n = len(doc)
    counts = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for b in page.get_text("dict")["blocks"]:
            if b.get("type") != 0:
                continue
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


def clean_block(block, page_h, junk, extra):
    """Return (text, max_font_size) for a text block, minus junk lines."""
    parts, sizes = [], []
    for ln in block["lines"]:
        t = line_text(ln)
        if not t:
            continue
        if in_edge(ln, page_h) and norm(t) in junk:
            continue
        low = t.lower()
        if any(x in low for x in extra):
            continue
        sizes += [sp["size"] for sp in ln["spans"] if sp["text"].strip()]
        if parts and parts[-1].endswith("-") and t[:1].islower():
            parts[-1] = parts[-1][:-1] + t  # de-hyphenate
        else:
            parts.append(t)
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return text, (max(sizes) if sizes else 0)


def pages_to_items(doc, start, end, body, images, use_images, strip_nums,
                   junk, extra):
    """Return list of (kind, content) for pages [start, end)."""
    items = []
    for pno in range(start, end):
        page = doc[pno]
        h = page.rect.height
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b["type"] == 1 and use_images:
                if b["width"] < 60 or b["height"] < 60:
                    continue
                ext = b.get("ext", "png").lower()
                if ext not in MEDIA:
                    continue
                name = f"images/img_{len(images) + 1}.{ext}"
                images.append((name, b["image"], MEDIA[ext]))
                items.append(("img", name))
            elif b["type"] == 0:
                text, size = clean_block(b, h, junk, extra)
                if not text:
                    continue
                if strip_nums and re.fullmatch(r"(page\s*)?\d{1,4}", text, re.I):
                    continue  # bare page numbers
                if size >= body * 1.6 and len(text) < 150:
                    items.append(("h1", text))
                elif size >= body * 1.25 and len(text) < 150:
                    items.append(("h2", text))
                elif (items and items[-1][0] == "p"
                      and not items[-1][1].endswith(TERMINAL)
                      and text[:1].islower()):
                    items[-1] = ("p", items[-1][1] + " " + text)  # joined across break
                else:
                    items.append(("p", text))
    return items


def items_to_html(items):
    out = []
    for kind, val in items:
        if kind == "img":
            out.append(f'<p style="text-align:center"><img src="{val}" alt=""/></p>')
        else:
            out.append(f"<{kind}>{escape(val)}</{kind}>")
    return "\n".join(out) or "<p></p>"


def plan_chapters(doc, use_toc, pages_per_chapter):
    n = len(doc)
    if use_toc:
        toc = [t for t in doc.get_toc() if t[0] == 1 and 1 <= t[2] <= n]
        if len(toc) >= 2:
            starts = [(t[1].strip() or "Untitled", t[2] - 1) for t in toc]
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
            skip_terms, progress=None):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if doc.needs_pass:
        raise ValueError("PDF is password protected.")

    body = body_font_size(doc)
    junk = find_repeated_lines(doc, strip_nums) if auto_junk else set()
    extra = parse_terms(extra_terms)
    skip = parse_terms(skip_terms)
    plan, from_toc = plan_chapters(doc, use_toc, pages_per_chapter)

    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(title or "Untitled")
    book.set_language(language or "en")
    if author:
        book.add_author(author)

    if make_cover and len(doc):
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        book.set_cover("cover.png", pix.tobytes("png"))
        # page 1 is now the cover; keep it out of the body to avoid a duplicate
        first_title, first_s, first_e = plan[0]
        if first_s == 0:
            plan = ([(first_title, 1, first_e)] if first_e > 1 else []) + plan[1:]

    skipped = [p[0] for p in plan if any(t in p[0].lower() for t in skip)]
    plan = [p for p in plan if p[0] not in skipped]

    images, chapters, total_chars = [], [], 0
    for i, (ctitle, s, e) in enumerate(plan, 1):
        items = pages_to_items(doc, s, e, body, images, use_images, strip_nums,
                               junk, extra)
        total_chars += sum(len(v) for k, v in items if k != "img")
        # use the TOC title as heading unless the text already starts with it
        head = ""
        if from_toc and not (items and items[0][1].strip().lower() == ctitle.lower()):
            head = f"<h1>{escape(ctitle)}</h1>\n"
        ch = epub.EpubHtml(title=ctitle, file_name=f"chap_{i:03d}.xhtml",
                           lang=language or "en")
        ch.content = head + items_to_html(items)
        book.add_item(ch)
        chapters.append(ch)
        if progress:
            progress.progress(i / len(plan), text=f"Chapter {i}/{len(plan)}")

    for name, data, media in images:
        book.add_item(epub.EpubItem(uid=name.replace("/", "_"), file_name=name,
                                    media_type=media, content=data))

    book.toc = tuple(chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + chapters

    buf = io.BytesIO()
    epub.write_epub(buf, book)
    stats = {"pages": len(doc), "chapters": len(chapters), "images": len(images),
             "chars": total_chars, "from_toc": from_toc, "skipped": skipped,
             "junk": sorted(junk)}
    doc.close()
    return buf.getvalue(), stats


def main():
    st.set_page_config(page_title="PDF to EPUB", page_icon="📚")
    st.title("📚 PDF → EPUB")

    up = st.file_uploader("Upload a PDF", type=["pdf"])
    if not up:
        st.info("Works best on text-based PDFs (not scans).")
        return

    pdf_bytes = up.getvalue()
    try:
        meta = fitz.open(stream=pdf_bytes, filetype="pdf").metadata or {}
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

    if st.button("Convert", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            data, stats = convert(pdf_bytes, title, author, language, use_toc,
                                  int(ppc), use_images, make_cover, strip_nums,
                                  auto_junk, extra_terms, skip_terms, bar)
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
                   f"{stats['images']} images"
                   + (" (chapters from bookmarks)" if stats["from_toc"] else ""))
        if stats["skipped"]:
            st.caption("Skipped chapters: " + ", ".join(stats["skipped"]))
        if stats["junk"]:
            with st.expander("Removed repeated lines"):
                st.write(stats["junk"])
        fname = re.sub(r"[^\w\- ]+", "", t).strip() or "book"
        st.download_button("⬇️ Download EPUB", data, f"{fname}.epub",
                           "application/epub+zip")


if __name__ == "__main__":
    main()
