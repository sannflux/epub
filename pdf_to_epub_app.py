"""PDF -> EPUB converter (Streamlit).

Run:  streamlit run pdf_to_epub_app.py
Deps: pip install streamlit pymupdf ebooklib

Works on text-based PDFs. Scanned PDFs (images of pages) have no text to
extract and would need OCR first.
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


def block_text(block):
    parts = []
    for ln in block["lines"]:
        t = "".join(sp["text"] for sp in ln["spans"]).strip()
        if not t:
            continue
        if parts and parts[-1].endswith("-") and t[:1].islower():
            parts[-1] = parts[-1][:-1] + t  # de-hyphenate
        else:
            parts.append(t)
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def block_size(block):
    sizes = [sp["size"] for ln in block["lines"] for sp in ln["spans"]
             if sp["text"].strip()]
    return max(sizes) if sizes else 0


def pages_to_items(doc, start, end, body, images, use_images, strip_nums):
    """Return list of (kind, content) for pages [start, end)."""
    items = []
    for pno in range(start, end):
        page = doc[pno]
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
                text = block_text(b)
                if not text:
                    continue
                if strip_nums and re.fullmatch(r"(page\s*)?\d{1,4}", text, re.I):
                    continue  # bare page numbers
                size = block_size(b)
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


def convert(pdf_bytes, title, author, language, use_toc, pages_per_chapter,
            use_images, make_cover, strip_nums, progress=None):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if doc.needs_pass:
        raise ValueError("PDF is password protected.")

    body = body_font_size(doc)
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

    images, chapters, total_chars = [], [], 0
    for i, (ctitle, s, e) in enumerate(plan, 1):
        items = pages_to_items(doc, s, e, body, images, use_images, strip_nums)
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
             "chars": total_chars, "from_toc": from_toc}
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
        make_cover = st.checkbox("Use first page as cover", False)
        strip_nums = st.checkbox("Remove standalone page numbers", True)

    if st.button("Convert", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            data, stats = convert(pdf_bytes, title, author, language, use_toc,
                                  int(ppc), use_images, make_cover, strip_nums, bar)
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
        fname = re.sub(r"[^\w\- ]+", "", t).strip() or "book"
        st.download_button("⬇️ Download EPUB", data, f"{fname}.epub",
                           "application/epub+zip")


if __name__ == "__main__":
    main()
