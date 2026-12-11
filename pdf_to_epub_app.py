"""
PDF -> EPUB converter (Streamlit), tuned for Google Play Books on a phone.
Works for fiction (indented paragraphs, scene breaks, drop caps) and
non-fiction (spaced paragraphs, sub-headings, images, bookmarks as chapters).

    pip install streamlit pymupdf ebooklib
    streamlit run pdf_to_epub.py
"""
import collections
import hashlib
import os
import re
import tempfile
import uuid
from html import escape as _esc, unescape

try:
    import pymupdf as fitz  # newer PyMuPDF name
except ImportError:
    import fitz
import streamlit as st
from ebooklib import epub

# ───────────────────────── helpers ─────────────────────────
LIG = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u200b": "", "\u00ad": "",
})
BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
SCENE = re.compile(r"^[\*\#•·~_=\-–—\.\s]{3,}$")
CHAPTER_RE = re.compile(
    r"^(chapter|part|book|section|prologue|epilogue|preface|foreword|introduction|afterword|"
    r"appendix|acknowledg(e)?ments?|conclusion|prelude|interlude)\b", re.I)
CHNUM = re.compile(r"^(?:(?:chapter|part|book|section)\s+\S+|\d{1,3}\.?|[ivxlc]{1,7}\.?)$", re.I)
TERMINAL = tuple('.!?:"”’»)…')


def clean(s):
    return BAD.sub("", s.translate(LIG))


def esc(s):
    return _esc(s, quote=False)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def plain_of(markup):
    return unescape(re.sub(r"<[^>]+>", "", markup))


def nice_title(s):
    s = re.sub(r"[_-][0-9a-f]{32}(_\d+)?$", "", s)
    s = re.sub(r"^\w+\.(info|com|net|org)[-_]", "", s)
    return re.sub(r"[_\-]+", " ", s).strip()


def pix_jpeg(pix, q=80):
    try:
        return pix.tobytes("jpeg", jpg_quality=q)
    except TypeError:
        return pix.tobytes("jpeg")


def to_jpeg(data, q=85):
    pix = fitz.Pixmap(data)
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    if pix.colorspace is None or pix.colorspace.n != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    return pix_jpeg(pix, q)


def prepare_image(data, ext):
    """Return (bytes, ext, mimetype) in a format every EPUB reader supports."""
    ext = (ext or "").lower()
    if ext in ("jpg", "jpeg"):
        return data, "jpg", "image/jpeg"
    if ext == "png":
        return data, "png", "image/png"
    if ext == "gif":
        return data, "gif", "image/gif"
    try:
        pix = fitz.Pixmap(data)
        if pix.colorspace is not None and pix.colorspace.n > 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        return pix.tobytes("png"), "png", "image/png"
    except Exception:
        return None


# ───────────────────────── PDF extraction ─────────────────────────
def extract_pages(doc, want_images, sort, progress, tables=True):
    pages, store, img_pages = [], {}, collections.defaultdict(set)
    flags = fitz.TEXTFLAGS_DICT
    if not want_images:
        flags &= ~fitz.TEXT_PRESERVE_IMAGES
    n = len(doc)
    for pno in range(n):
        page = doc[pno]
        W, H = page.rect.width, page.rect.height
        items = []
        try:
            d = page.get_text("dict", flags=flags, sort=sort)
        except Exception:
            d = {"blocks": []}
        tbls, pos = [], {}
        if tables:
            try:
                for t in page.find_tables().tables:
                    rows = t.extract()
                    if rows and len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        tbls.append((t.bbox, rows))
            except Exception:
                tbls = []

        def tbl_of(x0, y0, x1, y1):
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for ti, ((bx0, by0, bx1, by1), _) in enumerate(tbls):
                if bx0 - 1 <= cx <= bx1 + 1 and by0 - 1 <= cy <= by1 + 1:
                    return ti
            return None

        for b in d["blocks"]:
            if b["type"] == 0:
                for ln in b["lines"]:
                    runs, last_raw = [], ""
                    for s in ln["spans"]:
                        t = clean(s["text"])
                        if not t:
                            continue
                        last_raw = s["text"]
                        name, fl = s["font"].lower(), s["flags"]
                        runs.append([
                            bool(fl & 2) or "italic" in name or "oblique" in name,
                            bool(fl & 16) or "bold" in name or "black" in name,
                            t, s["size"]])
                    if not runs:
                        continue
                    if last_raw.rstrip().endswith("\u00ad"):  # soft hyphen at line end
                        runs[-1][2] = runs[-1][2].rstrip() + "-"
                    text = "".join(r[2] for r in runs).strip()
                    if not text:
                        continue
                    total = sum(len(r[2]) for r in runs) or 1
                    main = max(runs, key=lambda r: len(r[2]))
                    x0, y0, x1, y1 = ln["bbox"]
                    ti = tbl_of(x0, y0, x1, y1)
                    if ti is not None:
                        pos.setdefault(ti, len(items))
                        continue
                    items.append(dict(
                        kind="line", page=pno, text=text, runs=runs, size=round(main[3], 1),
                        bold=sum(len(r[2]) for r in runs if r[1]) / total > 0.8,
                        x0=x0, x1=x1, y0=y0, y1=y1))
            elif b["type"] == 1 and want_images and b.get("image"):
                x0, y0, x1, y1 = b["bbox"]
                w, h = x1 - x0, y1 - y0
                if w < 60 or h < 40 or w * h > 0.8 * W * H or len(b["image"]) < 3000:  # icons / full-page scan backgrounds
                    continue
                hsh = hashlib.md5(b["image"]).hexdigest()
                store.setdefault(hsh, (b["image"], b.get("ext", "png")))
                img_pages[hsh].add(pno)
                items.append(dict(kind="img", page=pno, hash=hsh, y0=y0, y1=y1))
        for ti in sorted(pos, key=lambda k: (pos[k], k), reverse=True):
            items.insert(pos[ti], dict(kind="table", page=pno, rows=tbls[ti][1]))
        pages.append(dict(items=items, W=W, H=H))
        progress((pno + 1) / n, f"Reading page {pno + 1} of {n}…")
    return pages, store, img_pages


def lines_of(pages):
    for p in pages:
        for it in p["items"]:
            if it["kind"] == "line":
                yield it


def body_size(pages):
    c = collections.Counter()
    for l in lines_of(pages):
        c[l["size"]] += len(l["text"])
    return c.most_common(1)[0][0] if c else 11.0


def strip_furniture(pages, body):
    """Remove running headers/footers and page numbers."""
    n = len(pages)
    if n < 3:
        return

    def in_margin(it, H):
        return it["y0"] < 0.09 * H or it["y1"] > 0.91 * H

    def key(it):
        return re.sub(r"\d+", "#", it["text"].lower())

    cnt = collections.Counter()
    for p in pages:
        seen = set()
        for it in p["items"]:
            if it["kind"] == "line" and in_margin(it, p["H"]):
                seen.add(key(it))
        cnt.update(seen)
    thr = max(3, min(int(0.25 * n), 5))  # chapter-specific running heads repeat only ~5-30x
    pn = re.compile(r"^[\W_]*(\d{1,4}|[ivxl]{1,6}|page\s+\d+(\s+of\s+\d+)?)[\W_]*$", re.I)
    for p in pages:
        keep = []
        for it in p["items"]:
            if it["kind"] == "line" and in_margin(it, p["H"]):
                if cnt[key(it)] >= thr:
                    continue
                if pn.match(it["text"].strip()) and it["size"] < body * 1.2:
                    continue
            keep.append(it)
        p["items"] = keep


def style_ratios(pages):
    tot = ital = bold = 0
    for l in lines_of(pages):
        for it, bd, t, _ in l["runs"]:
            tot += len(t)
            ital += len(t) if it else 0
            bold += len(t) if bd else 0
    tot = max(tot, 1)
    return ital / tot, bold / tot


def render_runs(runs, use_i, use_b):
    merged = []
    for it, bd, t, _ in runs:
        it, bd = it and use_i, bd and use_b
        if merged and merged[-1][0] == it and merged[-1][1] == bd:
            merged[-1][2] += t
        else:
            merged.append([it, bd, t])
    out = []
    for it, bd, t in merged:
        e = esc(t)
        core = e.strip()
        if not core:
            out.append(e)
            continue
        lead, trail = e[:len(e) - len(e.lstrip())], e[len(e.rstrip()):]
        if it:
            core = f"<i>{core}</i>"
        if bd:
            core = f"<b>{core}</b>"
        out.append(lead + core + trail)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def join_parts(parts):
    """Join lines into one paragraph, repairing end-of-line hyphenation."""
    out, prev_plain = "", ""
    for markup, plain in parts:
        if not out:
            out = markup
        elif (prev_plain.endswith("-") and len(prev_plain) > 1 and prev_plain[-2].isalpha()
              and re.match(r"(<[ib]>)*[a-z\u00e0-\u00ff]", markup)):
            out = re.sub(r"-((?:</[ib]>)*)$", r"\1", out) + markup
        else:
            out += " " + markup
        prev_plain = plain
    return out


# ───────────────────────── headings & paragraphs ─────────────────────────
def make_classifier(pages, body, n_pages, no_bold):
    def cand(l):
        t = l["text"]
        return (l["size"] / body >= 1.2 and len(t) <= 150 and len(t.split()) <= 22
                and t[-1] not in ",;")

    counts = collections.Counter(l["size"] for l in lines_of(pages) if cand(l))
    thr = 3 if n_pages >= 15 else (2 if n_pages >= 6 else 1)
    ch_size = max((s for s, c in counts.items() if c >= thr), default=None)
    smaller = sorted((s for s in counts if ch_size is None or s < ch_size - 0.05), reverse=True)

    def classify(l):
        """-> (level, starts_chapter) or None"""
        t, r = l["text"], l["size"] / body
        if cand(l):
            if ch_size is not None and l["size"] >= ch_size - 0.05:
                return 1, abs(l["size"] - ch_size) <= 0.05
            return (2 if smaller and abs(l["size"] - smaller[0]) <= 0.05 else 3), False
        if CHAPTER_RE.match(t) and len(t) <= 60 and (l["bold"] or r >= 1.05 or t.isupper()):
            return 1, True
        if (not no_bold and l["bold"] and r >= 0.95 and len(t) <= 80
                and len(t.split()) <= 12 and t[-1] not in ".,;:"):
            return 3, False
        return None

    return classify


def new_para(prev, l, left, right, skip_indent):
    size = l["size"]
    if abs(size - prev["size"]) > 1.5:
        return True
    ended = prev["text"].rstrip().endswith(TERMINAL)
    if l["page"] != prev["page"]:
        if not ended:
            return False
        return prev["x1"] < right - 4 * size or (not skip_indent and l["x0"] - left > 0.8 * size)
    lh = max(prev["y1"] - prev["y0"], 1)
    if l["y0"] < prev["y0"] - lh:  # jumped up: next column
        return ended and prev["x1"] < right - 4 * size
    if l["y0"] - prev["y1"] > 0.45 * lh:  # vertical gap (spaced paragraphs)
        return True
    if not skip_indent and l["x0"] - prev["x0"] > 0.8 * size:  # first-line indent
        return True
    if ended and prev["x1"] < right - 6 * size:  # short last line
        return True
    return False


def build_blocks(pages, body, classify, drop_hashes, use_i, use_b):
    blocks, cur = [], []

    def flush():
        nonlocal cur
        if not cur:
            return
        parts = [(render_runs(l["runs"], use_i, use_b), l["text"]) for l in cur]
        markup = join_parts(parts)
        plain = " ".join(l["text"] for l in cur).strip()
        page = cur[0]["page"]
        if SCENE.match(plain):
            blocks.append(dict(k="p", cls="scene", html="* * *", page=page))
        elif re.search(r"\w", plain):
            cls = "small" if cur[0]["size"] < body * 0.85 else ""
            blocks.append(dict(k="p", cls=cls, html=markup, page=page))
        cur = []

    dropcap, skip = None, 0
    for pno, pg in enumerate(pages):
        lines = [i for i in pg["items"] if i["kind"] == "line"]
        ref = [l for l in lines if abs(l["size"] - body) <= 0.6] or lines
        if ref:
            left = collections.Counter(round(l["x0"]) for l in ref).most_common(1)[0][0]
            xs = sorted(l["x1"] for l in ref)
            right = xs[int(0.9 * (len(xs) - 1))]
        else:
            left, right = 0, pg["W"]

        items = pg["items"]
        for idx, it in enumerate(items):
            if it["kind"] == "img":
                if it["hash"] in drop_hashes:
                    continue
                flush()
                blocks.append(dict(k="img", hash=it["hash"], page=pno))
                continue

            if it["kind"] == "table":
                flush()
                blocks.append(dict(k="table", rows=it["rows"], page=pno))
                continue
            l, t = it, it["text"]
            letters = re.sub(r"\W", "", t)
            if len(letters) == 1 and len(t) <= 3 and letters.isalpha() and l["size"] >= 1.8 * body:
                nxt = next((x for x in items[idx + 1:] if x["kind"] == "line"), None)
                if nxt and nxt["text"][:1].islower():  # a real drop cap, e.g. "T" + "he night..."
                    dropcap = t
                    continue
            force = False
            if dropcap:
                l = dict(l, runs=[[False, False, dropcap, l["size"]]] + l["runs"], text=dropcap + t)
                t, dropcap, skip, force = l["text"], None, 3, True

            hv = classify(l)
            if hv:
                flush()
                lvl, split = hv
                last = blocks[-1] if blocks else None
                if (last and last["k"] == "h" and last["page"] == pno
                        and -0.5 * l["size"] <= l["y0"] - last["y1"] < 2.5 * l["size"]
                        and (last["level"] == lvl
                             or (last["level"] == 1 and CHNUM.match(last["text"])))):
                    sep = " — " if CHNUM.match(last["text"]) else " "
                    last["text"] += sep + t
                    last["y1"] = l["y1"]
                    last["split"] = last["split"] or split
                else:
                    blocks.append(dict(k="h", level=lvl, split=split, text=t, page=pno, y1=l["y1"]))
                skip = 0
                continue

            if cur and (force or new_para(cur[-1], l, left, right, skip > 0)):
                flush()
            if skip > 0:
                skip -= 1
            cur.append(l)
    flush()
    return blocks


# ───────────────────────── chapters ─────────────────────────
def drop_dup_title(grp, title):
    nt = norm(title)
    if not nt:
        return
    for j, b in enumerate(grp[:4]):
        if b["k"] == "h":
            t = norm(b["text"])
            ok = t == nt or (len(nt) >= 4 and len(t) >= 4 and (t in nt or nt in t))
        elif b["k"] == "p":
            ok = norm(plain_of(b["html"])) == nt
        else:
            ok = False
        if ok:
            del grp[j]
            return


def chapters_from_toc(blocks, toc, depth, n):
    starts, seen = [], set()
    for lvl, title, pg in toc:
        if lvl <= depth and 1 <= pg <= n and pg - 1 not in seen:
            seen.add(pg - 1)
            starts.append((pg - 1, title or "Untitled"))
    starts.sort()
    if not starts:
        return []
    out, i = [], 0

    def take(end):
        nonlocal i
        grp = []
        while i < len(blocks) and blocks[i]["page"] < end:
            grp.append(blocks[i])
            i += 1
        return grp

    if starts[0][0] > 0:
        grp = take(starts[0][0])
        if grp:
            out.append(dict(title="Front Matter", blocks=grp))
    for k, (pg, title) in enumerate(starts):
        grp = take(starts[k + 1][0] if k + 1 < len(starts) else n)
        if norm(title) in ("toc", "contents", "table of contents"):
            continue  # dotted-leader page; the reader has its own TOC
        drop_dup_title(grp, title)
        out.append(dict(title=title, blocks=grp))
    return out


def chapters_from_headings(blocks):
    chapters, cur = [], dict(title=None, blocks=[])
    for b in blocks:
        if b["k"] == "h" and b["split"]:
            if not cur["blocks"] and cur["title"]:  # back-to-back headings, e.g. "Part One" / "Chapter 1"
                cur["title"] += " — " + b["text"]
            elif cur["blocks"] or cur["title"]:
                chapters.append(cur)
                cur = dict(title=b["text"], blocks=[])
            else:
                cur["title"] = b["text"]
        else:
            cur["blocks"].append(b)
    chapters.append(cur)
    for c in chapters:
        c["title"] = re.sub(r"\s+", " ", c["title"] or "Front Matter").strip()
    return [c for c in chapters if c["blocks"] or c["title"] != "Front Matter"]


def chapters_by_pages(blocks, n, per):
    out, i = [], 0
    for s in range(0, n, per):
        e = min(s + per, n)
        grp = []
        while i < len(blocks) and blocks[i]["page"] < e:
            grp.append(blocks[i])
            i += 1
        if grp:
            out.append(dict(title=f"Pages {s + 1}–{e}", blocks=grp))
    return out


def auto_depth(toc, n):
    def count(d):
        return len({p for l, _, p in toc if l <= d and 1 <= p <= n})
    for d in (1, 2, 3):
        if count(d) >= 8:
            return d
    return max((1, 2, 3), key=lambda d: (count(d), -d))


def choose_chapters(blocks, toc, depth, n, split, per, mode):
    order = {"auto": ["bm", "head", "pages"], "bookmarks": ["bm", "head", "pages"],
             "headings": ["head", "pages"], "pages": ["pages"]}[split]
    for how in order:
        if how == "bm":
            ch = chapters_from_toc(blocks, toc, depth, n)
            if len(ch) >= 2:
                return ch, "PDF bookmarks"
        elif how == "head":
            if mode != "text":
                continue
            ch = chapters_from_headings(blocks)
            if (3 if split == "auto" else 2) <= len(ch) <= n:
                return ch, "detected headings"
    return chapters_by_pages(blocks, n, per), f"every {per} pages"


# ───────────────────────── EPUB ─────────────────────────
BASE_CSS = """
body { margin: 0; padding: 0; line-height: 1.45; }
h1 { text-align: center; font-size: 1.6em; line-height: 1.2; margin: 2.5em 0 1.5em; page-break-after: avoid; }
h2 { font-size: 1.3em; margin: 1.6em 0 .6em; page-break-after: avoid; }
h3 { font-size: 1.1em; margin: 1.3em 0 .5em; page-break-after: avoid; }
p.scene { text-align: center; text-indent: 0; margin: 1.2em 0; }
p.small { font-size: .85em; }
img { max-width: 100%; height: auto; }
.fig { text-align: center; margin: 1em 0; page-break-inside: avoid; }
.pg { text-align: center; margin: 0; }
table { border-collapse: collapse; width: 100%; font-size: .8em; margin: 1em 0; }
th, td { border: 1px solid #888; padding: .25em .35em; text-align: left; vertical-align: top; text-indent: 0; }
th { font-weight: bold; }
"""
FICTION_CSS = """
p { margin: 0; text-indent: 1.4em; }
h1 + p, h2 + p, h3 + p, p.scene + p, .fig + p { text-indent: 0; }
"""
NONFICTION_CSS = """
p { margin: 0 0 .85em 0; text-indent: 0; }
"""


def block_xhtml(b, img_src):
    k = b["k"]
    if k == "p":
        c = f' class="{b["cls"]}"' if b["cls"] else ""
        return f"<p{c}>{b['html']}</p>"
    if k == "h":
        tag = "h2" if b["level"] <= 2 else "h3"
        text = esc(re.sub(r"\s+", " ", b["text"]).strip())
        return f"<{tag}>{text}</{tag}>"
    if k == "table":
        rows = [[esc(re.sub(r"\s+", " ", clean(c or "")).strip()) for c in r] for r in b["rows"]]
        rows = [r for r in rows if any(r)]
        if not rows:
            return ""
        w = max(len(r) for r in rows)
        out = ["<table>"]
        for i, r in enumerate(rows):
            tag = "th" if i == 0 else "td"
            r = r + [""] * (w - len(r))
            out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>")
        out.append("</table>")
        return "\n".join(out)
    src = img_src(b["hash"])
    if not src:
        return ""
    cls = "pg" if k == "pageimg" else "fig"
    return f'<div class="{cls}"><img src="{src}" alt=""/></div>'


def build_epub(chapters, store, meta, cover, style, page_images):
    book = epub.EpubBook()
    book.set_identifier("urn:uuid:" + str(uuid.uuid4()))
    book.set_title(meta["title"])
    book.set_language(meta["lang"])
    book.add_author(meta["author"])
    if cover:
        book.set_cover("cover.jpg", cover)
    css = epub.EpubItem(uid="css", file_name="style.css", media_type="text/css",
                        content=BASE_CSS + (FICTION_CSS if style == "fiction" else NONFICTION_CSS))
    book.add_item(css)

    registry = {}

    def img_src(h):
        if h in registry:
            return registry[h]
        got = prepare_image(*store[h])
        if not got:
            registry[h] = None
            return None
        data, ext, mt = got
        name = f"images/img_{len(registry) + 1:05d}.{ext}"
        book.add_item(epub.EpubItem(uid=f"img{len(registry) + 1}", file_name=name,
                                    media_type=mt, content=data))
        registry[h] = name
        return name

    items = []
    for i, ch in enumerate(chapters, 1):
        title = re.sub(r"\s+", " ", ch["title"]).strip() or f"Section {i}"
        parts = [] if page_images else [f"<h1>{esc(title)}</h1>"]
        parts += [x for x in (block_xhtml(b, img_src) for b in ch["blocks"]) if x]
        if not parts:
            parts = ["<p></p>"]
        c = epub.EpubHtml(title=title, file_name=f"ch_{i:03d}.xhtml", lang=meta["lang"])
        c.content = "\n".join(parts)
        c.add_item(css)
        book.add_item(c)
        items.append(c)

    book.toc = items
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = (["cover"] if cover else []) + ["nav"] + items

    tmp = tempfile.NamedTemporaryFile(suffix=".epub", delete=False)
    tmp.close()
    try:
        epub.write_epub(tmp.name, book, {})
        with open(tmp.name, "rb") as f:
            return f.read()
    finally:
        os.remove(tmp.name)


# ───────────────────────── pipeline ─────────────────────────
def looks_scanned(doc):
    n = len(doc)
    idx = list(range(0, n, max(1, n // 30)))[:30]
    empty = sum(1 for i in idx if len(doc[i].get_text("text").strip()) < 25)
    return empty / max(len(idx), 1) >= 0.7


def convert(doc, o, progress):
    n = len(doc)
    mode = o["mode"] if o["mode"] != "auto" else ("images" if o["scanned"] else "text")
    store, blocks = {}, []

    if mode == "images":
        for p in range(n):
            store[f"page{p}"] = (pix_jpeg(doc[p].get_pixmap(dpi=o["dpi"]), 70), "jpg")
            blocks.append(dict(k="pageimg", hash=f"page{p}", page=p))
            progress(0.7 * (p + 1) / n, f"Rendering page {p + 1} of {n}…")
    else:
        pages, store, img_pages = extract_pages(
            doc, o["images"], o["sort"], lambda f, m: progress(0.55 * f, m), o["tables"])
        if not any(True for _ in lines_of(pages)):
            raise ValueError("No selectable text found. This looks like a scanned PDF — "
                             "use “Page images” mode.")
        body = body_size(pages)
        if o["clean"]:
            strip_furniture(pages, body)
        ital, bold = style_ratios(pages)
        use_i, use_b = ital <= 0.5, bold <= 0.5
        drop = {h for h, s in img_pages.items() if len(s) >= 3 and n >= 6}
        progress(0.6, "Rebuilding paragraphs and headings…")
        classify = make_classifier(pages, body, n, no_bold=not use_b)
        blocks = build_blocks(pages, body, classify, drop, use_i, use_b)

    try:
        toc = [(l, clean(t).strip(), p) for l, t, p in doc.get_toc()]
    except Exception:
        toc = []
    depth = o["depth"] or auto_depth(toc, n)
    progress(0.75, "Splitting into chapters…")
    chapters, how = choose_chapters(blocks, toc, depth, n, o["split"], o["per"], mode)
    if not chapters:
        raise ValueError("Nothing to convert — the PDF seems to be empty.")

    cover = None
    try:
        if o["cover_upload"] is not None:
            cover = to_jpeg(o["cover_upload"].getvalue())
        elif o["cover_first"]:
            cover = pix_jpeg(doc[0].get_pixmap(dpi=100), 85)
    except Exception:
        cover = None

    progress(0.85, "Packing EPUB…")
    data = build_epub(chapters, store, o["meta"], cover, o["style"], mode == "images")
    progress(1.0, "Done")
    return dict(data=data, chapters=[c["title"] for c in chapters], how=how, mode=mode)


# ───────────────────────── UI ─────────────────────────
def main():
    st.set_page_config(page_title="PDF → EPUB", page_icon="📖")
    st.title("📖 PDF → EPUB")
    st.caption("Reflowable EPUBs for Google Play Books — fiction and non-fiction.")

    up = st.file_uploader("Upload a PDF", type=["pdf"])
    if not up:
        st.info("Pick a PDF to get started.")
        return
    try:
        doc = fitz.open(stream=up.getvalue(), filetype="pdf")
    except Exception as e:
        st.error(f"Couldn't open that PDF: {e}")
        return
    if doc.needs_pass:
        pw = st.text_input("This PDF is password-protected", type="password")
        if not pw or not doc.authenticate(pw):
            st.warning("Enter the correct password to continue.")
            return

    n = len(doc)
    fkey = f"{up.name}-{up.size}"
    scanned = looks_scanned(doc)
    try:
        toc = [(l, t, p) for l, t, p in doc.get_toc()]
    except Exception:
        toc = []
    meta0 = doc.metadata or {}

    st.write(f"**{n} pages** · {len(toc)} bookmarks")
    if scanned:
        st.warning("This looks like a scanned PDF (no selectable text). Auto mode will use "
                   "page images — text-based EPUB would need OCR first (e.g. `ocrmypdf`).")

    mt = meta0.get("title") or ""
    if not mt.strip() or re.search(r"\.(com|info|net|org)\b|[_]", mt):
        mt = nice_title(os.path.splitext(up.name)[0])
    title = st.text_input("Title", mt, key=f"t{fkey}")
    author = st.text_input("Author", meta0.get("author") or "Unknown", key=f"a{fkey}")
    lang = st.text_input("Language code", "en", help="en, id, es, fr, de, …", key=f"l{fkey}")
    kind = st.radio("Book type", ["Fiction", "Non-fiction"], horizontal=True,
                    help="Fiction: indented paragraphs like a printed novel. "
                         "Non-fiction: spaced paragraphs.")

    with st.expander("Advanced options"):
        mode = st.selectbox("Conversion mode", ["Auto", "Reflowable text", "Page images"],
                            help="Page images keeps the exact PDF look (scanned books, comics, "
                                 "tables, math) but text can't be resized.")
        split = st.selectbox("Chapter detection",
                             ["Auto", "PDF bookmarks", "Detected headings", "Every N pages"])
        per = st.number_input("Pages per section (fallback / 'Every N pages')", 5, 200, 20)
        depth = 0
        if toc:
            depth = st.select_slider("Bookmark depth", [1, 2, 3], value=auto_depth(toc, n))
        images = st.checkbox("Keep images / figures", True)
        clean_hf = st.checkbox("Remove headers, footers & page numbers", True)
        tables = st.checkbox("Detect tables (slower, keeps tables as real tables)", True)
        sort = st.checkbox("Sort text by position (try if the text order is scrambled)", False)
        dpi = st.slider("Page-image quality (dpi)", 80, 200, 130)
        cover_first = st.checkbox("Use first page as cover", True)
        cover_upload = st.file_uploader("…or upload a cover image", type=["jpg", "jpeg", "png"])

    if st.button("Convert to EPUB", type="primary", use_container_width=True):
        o = dict(
            mode={"Auto": "auto", "Reflowable text": "text", "Page images": "images"}[mode],
            split={"Auto": "auto", "PDF bookmarks": "bookmarks", "Detected headings": "headings",
                   "Every N pages": "pages"}[split],
            per=int(per), depth=depth, images=images, tables=tables, clean=clean_hf, sort=sort, dpi=dpi,
            cover_first=cover_first, cover_upload=cover_upload, scanned=scanned,
            style="fiction" if kind == "Fiction" else "nonfiction",
            meta=dict(title=title.strip() or "Untitled", author=author.strip() or "Unknown",
                      lang=lang.strip() or "en"))
        bar = st.progress(0.0, text="Starting…")
        try:
            res = convert(doc, o, lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
            safe = re.sub(r"[^\w\-. ]+", "", o["meta"]["title"]).strip() or "book"
            res["name"] = safe + ".epub"
            res["key"] = fkey
            st.session_state["result"] = res
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"Conversion failed: {e}")
        bar.empty()

    res = st.session_state.get("result")
    if res and res["key"] == fkey:
        st.success(f"Done — {len(res['chapters'])} chapters (split by {res['how']}).")
        st.download_button("⬇️ Download EPUB", res["data"], file_name=res["name"],
                           mime="application/epub+zip", use_container_width=True)
        with st.expander("Chapters"):
            for i, t in enumerate(res["chapters"], 1):
                st.write(f"{i}. {t}")
        st.caption("Send the file to your phone, then in Play Books: Library → Upload, "
                   "or open it from Files with Play Books.")


main()
