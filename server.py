"""
DocMind - Multimodal RAG (text + tables + images + diagrams) for low-resource laptops.

Pipeline:
  PDF -> PyMuPDF (text, embedded images, vector diagrams)
      -> pdfplumber (tables, kept as structured markdown)
      -> moondream via Ollama (captions for images/diagrams)
      -> ChromaDB (embeddings) + BM25  -> hybrid retrieval
      -> CrossEncoder rerank  (baseline)
         or Logistic Regression relevance reranker (USE_LOGISTIC_RERANKING = True)
      -> Llama 3.2 answer with page references (+ vision model for diagram questions)

Phase 1 fixes in this version:
  1. Router: casual check runs first; short "yes / go on" replies are context-aware.
     Self-test:  python server.py --test-router
  2. Page-specific diagram/table selection (the requested page's figures come first).
  3. Vector diagrams: no longer skipped on pages with tables/images; several per page.
  4. Tables: borderless fallback, safer headers, ragged-row padding. Images: fewer false drops.
  5. No evidence -> no invented answer (missing page / figure / low relevance are reported).

ML integration:
  Machine Learning-Based Relevance Reranking for Hybrid Retrieval.
  hybrid_retrieve() can order the (unchanged) candidate pool with a trained Logistic Regression
  relevance model (ml_relevance.score_pairs). The CrossEncoder is still run in both modes so
  the evidence threshold (RELEVANCE_FLOOR) keeps working on CrossEncoder logits.

Setup:
  pip install pymupdf pdfplumber pillow
  ollama pull llama3.2
  ollama pull moondream      # ~1.7 GB, the lightest useful vision model
"""
import os
import re
import shutil
import sys
import time
import uuid


import chromadb
import fitz  # PyMuPDF
import nltk
import ollama
import pdfplumber
from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from ml_relevance import score_pairs  # Logistic Regression relevance model (trained_models/)

from nltk.tokenize import sent_tokenize  # data files are checked later, after the self-test

# ----------------------------------------------------------------------------
# Config (tuned for 8 GB RAM / 2 GB VRAM)
# ----------------------------------------------------------------------------
TEXT_MODEL = "llama3.2"
VISION_MODEL = "moondream"          # small; swap to "llava-phi3" for better (slower) captions
MAX_IMAGES_PER_DOC = 25             # caps captioning time at upload (was 15)
MIN_IMAGE_SIDE = 80                 # ignore icons / bullets (was 120, which dropped small diagrams)
MAX_IMAGE_ASPECT = 8                # ignore thin banners / rules (long side / short side)
MAX_IMAGE_SIDE = 768                # downscale before sending to the vision model

# Vector diagrams (shapes drawn directly in the PDF)
MIN_DRAWINGS_FOR_DIAGRAM = 15       # shapes inside ONE cluster => probably a diagram
MIN_DIAGRAM_SIDE = 60               # PDF points; ignore tiny clusters
MIN_DIAGRAM_AREA_FRAC = 0.03        # cluster must cover >= 3% of the page
DIAGRAM_PAD = 8                     # padding (points) so labels at the edges are not cut off
MAX_DIAGRAMS_PER_PAGE = 3

TEXT_CHUNK_CHARS = 500
TABLE_ROWS_PER_CHUNK = 15
MAX_CAPTION_DISTANCE = 100          # PDF points between an object and its caption

# Evidence check: if the best reranker score is below this and the user did not point at a
# specific page/figure/table, the app says it found nothing instead of guessing.
# ms-marco CrossEncoder logits: clearly relevant is usually > 0, unrelated is around -8 to -11.
# The value is returned as "best_score" in /ask so you can tune it on your own PDFs.
RELEVANCE_FLOOR = -7.0

# False -> baseline: candidates are ordered by the CrossEncoder.
# True  -> candidates are ordered by Logistic Regression relevance probabilities.
# Either way best_score stays the CrossEncoder's best logit (RELEVANCE_FLOOR depends on it).
USE_LOGISTIC_RERANKING = False

USE_HYDE = True                     # set False for faster answers
CHECK_FAITHFULNESS = True           # set False for faster answers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MEDIA_DIR = os.path.join(BASE_DIR, "media_cache")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MEDIA_DIR, exist_ok=True)

# Words that suggest the user wants to SEE something. "table" is deliberately NOT here:
# tables are indexed as structured text, so they never need the vision model.
VISUAL_INTENT = re.compile(
    r"\b(diagram|figure|fig\.?|chart|graph|image|picture|illustration|flowchart|"
    r"plot|visual|screenshot|architecture|drawing|shown|depict|looks? like|show me)\b", re.I
)
TABLE_INTENT = re.compile(r"\b(tables?|tabular)\b", re.I)
# Narrower: words that really mean "a picture must exist" (used for the missing-diagram notice)
DIAGRAM_INTENT = re.compile(
    r"\b(diagram|figure|fig\.?|chart|graph|image|picture|illustration|flowchart|plot|"
    r"drawing|screenshot)\b", re.I
)
PAGE_REF = re.compile(r"\bpage\s*(?:no\.?|number|#)?\s*(\d+)\b", re.I)
# "Figure 3", "Fig. 3", "Diagram 2", "Chart 4" / "Table 2" mentioned by the user
FIG_REF = re.compile(r"\b(figure|fig\.?|diagram|chart)\s*(\d+)\b", re.I)
TABLE_REF = re.compile(r"\btable\s*(\d+)\b", re.I)
# Caption blocks in the PDF itself, e.g. "Figure 3: System architecture", "Table 2. Results"
CAPTION_RE = re.compile(r"^(Figure|Fig\.?|Diagram|Chart|Table)\s*(\d+)\s*([\.:\-–—])?[^\n]{0,150}", re.I)

# ----------------------------------------------------------------------------
# Rule-based, context-aware question router
# ----------------------------------------------------------------------------
# DIRECT only if the WHOLE message is casual chat. Everything else is RETRIEVE.
# The casual check runs before anything else, so "What are you?" is not mistaken for a
# document question.
_CASUAL_PHRASES = [
    r"hi+", r"hello+", r"hey+", r"hiya", r"yo", r"howdy", r"sup",
    r"good\s+(?:morning|afternoon|evening|night)",
    r"how\s+are\s+(?:you|u)(?:\s+doing)?(?:\s+today)?",
    r"how(?:'|’)?s\s+it\s+going", r"how\s+is\s+it\s+going",
    r"what(?:'|’)?s\s+up",
    r"nice\s+to\s+meet\s+you",
    r"thanks?(?:\s+(?:a\s+lot|so\s+much|very\s+much))?",
    r"thank\s+(?:you|u)(?:\s+(?:so|very))?(?:\s+much)?(?:\s+a\s+lot)?",
    r"thx", r"ty", r"cheers", r"appreciate\s+it",
    r"ok(?:ay)?", r"cool", r"great", r"nice", r"awesome", r"perfect",
    r"got\s+it", r"i\s+see", r"understood", r"alright",
    r"yes", r"yeah", r"yep", r"yup", r"sure", r"no", r"nope",
    r"bye+", r"goodbye", r"see\s+(?:you|ya)(?:\s+later)?", r"take\s+care",
    r"who\s+are\s+you", r"what\s+are\s+you", r"what\s+can\s+you\s+do",
    r"are\s+you\s+(?:there|a\s+bot|an\s+ai)",
    r"you(?:'|’)?re\s+welcome", r"no\s+problem",
]
_CASUAL_ALT = "|".join(_CASUAL_PHRASES)
# The separator (or end of string) after each phrase is mandatory, which keeps matching linear.
CASUAL_ONLY_RE = re.compile(
    rf"^\s*(?:(?:{_CASUAL_ALT})(?:\s*[,;.!?&]+\s*|\s+and\s+|\s+|$))+$", re.I
)

# Short replies that CONTINUE the previous document answer ("yes", "go on", "tell me more").
# They are only treated as follow-ups when the previous turn used retrieval.
FOLLOWUP_RE = re.compile(
    r"^\s*(?:yes(?:\s+please)?|yeah|yep|yup|sure|please|go\s+on|go\s+ahead|continue|more|"
    r"tell\s+me\s+more|elaborate|explain\s+more|ok(?:ay)?\s+go\s+on)\s*[.!]*\s*$", re.I
)
# Follow-ups that point back at the diagram shown in the previous answer
# ("what does the arrow mean?", "explain this diagram again").
VISUAL_FOLLOWUP_RE = re.compile(
    r"\b(?:(?:this|that|the\s+same|the\s+above|the\s+previous|the\s+last)\s+"
    r"(?:diagram|figure|image|picture|chart|graph|flowchart|drawing|illustration)"
    r"|(?:the|its|each|every)\s+(?:arrows?|nodes?|edges?|labels?|boxes|box|axis|axes|"
    r"legend|colou?rs?))\b", re.I
)


def needs_retrieval(query, history=None):
    """True -> RETRIEVE (search the PDF).  False -> DIRECT (casual chat)."""
    text = (query or "").strip()
    if not text:
        return False
    last = history[-1] if history else None
    # Context-aware: "yes" / "go on" right after a document answer continues that answer.
    if last and last.get("retrieved") and FOLLOWUP_RE.match(text):
        return True
    # Explicit references to the document are always RETRIEVE.
    if PAGE_REF.search(text) or FIG_REF.search(text) or TABLE_REF.search(text):
        return True
    # Pure small talk is DIRECT.
    if len(text) <= 60 and CASUAL_ONLY_RE.match(text):
        return False
    # Default: assume it is about the document.
    return True


def _selftest_router():
    on_doc = [{"question": "q", "answer": "a", "retrieved": True}]
    off_doc = [{"question": "q", "answer": "a", "retrieved": False}]
    cases = [
        ("Hello", None, False), ("How are you?", None, False), ("Thank you", None, False),
        ("Hello, thanks!", None, False), ("What are you?", None, False),
        ("Explain UCS from page 3", None, True),
        ("What is the shortest path in the diagram?", None, True),
        ("Explain the table on page 4", None, True),
        ("What is uniform cost search", None, True),
        ("Show me Figure 2", None, True),
        ("yes", [], False), ("yes", off_doc, False), ("yes", on_doc, True),
        ("go on", on_doc, True), ("thanks", on_doc, False), ("ok", on_doc, False),
    ]
    failed = 0
    for msg, hist, expected in cases:
        got = needs_retrieval(msg, hist)
        flag = "ok  " if got == expected else "FAIL"
        failed += got != expected
        print(f"[{flag}] {msg!r:50} -> {'RETRIEVE' if got else 'DIRECT'}")
    print("All router tests passed." if not failed else f"{failed} router test(s) failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__" and "--test-router" in sys.argv:
    _selftest_router()  # exits here: no NLTK download, no model loading, no Flask


def _ensure_nltk_data():
    """Download the sentence tokenizer data only if it is not already installed,
    so a normal start-up needs no network access once it has been fetched."""
    for package, path in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


_ensure_nltk_data()

app = Flask(__name__)

print("Loading models... this may take a moment.")
MODEL = SentenceTransformer("all-MiniLM-L6-v2")
RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Models loaded.")

state = {
    "items": [],          # every indexed piece: text / table / image
    "collection": None,
    "bm25": None,
    "chat_history": [],   # {question, answer, resolved, retrieved}
    "last_images": [],    # for follow-up questions about the last diagram shown
    "total_pages": 0,
}

client = chromadb.Client()


class UploadCancelled(BaseException):
    """Raised inside process_pdf when the user cancels an upload.
    BaseException on purpose, so the per-page `except Exception` blocks don't swallow it."""


# Progress of the document currently being processed (read by /progress)
job = {"active": False, "id": "", "stage": "", "current": 0, "total": 0}
cancelled_ids = set()


def reset_document_state():
    state.update(items=[], collection=None, bm25=None, chat_history=[], last_images=[],
                 total_pages=0)


# ----------------------------------------------------------------------------
# Vision helpers
# ----------------------------------------------------------------------------
def prepare_image(path):
    """Downscale in place so the vision model stays light on RAM."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        img.save(path, "PNG")


def describe_image(path):
    prompt = ("Describe this image or diagram in detail. List any visible text, labels, "
              "components, axes, and how the parts are connected or related.")
    try:
        r = ollama.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [path]}],
            keep_alive=0,  # unload right after use so RAM is free for Llama 3.2
        )
        return r["message"]["content"].strip()
    except Exception as e:
        print(f"[vision] caption failed: {e}")
        return "Image or diagram (no automatic description available)."


def ask_vision(path, question):
    prompt = (f"Look at this image carefully and answer the question about it.\n"
              f"Question: {question}\nAnswer in a few clear sentences.")
    try:
        r = ollama.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [path]}],
            keep_alive=0,
        )
        return r["message"]["content"].strip()
    except Exception as e:
        print(f"[vision] question failed: {e}")
        return ""


# ----------------------------------------------------------------------------
# Document processing
# ----------------------------------------------------------------------------
TEXT_TABLE_SETTINGS = {  # for borderless tables (no ruling lines)
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "min_words_vertical": 2,
    "min_words_horizontal": 2,
}


def _clean_cell(c):
    return (c or "").replace("\n", " ").replace("|", "\\|").strip()


def table_to_markdown_chunks(table):
    """pdfplumber table -> markdown chunks (long tables split, header repeated).
    - rows are padded to the same width, empty columns dropped
    - the first row is used as the header only if it looks like one; otherwise 'Col N' headers"""
    rows = [[_clean_cell(c) for c in row] for row in table if row]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    rows = [[r[j] for j in keep] for r in rows]
    if len(rows[0]) < 2:
        return []

    first = rows[0]
    looks_like_header = all(first) and len(set(first)) == len(first)
    if looks_like_header:
        header, body = first, rows[1:]
    else:
        header, body = [f"Col {i + 1}" for i in range(len(first))], rows

    head_md = "| " + " | ".join(header) + " |\n| " + " | ".join("---" for _ in header) + " |\n"
    chunks = []
    for i in range(0, len(body), TABLE_ROWS_PER_CHUNK):
        part = body[i:i + TABLE_ROWS_PER_CHUNK]
        chunks.append(head_md + "\n".join("| " + " | ".join(r) + " |" for r in part))
    return chunks


def chunk_page_text(text):
    sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
    chunks, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) > TEXT_CHUNK_CHARS:
            chunks.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        chunks.append(current)
    return chunks


def save_pixmap(pix):
    name = f"{uuid.uuid4().hex}.png"
    path = os.path.join(MEDIA_DIR, name)
    pix.save(path)
    return name, path


def norm_label(kind, num):
    kind = kind.lower().rstrip(".")
    kind = "figure" if kind == "fig" else kind
    return f"{kind} {num}"


def find_captions(page):
    """Caption blocks on a page with their positions: 'Figure 3: ...', 'Table 2. ...'."""
    captions = []
    for block in page.get_text("blocks"):
        if block[6] != 0:  # text blocks only
            continue
        text = block[4].strip()
        m = CAPTION_RE.match(text)
        if not m:
            continue
        if not m.group(3) and len(text) > 200:  # body sentence like "Figure 3 shows ..."
            continue
        captions.append({"label": norm_label(m.group(1), m.group(2)),
                         "text": " ".join(m.group(0).split()),
                         "rect": fitz.Rect(block[:4])})
    return captions


def pick_caption(captions, rect, want_table, used):
    """Nearest unused caption above/below the object; falls back to page order if no position."""
    candidates = [c for c in captions
                  if id(c) not in used and c["label"].startswith("table") == want_table]
    if not candidates:
        return None
    if rect is None:
        best = candidates[0]
    else:
        def dist(c):
            if rect.intersects(c["rect"]):
                return 0
            return min(abs(c["rect"].y0 - rect.y1), abs(rect.y0 - c["rect"].y1))
        best = min(candidates, key=dist)
        if dist(best) > MAX_CAPTION_DISTANCE:
            return None
    used.add(id(best))
    return best


def make_image_item(page_no, name, kind, vision_caption, cap):
    """Combine the PDF's own caption (if any) with the vision model's description."""
    text = f"{kind} on page {page_no}: {vision_caption}"
    if cap:
        text = f"{cap['text']} | {text}"
    return {"type": "image", "page": page_no, "image": name,
            "label": cap["label"] if cap else "", "text": text}


def index_tables(plumber_page, page_no, captions, used, items, table_rects,
                 settings=None, require_caption=False):
    """Extract tables from one pdfplumber page into items. Returns True if any were added.
    require_caption=True is used with the borderless 'text' strategy to avoid false positives:
    a detected region only counts if it sits next to a 'Table N' caption."""
    found = False
    tables = plumber_page.find_tables(settings) if settings else plumber_page.find_tables()
    for table in tables:
        data = table.extract()
        if require_caption and len(data) < 3:
            continue
        chunks = table_to_markdown_chunks(data)
        if not chunks:
            continue
        rect = fitz.Rect(table.bbox)
        cap = pick_caption(captions, rect, True, used)
        if require_caption and not cap:
            continue
        found = True
        table_rects.append(rect)
        prefix = f"{cap['text']}\n" if cap else ""
        for md in chunks:
            items.append({"type": "table", "page": page_no,
                          "label": cap["label"] if cap else "", "text": prefix + md})
    return found


def _overlap_fraction(a, b):
    """Share of rectangle a that is covered by rectangle b."""
    inter = a & b
    if inter.is_empty or a.get_area() <= 0:
        return 0.0
    return inter.get_area() / a.get_area()


def find_vector_diagrams(page, table_rects, image_rects):
    """Find diagram regions made of vector shapes. Drawings are clustered by proximity, so one
    page can yield several diagrams. Clusters that are really tables or embedded images
    are skipped."""
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    if not drawings:
        return []

    page_area = page.rect.get_area()
    try:
        clusters = page.cluster_drawings(drawings=drawings)
    except Exception:  # older PyMuPDF: fall back to one box around everything
        union = fitz.Rect(drawings[0]["rect"])
        for d in drawings[1:]:
            union |= fitz.Rect(d["rect"])
        clusters = [union]

    found = []
    for cl in clusters:
        cl = fitz.Rect(cl) & page.rect
        if cl.is_empty or cl.width < MIN_DIAGRAM_SIDE or cl.height < MIN_DIAGRAM_SIDE:
            continue
        if cl.get_area() < MIN_DIAGRAM_AREA_FRAC * page_area:
            continue
        if any(_overlap_fraction(cl, r) > 0.5 for r in list(table_rects) + list(image_rects)):
            continue
        shapes = 0
        for d in drawings:
            r = d["rect"]
            if cl.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)):
                shapes += max(1, len(d.get("items", [])))
        if shapes < MIN_DRAWINGS_FOR_DIAGRAM:
            continue
        padded = fitz.Rect(cl.x0 - DIAGRAM_PAD, cl.y0 - DIAGRAM_PAD,
                           cl.x1 + DIAGRAM_PAD, cl.y1 + DIAGRAM_PAD) & page.rect
        found.append((shapes, padded))

    found.sort(key=lambda t: t[0], reverse=True)
    top = [r for _, r in found[:MAX_DIAGRAMS_PER_PAGE]]
    return sorted(top, key=lambda r: r.y0)  # reading order


def process_pdf(pdf_path, on_progress=None, should_cancel=None):
    """Return a list of items: {type, page, text, label, image(optional)}.
    on_progress(message, current_page, total_pages) and should_cancel() are optional hooks."""
    total_pages = 0

    def step(message, current=0):
        if should_cancel and should_cancel():
            raise UploadCancelled()
        if on_progress:
            on_progress(message, current, total_pages)

    shutil.rmtree(MEDIA_DIR, ignore_errors=True)
    os.makedirs(MEDIA_DIR, exist_ok=True)

    items = []
    image_count = 0
    seen_xrefs = set()

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    with pdfplumber.open(pdf_path) as plumber_pdf:
        for page_index in range(len(doc)):
            page_no = page_index + 1
            page = doc[page_index]
            step(f"Reading page {page_no} of {total_pages}", page_no)
            captions = find_captions(page)
            used = set()
            table_rects, image_rects = [], []

            # ---- Tables (pdfplumber), matched to "Table N" captions by position ----
            page_has_table = False
            plumber_page = plumber_pdf.pages[page_index]
            try:
                page_has_table = index_tables(plumber_page, page_no, captions, used,
                                              items, table_rects)
            except Exception as e:
                print(f"[table] page {page_no}: {e}")
            # Borderless tables: only if a "Table N" caption is still unmatched on this page
            if any(c["label"].startswith("table") and id(c) not in used for c in captions):
                try:
                    if index_tables(plumber_page, page_no, captions, used, items, table_rects,
                                    settings=TEXT_TABLE_SETTINGS, require_caption=True):
                        page_has_table = True
                except Exception as e:
                    print(f"[table-text] page {page_no}: {e}")

            # ---- Text (PyMuPDF) ----
            for chunk in chunk_page_text(page.get_text()):
                items.append({"type": "text", "page": page_no, "label": "", "text": chunk})

            # ---- Embedded images ----
            for img_info in page.get_images(full=True):
                if image_count >= MAX_IMAGES_PER_DOC:
                    break
                xref = img_info[0]
                try:
                    rects = page.get_image_rects(xref)
                    if rects:
                        image_rects.extend(rects)  # so vector detection ignores them
                except Exception:
                    rects = []
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    short, long_ = sorted((pix.width, pix.height))
                    if short < MIN_IMAGE_SIDE or long_ / max(short, 1) > MAX_IMAGE_ASPECT:
                        continue
                    name, path = save_pixmap(pix)
                    prepare_image(path)
                    step(f"Describing an image on page {page_no} (this can take a while)", page_no)
                    vision_caption = describe_image(path)
                    cap = pick_caption(captions, rects[0] if rects else None, False, used)
                    items.append(make_image_item(page_no, name, "Image", vision_caption, cap))
                    image_count += 1
                except Exception as e:
                    print(f"[image] page {page_no}: {e}")

            # ---- Vector diagrams (flowcharts, graphs, plots drawn with shapes) ----
            # No longer skipped on pages with tables or embedded images; up to 3 per page.
            if image_count < MAX_IMAGES_PER_DOC:
                try:
                    for rect in find_vector_diagrams(page, table_rects, image_rects):
                        if image_count >= MAX_IMAGES_PER_DOC:
                            break
                        pix = page.get_pixmap(clip=rect, dpi=110)
                        name, path = save_pixmap(pix)
                        prepare_image(path)
                        step(f"Describing a diagram on page {page_no} (this can take a while)", page_no)
                        vision_caption = describe_image(path)
                        cap = pick_caption(captions, rect, False, used)
                        items.append(make_image_item(page_no, name, "Diagram",
                                                     vision_caption, cap))
                        image_count += 1
                except Exception as e:
                    print(f"[diagram] page {page_no}: {e}")
    doc.close()
    return items


# ----------------------------------------------------------------------------
# Indexing
# ----------------------------------------------------------------------------
def build_collection(items):
    texts = [it["text"] for it in items]
    embeddings = MODEL.encode(texts)
    try:
        client.delete_collection(name="my_docs")
    except Exception:
        pass
    collection = client.create_collection(name="my_docs")
    collection.add(
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"type": it["type"], "page": it["page"]} for it in items],
        ids=[f"item_{i}" for i in range(len(items))],
    )
    return collection


def build_bm25_index(items):
    return BM25Okapi([it["text"].lower().split() for it in items])


# ----------------------------------------------------------------------------
# LLM helpers
# ----------------------------------------------------------------------------
def llm(prompt):
    r = ollama.chat(model=TEXT_MODEL, messages=[{"role": "user", "content": prompt}])
    return r["message"]["content"]


def generate_hypothetical_answer(query):
    return llm(f"""Write a short, plausible-sounding paragraph that could answer the following question.
It's okay if some details are made up — this is just for search purposes.

Question: {query}

Hypothetical answer:""")


def check_faithfulness_llm(answer, context):
    return llm(f"""You are checking whether an answer is fully supported by a given context.

Context:
{context}

Answer to check:
{answer}

Does every claim in the answer follow directly from the context, with no invented facts?
Reply with exactly one word: YES or NO.
If NO, on a second line, briefly state which part is not supported.""")


def resolve_query(query, history):
    if not history:
        return query
    history_text = ""
    for turn in history[-3:]:
        history_text += f"Q: {turn['question']}\nA: {turn['answer']}\n\n"
    return llm(f"""Given this recent conversation history:

{history_text}

Rewrite the following follow-up question so it's fully self-contained and clear on its own,
resolving any pronouns or references to the conversation above. If it's already clear, return it unchanged.

Follow-up question: {query}

Rewritten question:""").strip()


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def hybrid_retrieve(resolved_query, hypothetical, k=6):
    """Returns (top_k_indices, all_ranked_indices, best_rerank_score).

    best_score is ALWAYS the CrossEncoder's best logit, so RELEVANCE_FLOOR stays valid.
    When USE_LOGISTIC_RERANKING is True, the Logistic Regression probabilities are used
    only to ORDER the same candidate pool."""
    items, collection, bm25 = state["items"], state["collection"], state["bm25"]
    n = len(items)

    search_text = hypothetical or resolved_query

    t0 = time.perf_counter()
    q_emb = MODEL.encode([search_text]).tolist()
    print(f"[timing] Query embedding: {time.perf_counter() - t0:.3f}s")

    t0 = time.perf_counter()
    sem = collection.query(query_embeddings=q_emb, n_results=min(10, n))
    print(f"[timing] ChromaDB search: {time.perf_counter() - t0:.3f}s")
    semantic_idx = [int(i.split("_")[1]) for i in sem["ids"][0]]

    t0 = time.perf_counter()
    scores = bm25.get_scores(resolved_query.lower().split())
    bm25_idx = [i for i in sorted(range(n), key=lambda i: scores[i], reverse=True)[:10]
            if scores[i] > 0]
    print(f"[timing] BM25 search: {time.perf_counter() - t0:.3f}s")

    combined = list(dict.fromkeys(semantic_idx + bm25_idx))  # dedupe, keep order
    if not combined:
        return [], [], float("-inf")

    # CrossEncoder scores: always computed (baseline ranking + evidence threshold)
    pairs = [[resolved_query, items[i]["text"]] for i in combined]
    rerank_scores = RERANKER.predict(pairs)
    ce_order = sorted(zip(rerank_scores, combined), reverse=True)
    best_score = float(ce_order[0][0])      # stays a CrossEncoder logit
    ranked = [i for _, i in ce_order]       # baseline ranking

    if USE_LOGISTIC_RERANKING:
        try:
            docs = [items[i]["text"] for i in combined]
            lr_probs = score_pairs(resolved_query, docs)
            print(f"[lr-rerank] Successfully scored {len(lr_probs)} candidates")
            if len(lr_probs) == len(combined):
                lr_order = sorted(zip(lr_probs, combined), reverse=True)
                
                print("[lr-rerank] Top 5:")
                for prob, idx in lr_order[:5]:
                  print(f"Score: {prob:.4f} | Chunk: {idx} | {items[idx]['text'][:150]}")
                ranked = [i for _, i in lr_order]
            else:
                print("[lr-rerank] unexpected output length; using CrossEncoder order")
        except Exception as e:
            print(f"[lr-rerank] failed, using CrossEncoder order: {e}")

    return ranked[:k], ranked, best_score


def rank_by_relevance(query, idx_list, items):
    """Order a list of item indices by reranker score against the query."""
    if len(idx_list) < 2:
        return list(idx_list)
    scores = RERANKER.predict([[query, items[i]["text"]] for i in idx_list])
    return [i for _, i in sorted(zip(scores, idx_list), reverse=True)]


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/media/<path:filename>")
def media(filename):
    return send_from_directory(MEDIA_DIR, filename)


@app.route("/upload", methods=["POST"])
def upload():
    if job["active"]:
        return jsonify({"message": "Another document is still being processed. "
                                   "Please wait or cancel it first."}), 409

    file = request.files["file"]
    upload_id = request.form.get("upload_id", "")
    pdf_path = os.path.join(UPLOAD_DIR, "current.pdf")
    file.save(pdf_path)

    if upload_id in cancelled_ids:  # cancelled while the file was still arriving
        cancelled_ids.discard(upload_id)
        return jsonify({"message": "Upload cancelled.", "cancelled": True})

    job.update(active=True, id=upload_id, stage="Starting", current=0, total=0)
    reset_document_state()  # the previous document is being replaced

    def on_progress(message, current, total):
        job.update(stage=message, current=current, total=total)

    def should_cancel():
        return upload_id in cancelled_ids

    try:
        items = process_pdf(pdf_path, on_progress, should_cancel)
        if not items:
            return jsonify({"message": "No readable content found in this PDF "
                                       "(scanned PDFs need OCR, which is not included)."}), 400

        on_progress("Building the search index", job["total"], job["total"])
        collection = build_collection(items)
        bm25 = build_bm25_index(items)
        if should_cancel():
            raise UploadCancelled()

        state.update(items=items, collection=collection, bm25=bm25,
                     chat_history=[], last_images=[], total_pages=job["total"])

        counts = {t: sum(1 for it in items if it["type"] == t) for t in ("text", "table", "image")}
        return jsonify({
            "message": (f"Document indexed — {counts['text']} text chunks, "
                        f"{counts['table']} table chunks, {counts['image']} images/diagrams ready to search."),
            "counts": counts,
        })
    except UploadCancelled:
        reset_document_state()
        return jsonify({"message": "Upload cancelled.", "cancelled": True})
    finally:
        job.update(active=False)
        cancelled_ids.discard(upload_id)


@app.route("/progress")
def progress():
    return jsonify({"active": job["active"], "stage": job["stage"],
                    "current": job["current"], "total": job["total"]})


@app.route("/cancel", methods=["POST"])
def cancel():
    data = request.get_json(silent=True) or {}
    upload_id = data.get("upload_id", "")
    if upload_id:
        if len(cancelled_ids) > 50:
            cancelled_ids.clear()
        cancelled_ids.add(upload_id)
    if not job["active"] or job["id"] == upload_id:
        reset_document_state()  # a cancelled upload leaves no half-loaded document behind
    return jsonify({"message": "Cancelled."})


def _no_evidence(message, resolved_query="", best_score=None):
    """Reply used when the document does not contain what was asked for."""
    state["last_images"] = []  # a failed question must not leave an old diagram for follow-ups
    return jsonify({
        "answer": message, "used_retrieval": True, "resolved_query": resolved_query,
        "hypothetical_answer": "", "faithfulness": "skipped", "top_chunks": [],
        "sources": [], "images": [], "best_score": best_score,
    })


@app.route("/ask", methods=["POST"])
def ask():
    if job["active"]:
        return jsonify({"answer": "The document is still being processed. "
                                  "Please wait until it finishes.",
                        "used_retrieval": False}), 409

    data = request.get_json()
    query = data["question"].strip()
    history = state["chat_history"]

    # ---- 1. Routing (rule-based, context-aware, no LLM call) ----
    if not needs_retrieval(query, history):
        answer = llm(f"Answer the following message naturally and briefly: {query}")
        history.append({"question": query, "answer": answer, "resolved": query,
                        "retrieved": False})
        return jsonify({"answer": answer, "used_retrieval": False})

    if not state["items"]:
        return jsonify({"answer": "Please upload a PDF first, then ask your question about it.",
                        "used_retrieval": False})

    # ---- 2. Resolve follow-ups ----
    if history and history[-1].get("retrieved") and FOLLOWUP_RE.match(query):
        prev = history[-1]
        resolved_query = f"Continue and elaborate on: {prev.get('resolved', prev['question'])}"
    else:
        resolved_query = resolve_query(query, history)

    items = state["items"]
    total_pages = state["total_pages"]
    diagram_intent = bool(DIAGRAM_INTENT.search(resolved_query))
    table_intent = bool(TABLE_INTENT.search(resolved_query))
    # A table is structured text, not a picture. A table question uses the vision model only
    # if it ALSO asks about a diagram/figure/image ("explain the table and the diagram").
    visual_intent = diagram_intent or (bool(VISUAL_INTENT.search(resolved_query))
                                       and not table_intent)
    page_match = PAGE_REF.search(resolved_query)
    page_no = int(page_match.group(1)) if page_match else None

    # The previous image may be reused ONLY for a genuine follow-up that comes right after a
    # document answer that showed it ("what does the arrow mean?", "yes, go on"). A question
    # that names another figure, or is about tables, never inherits the old image.
    prev_idx = [i for i, it in enumerate(items)
                if any(it is im for im in state["last_images"])]
    is_followup = bool(history and history[-1].get("retrieved")
                       and (FOLLOWUP_RE.match(query) or VISUAL_FOLLOWUP_RE.search(query)))
    visual_followup = (is_followup and bool(prev_idx)
                       and not FIG_REF.search(resolved_query)
                       and not (table_intent and not diagram_intent))
    visual_intent = visual_intent or visual_followup

    # ---- 3. Page-specific evidence ----
    page_imgs, page_tbls, page_txt = [], [], []
    if page_no is not None:
        if page_no < 1 or (total_pages and page_no > total_pages):
            return _no_evidence(f"This document has {total_pages} pages, so there is no page "
                                f"{page_no}.", resolved_query)
        page_idx = [i for i, it in enumerate(items) if it["page"] == page_no]
        if not page_idx:
            return _no_evidence(f"I couldn't extract any content from page {page_no}. It may be "
                                f"a scanned page (OCR is not included) or contain only "
                                f"unsupported graphics.", resolved_query)
        page_imgs = rank_by_relevance(resolved_query,
                                      [i for i in page_idx if items[i]["type"] == "image"], items)
        page_tbls = rank_by_relevance(resolved_query,
                                      [i for i in page_idx if items[i]["type"] == "table"], items)
        page_txt = rank_by_relevance(resolved_query,
                                     [i for i in page_idx if items[i]["type"] == "text"], items)

    # ---- 4. Hybrid retrieval ----
    hypothetical = generate_hypothetical_answer(resolved_query) if USE_HYDE else ""
    top_idx, ranked, best_score = hybrid_retrieve(resolved_query, hypothetical)

    # ---- 5. Named figure / table ("Figure 3", "Table 2") ----
    image_idx = [i for i, it in enumerate(items) if it["type"] == "image"]
    fig_match = FIG_REF.search(resolved_query)
    table_match = TABLE_REF.search(resolved_query)

    # If the user names a page ("Figure 2 on page 5"), that page is a strict boundary: a figure
    # or table with the same label on ANOTHER page is never used silently.
    all_named_imgs, named_imgs = [], []
    if fig_match:
        kind = fig_match.group(1).lower().rstrip(".")
        kind = "figure" if kind == "fig" else kind
        wanted = f"{kind} {fig_match.group(2)}"
        all_named_imgs = [i for i in image_idx if items[i].get("label") == wanted]
        named_imgs = [i for i in all_named_imgs
                      if page_no is None or items[i]["page"] == page_no]

    all_named_tables, named_tables = [], []
    if table_match:
        wanted_table = f"table {table_match.group(1)}"
        all_named_tables = [i for i, it in enumerate(items)
                            if it["type"] == "table" and it.get("label") == wanted_table]
        named_tables = [i for i in all_named_tables
                        if page_no is None or items[i]["page"] == page_no]

    # ---- 6. Choose the focus image: named figure > image on requested page > best overall ----
    # A figure was asked for BY NAME but does not exist (on the requested page): no image is
    # shown or analysed at all, and no other image's caption goes into the evidence, so the
    # model can't mistake a different diagram for the one that was asked for.
    figure_missing = bool(fig_match) and not named_imgs
    focus_idx = None
    if named_imgs:
        focus_idx = named_imgs[0]
    elif figure_missing:
        pass  # no focus image
    elif page_imgs and visual_intent:  # not for table/text questions (e.g. a logo on the page)
        focus_idx = page_imgs[0]
    elif visual_followup and page_no is None:  # genuine follow-up about the last diagram shown
        focus_idx = prev_idx[0]
    elif visual_intent and image_idx and page_no is None:
        focus_idx = rank_by_relevance(resolved_query, image_idx, items)[0]

    # ---- 7. Build the evidence list, most important first ----
    priority = ([focus_idx] if focus_idx is not None else []) \
        + (page_imgs[:2] if visual_intent and not figure_missing else []) \
        + named_tables + page_tbls[:3] + page_txt[:4]
    merged = list(dict.fromkeys(priority + top_idx))
    if figure_missing:
        merged = [i for i in merged if items[i]["type"] != "image"]
    top_idx = merged[:8]
    selected = [items[i] for i in top_idx]

    # ---- 8. Evidence check: don't answer from nothing ----
    has_explicit_target = bool(page_no is not None or named_imgs or named_tables)
    if (not has_explicit_target and focus_idx is None
            and best_score < RELEVANCE_FLOOR):
        return _no_evidence("I couldn't find anything in the document that answers this. "
                            "Try rephrasing, or mention a page, figure or table.",
                            resolved_query, best_score)

    # ---- 9. Images to show / analyse ----
    if focus_idx is not None:
        shown_images = [items[focus_idx]] + \
            [items[i] for i in page_imgs if i != focus_idx][:1]
    elif visual_intent and not figure_missing:
        # If a page was requested, only images from THAT page may be shown or analysed.
        shown_images = [it for it in selected if it["type"] == "image"
                        and (page_no is None or it["page"] == page_no)][:2]
    else:
        shown_images = []

    # ---- 10. Notices about missing evidence ----
    notes = []
    if fig_match and not named_imgs:
        label = f"{fig_match.group(1).title()} {fig_match.group(2)}"
        if page_no is not None and all_named_imgs:
            other = ", ".join(str(p) for p in sorted({items[i]["page"] for i in all_named_imgs}))
            notes.append(f"{label} was not found on page {page_no} (the extracted {label} is on "
                         f"page {other}).")
        elif page_no is not None:
            notes.append(f"{label} was not found on page {page_no}.")
        else:
            notes.append(f"{label} was not found among the extracted figures.")
    if table_match and not named_tables:
        label = f"Table {table_match.group(1)}"
        if page_no is not None and all_named_tables:
            other = ", ".join(str(p) for p in sorted({items[i]["page"] for i in all_named_tables}))
            notes.append(f"{label} was not found on page {page_no} (the extracted {label} is on "
                         f"page {other}).")
        elif page_no is not None:
            notes.append(f"{label} was not found on page {page_no}.")
        else:
            notes.append(f"{label} was not found among the extracted tables.")
    if diagram_intent and not shown_images and not notes:
        where = f" on page {page_no}" if page_no is not None else ""
        notes.append(f"No diagram or image{where} could be extracted from the PDF.")
    notice = " ".join(notes)

    # ---- 11. Vision analysis of the chosen image ----
    vision_note = ""
    if shown_images:
        top_img = shown_images[0]
        vision_text = ask_vision(os.path.join(MEDIA_DIR, top_img["image"]), resolved_query)
        if vision_text:
            vision_note = (f"\n[Direct visual analysis of the image on page {top_img['page']}]\n"
                           f"{vision_text}")

    # Remember exactly what THIS turn showed (an empty list clears it), so a later follow-up
    # can never inherit an image from an older, unrelated question.
    state["last_images"] = shown_images

    context_parts = [f"[Page {it['page']} - {it['type']}]\n{it['text']}" for it in selected]
    context = "\n\n".join(context_parts) + vision_note

    notice_rule = ""
    if notice:
        notice_rule = (f"\nIMPORTANT: {notice} Do not describe or invent what the missing "
                       f"diagram looks like. Say clearly that it was not available, and only "
                       f"report what the text context states.\n")

    prompt = f"""Answer the question using only the context below.
The context includes text, tables (in markdown), and descriptions of images/diagrams.
Mention the page number(s) your answer comes from, e.g. (Page 12).
If the question is about a diagram, explain its components and how they relate.
If the context does not contain the answer, say that the document does not contain it. Never invent details.
{notice_rule}
Context:
{context}

Question: {resolved_query}

Answer:"""
    answer = llm(prompt)

    # ---- 12. Faithfulness check (now surfaced to the user) ----
    faithfulness = check_faithfulness_llm(answer, context) if CHECK_FAITHFULNESS else "skipped"
    shown_answer = answer
    if CHECK_FAITHFULNESS and faithfulness.strip().upper().startswith("NO"):
        shown_answer += ("\n\n⚠️ Some statements above may not be fully supported by the "
                         "document. Please verify against the source pages.")
    if notice:
        shown_answer = f"⚠️ {notice}\n\n{shown_answer}"

    history.append({"question": query, "answer": answer, "resolved": resolved_query,
                    "retrieved": True})

    sources = sorted({(it["page"], it["type"]) for it in selected})
    return jsonify({
        "answer": shown_answer,
        "used_retrieval": True,
        "resolved_query": resolved_query,
        "hypothetical_answer": hypothetical,
        "faithfulness": faithfulness,
        "best_score": best_score,
        "notice": notice,
        "top_chunks": [it["text"] for it in selected],
        "sources": [{"page": p, "type": t} for p, t in sources],
        "images": [{"url": f"/media/{it['image']}", "page": it["page"], "caption": it["text"]}
                   for it in shown_images],
    })


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, threaded=True)  # reloader would load the models twice (RAM!)