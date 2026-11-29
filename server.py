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
import threading
import time
import traceback
import uuid

import chromadb
import fitz  # PyMuPDF
from table_extract import extract_tables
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
USE_LOGISTIC_RERANKING = True

# HyDE: a hypothetical answer is generated ONLY to widen the dense (embedding) search. It is never
# fed to BM25, the rerankers, the answer context, the faithfulness check or the chat history.
USE_HYDE = True                     # set False for faster answers (HyDE is then fully off)
# Faithfulness: heuristic numeric guard + LLM judge, one regeneration, then a cautious reply.
# This is a safety net, NOT a guarantee of correctness. Set False for faster answers.
CHECK_FAITHFULNESS = True
FAITHFULNESS_RETRIES = 1            # regeneration attempts after an unsupported answer (keep 1)
# Exact table requests ("give me all rows of Table IV") are answered by printing the extracted
# table verbatim (no LLM text generation, so values cannot be invented). Analytic questions
# about a table still go through the LLM and the numeric guard.
EXACT_TABLE_VERBATIM = True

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
# "Table 4", "Table IV", "table iv", "Table No. 4", "Table #4". The token is validated by
# find_table_ref(), so words such as "table mix" or "table did" are NOT mistaken for numerals.
TABLE_REF = re.compile(r"\btable\s*(?:no\.?\s*|number\s*|#\s*)?(\d{1,3}|[ivx]{1,7})\b", re.I)
# Caption blocks in the PDF itself, e.g. "Figure 3: System architecture", "Table 2. Results"
# IEEE papers print "TABLE IV" (Roman numeral) with the title on the NEXT line, so both are handled.
CAPTION_RE = re.compile(
    r"^(Figure|Fig\.?|Diagram|Chart|Table)\s*(\d{1,3}|[ivx]{1,7})\b\s*([\.:\-–—])?"
    r"[^\n]{0,150}(?:\n[^\n]{0,150})?", re.I)
# Caption-looking mentions of a table inside indexed TEXT chunks (used to locate a table whose
# caption could not be linked to an extracted table): a line starting with "Table N", or the
# all-caps IEEE form "TABLE IV".
TABLE_LINE_RE = re.compile(r"(?:^|\n)\s*table\s*(?:no\.?\s*)?(\d{1,3}|[ivx]{1,7})\b", re.I)
TABLE_CAPS_RE = re.compile(r"\bTABLE\s*(\d{1,3}|[IVX]{1,7})\b")


# ----------------------------------------------------------------------------
# Rule-based, context-aware question router
# ----------------------------------------------------------------------------
# DIRECT only if the WHOLE message is casual chat. Everything else is RETRIEVE.
# The casual check runs before anything else, so "What are you?" is not mistaken for a
# document question.
_CASUAL_PHRASES = [
    r"hi+", r"hello+", r"hey+", r"hiya", r"yo", r"howdy", r"sup",
    r"good\s*(?:morning|afternoon|evening|night|day)",   # also "goodmorning", "good  night"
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


# ----------------------------------------------------------------------------
# Pure helpers (no models needed, so they can be unit-tested with --test-router / --test-logic)
# ----------------------------------------------------------------------------
_ROMAN_RE = re.compile(r"^x{0,3}(?:ix|iv|v?i{0,3})$", re.I)
_ROMAN_VAL = {"i": 1, "v": 5, "x": 10}


def ref_number_to_int(token):
    """'4' -> 4, 'IV' -> 4, 'xii' -> 12 (Roman numerals 1-39). Invalid tokens -> None."""
    token = (token or "").strip()
    if re.fullmatch(r"\d{1,3}", token):
        return int(token) or None
    t = token.lower()
    if not t or not _ROMAN_RE.match(t):
        return None
    total, prev = 0, 0
    for ch in reversed(t):
        v = _ROMAN_VAL[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total or None


def norm_label(kind, num):
    """('TABLE', 'IV') and ('Table', '4') both -> 'table 4' (same form as the PDF labels)."""
    kind = kind.lower().rstrip(".")
    kind = "figure" if kind == "fig" else kind
    n = ref_number_to_int(num)
    return f"{kind} {n if n is not None else num}"


def find_table_ref(text):
    """First valid table reference in text -> (normalised label, display text) or None.
    'Table IV' -> ('table 4', 'Table IV').  'table mix' -> None."""
    for m in TABLE_REF.finditer(text or ""):
        n = ref_number_to_int(m.group(1))
        if n is not None:
            return f"table {n}", f"Table {m.group(1).upper() if not m.group(1).isdigit() else n}"
    return None


def text_mentions_table(text, label):
    """True if the text mentions the table with this normalised label (any numeral style)."""
    return any(f"table {ref_number_to_int(m.group(1))}" == label for m in TABLE_REF.finditer(text or ""))


SUPPORT_HEAD_CHARS = 200   # a supporting passage must mention the table this early


def table_support_prose(text, label, head_chars=SUPPORT_HEAD_CHARS):
    """Conservative relevance filter for prose that supports a NAMED table. A passage qualifies only if
    (a) it mentions the requested table within its first `head_chars` characters (i.e. it is about
    that table, not merely referring to it at the end of a discussion of something else) and
    (b) it mentions no OTHER table at all (so values of other tables/experiments cannot enter).
    The passage is kept or dropped as a whole - its text is never cut."""
    refs = []
    for m in TABLE_REF.finditer(text or ""):
        n = ref_number_to_int(m.group(1))
        if n is not None:
            refs.append((m.start(), f"table {n}"))
    if not refs or any(lbl != label for _, lbl in refs):
        return False
    return refs[0][0] <= head_chars


def numeric_heavy(text, limit=0.2):
    """Flattened table text (mostly digits/punctuation) - not useful as explanatory prose."""
    t = text or ""
    return bool(t) and sum(c.isdigit() for c in t) / len(t) > limit


def retrieval_inputs(resolved_query, hypothetical="", use_hyde=None):
    """Which text feeds which retrieval stage. The hypothetical (HyDE) text is allowed in the
    DENSE stage only: BM25, the rerankers and the answer context always use the real query."""
    use = USE_HYDE if use_hyde is None else use_hyde
    hyde = (hypothetical or "").strip() if use else ""
    return {"dense": [resolved_query] + ([hyde] if hyde else []),
            "bm25": resolved_query, "rerank": resolved_query}


_STOPWORDS = frozenset("""a an the of to in on at by for from with and or is are was were be been being
this that these those it its as what which who whom how does do did can could would should
give me tell about please""".split())
_TOKEN_RE = re.compile(r"\w+(?:[@.+\-]\w+)*")


def bm25_tokens(text, drop_stopwords=False):
    """Lower-case word tokens; punctuation is stripped ('DocMind?' -> 'docmind', 'P@10' stays)."""
    toks = _TOKEN_RE.findall((text or "").lower())
    if drop_stopwords:
        kept = [t for t in toks if t not in _STOPWORDS]
        return kept or toks
    return toks


# ---- faithfulness helpers ----
def parse_verdict(raw):
    """Parse the checker's reply -> 'YES' | 'NO' | 'UNCLEAR'. Looks at the first non-empty line
    only, tolerates markdown / punctuation / 'Answer: NO'. Anything else is UNCLEAR (never a pass)."""
    for line in (raw or "").splitlines():
        line = re.sub(r"[*_`#>\-]", " ", line).strip().lower()
        if not line:
            continue
        m = re.match(r"^(?:answer|verdict)?\s*[:\-]?\s*(yes|no)\b", line)
        if m:
            return m.group(1).upper()
        return "UNCLEAR"
    return "UNCLEAR"


def verdict_reason(raw):
    """Text after the first line of the checker's reply (what was reported as unsupported)."""
    lines = [l.strip() for l in (raw or "").splitlines() if l.strip()]
    return " ".join(lines[1:])[:300]


_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_PAGE_CITE_RE = re.compile(r"\bpages?\s*\d+(?:\s*(?:[-–,&]|and)\s*\d+)*", re.I)


def _number_values(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")  # 1,234 -> 1234
    return [t for t in _NUM_RE.findall(_PAGE_CITE_RE.sub(" ", text))]


def unsupported_numbers(answer, reference, query=""):
    """Numbers in the answer that appear neither in the reference evidence nor in the question.
    Only decimals and integers with >= 3 digits are checked (small integers are list markers,
    counts, page numbers). 0.28 and 0.2800 count as equal. Returns a list of strings."""
    known = set()
    for tok in _number_values(reference) + _number_values(query):
        known.add(round(float(tok), 6))
    bad = []
    for tok in _number_values(answer):
        if "." not in tok and len(tok) < 3:
            continue
        if round(float(tok), 6) not in known and tok not in bad:
            bad.append(tok)
    return bad


# ---- table-aware attribution (analytical answers about ONE named table) ----
def table_value_map(table_items):
    """Extracted table item(s) -> {row label: {column header: float}} (first number of each cell)."""
    rows = {}
    for it in table_items:
        header = it.get("header") or []
        for r in it.get("rows") or []:
            if not r or not r[0]:
                continue
            vals = {}
            for j in range(1, min(len(r), len(header))):
                m = _NUM_RE.search(r[j] or "")
                if m:
                    vals[header[j]] = float(m.group())
            rows[r[0]] = vals
    return rows


def derived_table_numbers(table_items):
    """Absolute differences between two values of the same column (as strings, 2-4 decimals), so a
    simple calculation such as 'Dense beats BM25 by 0.1133 in P@10' is not rejected as invented."""
    cols = {}
    for vals in table_value_map(table_items).values():
        for c, v in vals.items():
            cols.setdefault(c, []).append(v)
    out = set()
    for vs in cols.values():
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                out.update(f"{abs(a - b):.{k}f}" for k in (2, 3, 4))
    return sorted(out)


def _flex_pattern(label, allow_suffix=False):
    """Regex that ignores case, spaces and punctuation inside a label ('Hybrid + CrossEncoder' also
    matches 'hybrid + cross-encoder') and must not start/end inside a longer word."""
    chars = [re.escape(c) for c in (label or "").lower() if c.isalnum()]
    if not chars:
        return None
    tail = "" if allow_suffix else r"(?![A-Za-z0-9])"
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\W_]*".join(chars) + tail, re.I)


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|\n+")
_CLAUSE_SPLIT = re.compile(r"[;,]\s+|\s+(?:while|whereas|but)\s+", re.I)


def table_attribution_errors(answer, table_items):
    """Conservative method + metric + value check of an analytical answer against the extracted table.
    The answer is cut into clauses. In each clause the table rows (methods) and columns (metrics) it
    names are found; a clause without a method inherits the methods of the previous clause of the
    same sentence. Every number in the clause that IS a value of this table must then belong to a
    named method - and, if exactly one metric is named, to that metric's column. Numbers that are
    not table values are ignored here (the generic numeric guard handles them). Clauses that name no
    method are skipped, so this can miss errors but should not raise false alarms.
    Returns a list of human-readable problems ([] = nothing wrong found)."""
    rows = table_value_map(table_items)
    metrics = sorted({m for v in rows.values() for m in v})
    if len(rows) < 2 or not metrics:
        return []
    table_numbers = {round(v, 6) for vals in rows.values() for v in vals.values()}
    method_pats = [(lab, _flex_pattern(lab, lab.rstrip().endswith("."))) for lab in rows]
    method_pats = sorted([mp for mp in method_pats if mp[1]], key=lambda mp: -len(mp[0]))
    metric_pats = []
    for m in metrics:
        base = m.split("@")[0].strip()
        pats = [_flex_pattern(m)]
        if len(base) >= 3:
            pats.append(_flex_pattern(base))
        alias = {"p": "precision", "r": "recall"}.get(base.lower())
        if alias:
            pats.append(_flex_pattern(alias, True))
        metric_pats.append((m, [p for p in pats if p]))

    text = answer or ""
    for lab, _ in method_pats:  # keep the final '.' of 'Hybrid + Logistic Reg.' from ending a sentence
        if lab.rstrip().endswith("."):
            text = text.replace(lab, lab[:-1] + "\x00")
    errors = []
    for sentence in _SENT_SPLIT.split(text):
        inherited = []
        for clause in _CLAUSE_SPLIT.split(sentence):
            rest = clause.replace("\x00", ".")
            methods = []
            for lab, pat in method_pats:  # longest label first; matched text is blanked so that
                if pat.search(rest):      # 'Hybrid' does not re-match inside 'Hybrid + CrossEncoder'
                    methods.append(lab)
                    rest = pat.sub(" ", rest)
            if methods:
                inherited = methods
            elif inherited:
                methods = inherited
            else:
                continue
            found = [m for m, pats in metric_pats if any(p.search(rest) for p in pats)]
            if len(found) == 1:
                allowed = {rows[m].get(found[0]) for m in methods}
            else:
                allowed = {v for m in methods for v in rows[m].values()}
            allowed = {round(v, 6) for v in allowed if v is not None}
            for tok in _number_values(rest):
                if "." not in tok and len(tok) < 3:
                    continue
                n = round(float(tok), 6)
                if n in table_numbers and n not in allowed:
                    where = f"{found[0]} of " if len(found) == 1 else ""
                    errors.append(f"{tok} is not the {where}{' / '.join(methods)}")
    return list(dict.fromkeys(errors))


_ABSTAIN_RE = re.compile(r"(does\s+not|doesn't|do\s+not|not)\s+(?:contain|mention|state|specify|provide|"
                         r"include|available)|unavailable|no\s+information", re.I)


def is_abstention(answer):
    """Short 'the document does not say' answers need no LLM faithfulness check."""
    return len(answer or "") < 400 and bool(_ABSTAIN_RE.search(answer or ""))


_REPRO_RE = re.compile(r"\b(reproduce|exact(?:ly)?|all|every|list|give|print|copy|entire|complete|"
                       r"whole|full)\b", re.I)
_ANALYTIC_RE = re.compile(r"\b(compare|comparison|best|worst|highest|lowest|better|worse|which|why|how|"
                          r"explain|summari[sz]e|difference|improv\w*|trend|conclude|interpret|"
                          r"analy[sz]e|rank|than|most|least|what\s+does)\b", re.I)


def is_table_reproduction_request(query):
    """Detect exact table reproduction requests without treating negative instructions as analysis."""
    query = query or ""
    if not _REPRO_RE.search(query):
        return False

    analytic_query = re.sub(
        r"\b(?:do\s+not|don't|dont|never)\s+summari[sz]e\b",
        " ",
        query,
        flags=re.I
    )
    return not _ANALYTIC_RE.search(analytic_query)


_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10}
_COUNT_RE = re.compile(r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
                       r"(?:methods?|rows?|models?|systems?|configurations?|approaches|variants?)\b", re.I)


def requested_row_count(query):
    m = _COUNT_RE.search(query or "")
    if not m:
        return None
    tok = m.group(1).lower()
    return int(tok) if tok.isdigit() else _COUNT_WORDS.get(tok)


def render_table_verbatim(table_items, display):
    """Markdown rendering of the extracted table item(s), exactly as extracted. Empty cells are
    shown as 'unavailable' instead of being filled in. Returns (text, data_row_count, had_empty)."""
    groups = {}
    for it in table_items:
        groups.setdefault(it.get("table_id", id(it)), []).append(it)
    blocks, total_rows, had_empty = [], 0, False
    for grp in groups.values():
        first = grp[0]
        header = first.get("header") or []
        rows = [r for it in grp for r in (it.get("rows") or [])]
        if not header:  # items without structure (should not happen): fall back to stored text
            blocks.append("\n\n".join(it["text"] for it in grp))
            continue
        total_rows += len(rows)
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
        for r in rows:
            cells = [c if c else "unavailable" for c in r]
            had_empty = had_empty or any(not c for c in r)
            lines.append("| " + " | ".join(cells) + " |")
        title = first.get("caption") or display
        blocks.append(f"{title} (page {first['page']})\n" + "\n".join(lines))
    return "\n\n".join(blocks), total_rows, had_empty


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
    if PAGE_REF.search(text) or FIG_REF.search(text) or find_table_ref(text):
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
        # --- greetings: spaced / unspaced / punctuated / capitalised -> DIRECT (no retrieval) ---
        ("goodmorning", None, False), ("good morning", None, False),
        ("goodafternoon", None, False), ("good afternoon", None, False),
        ("goodevening", None, False), ("good evening", None, False),
        ("goodnight", None, False), ("good night", None, False),
        ("Good  Morning!", None, False), ("GOODMORNING", None, False),
        ("good morning, how are you?", None, False), ("goodmorning!!", None, False),
        ("goodmorning", on_doc, False), ("good night", on_doc, False),
        # --- a greeting followed by a real question must still RETRIEVE ---
        ("Good morning, what is the objective of DocMind?", None, True),
        ("goodmorning what is Table IV", None, True),
        ("goodness of fit in the results", None, True),
        # --- table references (Arabic + Roman) -> RETRIEVE ---
        ("Table 4", None, True), ("Table IV", None, True), ("table iv please", None, True),
        ("What does Table II show?", None, True), ("Explain Table V", None, True),
        ("Give me all five methods and their exact metrics from Table IV.", None, True),
        ("What is the main objective of DocMind?", None, True),
        ("What limitations of existing PDF assistants motivated DocMind?", None, True),
    ]
    failed = 0
    for msg, hist, expected in cases:
        got = needs_retrieval(msg, hist)
        flag = "ok  " if got == expected else "FAIL"
        failed += got != expected
        print(f"[{flag}] {msg!r:50} -> {'RETRIEVE' if got else 'DIRECT'}")
    print("All router tests passed." if not failed else f"{failed} router test(s) failed.")
    sys.exit(1 if failed else 0)


def _selftest_logic():
    """Pure-logic checks (no models, no PDF, no Ollama)."""
    failed = 0

    def check(name, got, expected):
        nonlocal failed
        ok = got == expected
        failed += not ok
        print(f"[{'ok  ' if ok else 'FAIL'}] {name}: {got!r}" + ("" if ok else f"  (expected {expected!r})"))

    # Table reference detection + normalisation (Arabic and Roman give the same label)
    for text, want in [("Table 1", "table 1"), ("Table 4", "table 4"), ("Table II", "table 2"),
                       ("Table IV", "table 4"), ("Table V", "table 5"), ("table iv", "table 4"),
                       ("from TABLE IX.", "table 9"), ("Table No. 3", "table 3"),
                       ("see Table XII", "table 12")]:
        ref = find_table_ref(text)
        check(f"find_table_ref({text!r})", ref[0] if ref else None, want)
    for text in ["table of contents", "the table mix", "table did", "table is large", "no refs here",
                 "table XXXXX", "table IIII"]:
        check(f"no table ref in {text!r}", find_table_ref(text), None)
    # Caption labels extracted from a PDF match user references
    for cap, want in [("TABLE IV\nRETRIEVAL PERFORMANCE", "table 4"), ("Table 4. Results", "table 4"),
                      ("Table IV: Results", "table 4"), ("TABLE V", "table 5")]:
        m = CAPTION_RE.match(cap)
        check(f"caption {cap!r}", norm_label(m.group(1), m.group(2)) if m else None, want)
    # HyDE only reaches the dense stage; USE_HYDE=False switches it fully off
    on = retrieval_inputs("real query", "HYPOTHETICAL", use_hyde=True)
    off = retrieval_inputs("real query", "HYPOTHETICAL", use_hyde=False)
    check("HyDE on: dense inputs", on["dense"], ["real query", "HYPOTHETICAL"])
    check("HyDE on: BM25 uses real query only", on["bm25"], "real query")
    check("HyDE on: rerank uses real query only", on["rerank"], "real query")
    check("HyDE off: dense inputs", off["dense"], ["real query"])
    check("HyDE empty text: dense inputs", retrieval_inputs("q", "  ", use_hyde=True)["dense"], ["q"])
    # Verdict parsing
    for raw, want in [("YES", "YES"), ("yes.", "YES"), ("NO\nThe 0.5 value is not in the context", "NO"),
                      ("**NO**", "NO"), ("Answer: NO", "NO"), ("No, because ...", "NO"),
                      ("Not fully supported", "UNCLEAR"), ("", "UNCLEAR"),
                      ("\n\nYes - all claims follow", "YES"), ("Maybe", "UNCLEAR")]:
        check(f"parse_verdict({raw!r})", parse_verdict(raw), want)
    # Numeric guard (reference data below is test data only, not used by the app)
    ref = "| Method | P@10 |\n| Dense | 0.3933 |\n| BM25 | 0.2800 |"
    check("numbers ok (0.28 == 0.2800)", unsupported_numbers("Dense 0.3933, BM25 0.28 (Page 7)", ref), [])
    check("invented number flagged", unsupported_numbers("Dense 0.3933, BM25 0.2801", ref), ["0.2801"])
    check("number from the question is allowed", unsupported_numbers("For 15 queries: 0.3933", ref, "15 queries 0.3933"), [])
    check("list markers / small ints ignored", unsupported_numbers("1. Dense\n2. BM25 uses 5 rows", ref), [])
    # ---- Table IV: supporting-prose filter ----
    L = "table 4"
    check("prose: table named at the start", table_support_prose("Table IV compares five retrieval methods on the 15 queries.", L), True)
    check("prose: table named only at the end", table_support_prose("x" * 300 + " as shown in Table IV.", L), False)
    check("prose: no table mentioned", table_support_prose("Dense retrieval uses embeddings.", L), False)
    check("prose: also mentions another table", table_support_prose("Table IV lists results. Table III lists the ablation.", L), False)
    check("prose: other table first", table_support_prose("Table III shows X. Table IV shows Y.", L), False)
    check("prose: Arabic numeral", table_support_prose("Table 4 shows the results.", L), True)
    check("prose: 'table mix' is not a reference", table_support_prose("The table mix is odd.", L), False)
    # ---- Table IV: exact reproduction vs analytical detection ----
    for q, want in [("Reproduce Table IV.", True), ("Give me the complete Table IV.", True),
                    ("List all five methods and their exact values.", True),
                    ("Copy Table IV exactly. Do not summarize.", True),
                    ("Give me all five methods and their exact metrics from Table IV.", True),
                    ("Which method has the highest precision?", False),
                    ("Which method performs best in MRR?", False), ("Compare Dense and BM25.", False),
                    ("What does Table IV tell us?", False), ("Which method has the lowest recall?", False)]:
        check(f"repro? {q!r}", is_table_reproduction_request(q), want)
    # ---- Table IV: numeric attribution ----
    t4 = [{"table_id": "7-0", "page": 7, "header": ["Method", "P@10", "R@10", "MRR@10"], "text": "x", "rows": [
        ["Dense", "0.3933", "0.1688", "0.6167"], ["BM25", "0.2800", "0.1226", "0.5278"],
        ["Hybrid", "0.3933", "0.1688", "0.6167"], ["Hybrid + CrossEncoder", "0.3067", "0.1326", "0.5556"],
        ["Hybrid + Logistic Reg.", "0.3333", "0.1474", "0.6489"]]}]
    ok_answers = [
        "Dense and Hybrid tie for the highest P@10 at 0.3933 (Page 7).",
        "Hybrid + Logistic Reg. has the highest MRR@10 at 0.6489, ahead of Dense (0.6167).",
        "BM25 is lowest on every metric: P@10 0.2800, R@10 0.1226 and MRR@10 0.5278.",
        "Dense has precision 0.3933, recall 0.1688 and MRR 0.6167.",
        "- Hybrid + CrossEncoder: P@10 0.3067, R@10 0.1326, MRR@10 0.5556\n- Hybrid + Logistic Reg.: P@10 0.3333",
        "Dense beats BM25 by 0.1133 in P@10.",
        "| Dense | 0.3933 | 0.1688 | 0.6167 |",
        "Hybrid + Logistic Regression has the best MRR@10 (0.6489) but not the best precision (0.3333).",
    ]
    for a in ok_answers:
        check(f"attribution ok: {a[:48]!r}", table_attribution_errors(a, t4), [])
    bad_answers = [
        "Dense achieves a P@10 of 0.6489.",                       # LR's MRR given to Dense's P@10
        "Dense has the highest MRR@10 at 0.6489.",                # right value, wrong method
        "BM25 has P@10 0.3933.",                                  # Dense's value given to BM25
        "Dense has R@10 of 0.3933.",                              # Dense's own P@10 given as R@10
        "Hybrid + CrossEncoder: P@10 0.3333.",                    # LR's value given to CrossEncoder
        "Hybrid + Logistic Reg. has the highest P@10 at 0.6489.", # right method, wrong metric
    ]
    for a in bad_answers:
        check(f"attribution caught: {a[:48]!r}", bool(table_attribution_errors(a, t4)), True)
    check("derived diff accepted", unsupported_numbers("by 0.1133", "0.3933 0.2800 " + " ".join(derived_table_numbers(t4))), [])
    check("generic guard unchanged without table", unsupported_numbers("Dense 0.6489", "Dense 0.3933"), ["0.6489"])
    # Misc
    check("reproduction request", is_table_reproduction_request(
        "Give me all five methods and their exact metrics from Table IV."), True)
    check("analytic request", is_table_reproduction_request("Which method is best in Table IV?"), False)
    check("requested_row_count", requested_row_count("all five methods"), 5)
    check("abstention", is_abstention("The document does not contain this value."), True)
    check("bm25 tokens", bm25_tokens("What is DocMind? P@10: 0.39.", True), ["docmind", "p@10", "0.39"])
    items = [{"table_id": "4-0", "page": 7, "caption": "TABLE IV Results", "header": ["Method", "P@10"],
              "rows": [["Dense", "0.3933"], ["BM25", ""]], "text": "x"}]
    txt, n, empty = render_table_verbatim(items, "Table IV")
    check("verbatim rows", (n, empty, "| BM25 | unavailable |" in txt, "0.3933" in txt), (2, True, True, True))
    print("All logic tests passed." if not failed else f"{failed} logic test(s) failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__" and "--test-router" in sys.argv:
    _selftest_router()  # exits here: no NLTK download, no model loading, no Flask
if __name__ == "__main__" and "--test-logic" in sys.argv:
    _selftest_logic()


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

# Ollama safety limits (8 GB RAM / 2 GB VRAM)
OLLAMA_TIMEOUT = 180   # seconds per Ollama call (the first call after a model load is slow)
NUM_CTX = 4096         # context window sent to Ollama; raise to 6144 if long tables get truncated

upload_lock = threading.Lock()
commit_lock = threading.Lock()   # makes "last cancel check + point of no return" atomic (see upload / cancel)
STAGING_MEDIA_DIR = os.path.join(BASE_DIR, "media_staging")
OLD_MEDIA_DIR = MEDIA_DIR + "_old"   # previous media is parked here during the swap, deleted afterwards

OLLAMA_CLIENT = ollama.Client(timeout=OLLAMA_TIMEOUT)
LLM_ERROR_MESSAGE = ("The language model isn't responding. Make sure Ollama is running and the "
                     f"'{TEXT_MODEL}' model is installed, then try again.")


class LLMError(Exception):
    """Ollama call failed or timed out. str(e) is safe to show to the user."""


class UploadCancelled(BaseException):
    """Raised inside process_pdf when the user cancels an upload.
    BaseException on purpose, so the per-page `except Exception` blocks don't swallow it."""


# Progress of the document currently being processed (read by /progress)
job = {"active": False, "id": "", "stage": "", "current": 0, "total": 0, "committing": False}
cancelled_ids = set()


def swap_media_dirs():
    """Make the staged media the live media WITHOUT deleting the old media first: the old directory is
    parked, the staged one moved in, and the old one is put back if anything fails."""
    shutil.rmtree(OLD_MEDIA_DIR, ignore_errors=True)
    parked = False
    try:
        if os.path.exists(MEDIA_DIR):
            os.replace(MEDIA_DIR, OLD_MEDIA_DIR)
            parked = True
        os.replace(STAGING_MEDIA_DIR, MEDIA_DIR)
    except OSError:
        if parked and not os.path.exists(MEDIA_DIR):
            os.replace(OLD_MEDIA_DIR, MEDIA_DIR)       # restore: the old document keeps its images
        # Windows may refuse to rename a directory that has a file open: merge-copy instead
        shutil.copytree(STAGING_MEDIA_DIR, MEDIA_DIR, dirs_exist_ok=True)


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
        r = OLLAMA_CLIENT.chat(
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
        r = OLLAMA_CLIENT.chat(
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


def table_to_chunks_structured(table):
    """pdfplumber table -> [{md, header, rows}] (long tables split, header repeated).
    - rows are padded to the same width, empty columns dropped
    - the first row is used as the header only if it looks like one; otherwise 'Col N' headers
    header/rows keep the exact cell strings so a table can be printed back verbatim."""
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
        chunks.append({"md": head_md + "\n".join("| " + " | ".join(r) + " |" for r in part),
                       "header": header, "rows": part})
    return chunks


def table_to_markdown_chunks(table):
    """Markdown-only view of table_to_chunks_structured (kept for compatibility)."""
    return [c["md"] for c in table_to_chunks_structured(table)]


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


def save_pixmap(pix, media_dir=None):
    name = f"{uuid.uuid4().hex}.png"
    path = os.path.join(media_dir or MEDIA_DIR, name)
    pix.save(path)
    return name, path


def find_captions(page):
    """Caption blocks on a page with their positions: 'Figure 3: ...', 'Table 2. ...'."""
    captions = []
    for block in page.get_text("blocks"):
        if block[6] != 0:  # text blocks only
            continue
        text = block[4].strip()
        m = CAPTION_RE.match(text)
        if not m or ref_number_to_int(m.group(2)) is None:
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
        chunks = table_to_chunks_structured(data)
        if not chunks:
            continue
        rect = fitz.Rect(table.bbox)
        cap = pick_caption(captions, rect, True, used)
        if require_caption and not cap:
            continue
        found = True
        table_rects.append(rect)
        prefix = f"{cap['text']}\n" if cap else ""
        # table_id groups the chunks of ONE table, so different tables are never merged
        table_id = f"{page_no}-{sum(1 for it in items if it['type'] == 'table' and it['page'] == page_no and it.get('first_chunk'))}"
        for k, ch in enumerate(chunks):
            items.append({"type": "table", "page": page_no,
                          "label": cap["label"] if cap else "", "text": prefix + ch["md"],
                          "table_id": table_id, "first_chunk": k == 0,
                          "caption": cap["text"] if cap else "",
                          "header": ch["header"], "rows": ch["rows"]})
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


def process_pdf(pdf_path, on_progress=None, should_cancel=None, media_dir=None):
    """Return a list of items. The PDF is always closed, even on error or cancel."""
    doc = fitz.open(pdf_path)
    try:
        return _process_pdf_impl(doc, pdf_path, on_progress, should_cancel,
                                 media_dir or MEDIA_DIR)
    finally:
        doc.close()


def _process_pdf_impl(doc, pdf_path, on_progress, should_cancel, media_dir):
    """Return a list of items: {type, page, text, label, image(optional)}.
    on_progress(message, current_page, total_pages) and should_cancel() are optional hooks."""
    total_pages = 0

    def step(message, current=0):
        if should_cancel and should_cancel():
            raise UploadCancelled()
        if on_progress:
            on_progress(message, current, total_pages)

    os.makedirs(media_dir, exist_ok=True)

    items = []
    image_count = 0
    seen_xrefs = set()

    total_pages = len(doc)
    with pdfplumber.open(pdf_path) as plumber_pdf:
        for page_index in range(len(doc)):
            page_no = page_index + 1
            page = doc[page_index]
            step(f"Reading page {page_no} of {total_pages}", page_no)
            captions = find_captions(page)
            used = set()
            table_rects, image_rects = [], []

                        # ---- Tables (PyMuPDF), matched by exact caption number ----
            page_has_table = False

            try:
                extracted_tables = extract_tables(page)

                for extracted in extracted_tables:
                    # Reject malformed or unreliable table extractions.
                    if not extracted["ok"]:
                        print(
                            f"[table] page {page_no}: rejected "
                            f"{extracted['caption']} - {extracted['reason']}"
                        )
                        continue

                    # Read the table number from its extracted caption.
                    match = re.match(
                        r"^\s*TABLE\s+([IVXLC]+|\d+)\b",
                        extracted["caption"],
                        re.IGNORECASE
                    )

                    if not match:
                        continue

                    table_number = ref_number_to_int(match.group(1))

                    if table_number is None:
                        continue

                    label = f"table {table_number}"

                    # Match the exact caption, not merely the nearest caption.
                    cap = next(
                        (
                            c for c in captions
                            if c["label"] == label and id(c) not in used
                        ),
                        None
                    )

                    if cap is None:
                        print(
                            f"[table] page {page_no}: no matching PDF caption "
                            f"for {extracted['caption']}"
                        )
                        continue

                    chunks = table_to_chunks_structured(extracted["rows"])

                    if not chunks:
                        print(
                            f"[table] page {page_no}: could not create chunks "
                            f"for {label}"
                        )
                        continue

                    used.add(id(cap))
                    table_rects.append(fitz.Rect(extracted["bbox"]))

                    table_count = sum(
                        1 for it in items
                        if it["type"] == "table"
                        and it["page"] == page_no
                        and it.get("first_chunk")
                    )

                    table_id = f"{page_no}-{table_count}"

                    for k, ch in enumerate(chunks):
                        items.append({
                            "type": "table",
                            "page": page_no,
                            "label": cap["label"],
                            "text": cap["text"] + "\n" + ch["md"],
                            "table_id": table_id,
                            "first_chunk": k == 0,
                            "caption": cap["text"],
                            "header": ch["header"],
                            "rows": ch["rows"]
                        })

                    page_has_table = True

                    print(
                        f"[table] page {page_no}: successfully indexed "
                        f"{label} ({len(extracted['rows'])} rows)"
                    )

            except Exception as e:
                print(f"[table-pymupdf] page {page_no}: {e}")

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
                    name, path = save_pixmap(pix, media_dir)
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
                        name, path = save_pixmap(pix, media_dir)
                        prepare_image(path)
                        step(f"Describing a diagram on page {page_no} (this can take a while)", page_no)
                        vision_caption = describe_image(path)
                        cap = pick_caption(captions, rect, False, used)
                        items.append(make_image_item(page_no, name, "Diagram",
                                                     vision_caption, cap))
                        image_count += 1
                except Exception as e:
                    print(f"[diagram] page {page_no}: {e}")
    return items


# ----------------------------------------------------------------------------
# Indexing
# ----------------------------------------------------------------------------
def build_collection(items):
    texts = [it["text"] for it in items]
    embeddings = MODEL.encode(texts)
    name = f"docs_{uuid.uuid4().hex[:12]}"   # unique: the old document's collection stays intact
    collection = client.create_collection(name=name)
    try:
        collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[{"type": it["type"], "page": it["page"]} for it in items],
            ids=[f"item_{i}" for i in range(len(items))],
        )
    except Exception:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass
        raise
    return collection


def build_bm25_index(items):
    return BM25Okapi([bm25_tokens(it["text"]) for it in items])


# ----------------------------------------------------------------------------
# LLM helpers
# ----------------------------------------------------------------------------
def llm(prompt, temperature=None, num_predict=None):
    """One Ollama chat call. temperature / num_predict are optional (None = Ollama defaults)."""
    options = {"num_ctx": NUM_CTX}
    if temperature is not None:
        options["temperature"] = temperature
    if num_predict is not None:
        options["num_predict"] = num_predict
    try:
        r = OLLAMA_CLIENT.chat(model=TEXT_MODEL,
                               messages=[{"role": "user", "content": prompt}],
                               options=options)
        return r["message"]["content"]
    except Exception as e:
        print(f"[llm] Ollama call failed: {e}")
        raise LLMError(LLM_ERROR_MESSAGE) from e


def generate_hypothetical_answer(query):
    """HyDE text. Used ONLY as an extra query for the dense (embedding) search - see
    retrieval_inputs(). It is made-up by design, so it must never be shown to the answer model,
    BM25, the rerankers, the faithfulness check or the chat history. Any failure -> ''."""
    try:
        return llm(f"""Write 2-3 sentences, in the style of a passage from a technical document, that
could answer the question below. Do not use lists. Do not include numbers or table values.
This text is only used to find similar passages; it is never shown to anyone.

Question: {query}

Passage:""", temperature=0.3, num_predict=120).strip()
    except Exception as e:
        print(f"[hyde] failed, continuing without it: {e}")
        return ""


def check_faithfulness_llm(answer, context):
    """LLM judge (deterministic, short output). Returns the raw reply; use parse_verdict().
    It is a heuristic: a small local model can miss errors and can raise false alarms."""
    return llm(f"""You are checking whether an answer is fully supported by a given context.

Context:
{context}

Answer to check:
{answer}

Does every claim in the answer follow directly from the context, with no invented facts?
Reply with exactly one word on the first line: YES or NO.
If NO, on a second line, briefly state which part is not supported.""",
               temperature=0, num_predict=80)


def resolve_query(query, history):
    if not history:
        return query
    history_text = ""
    for turn in history[-3:]:
        history_text += f"Q: {turn['question']}\nA: {turn['answer']}\n\n"
    try:
        rewritten = llm(f"""Given this recent conversation history:

{history_text}

Rewrite the following follow-up question so it's fully self-contained and clear on its own,
resolving any pronouns or references to the conversation above. If it's already clear, return it unchanged.

Follow-up question: {query}

Rewritten question:""").strip()
    except LLMError:
        return query
    return rewritten or query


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

    # HyDE text (if any) joins the DENSE search only, next to the real query; BM25 and the
    # rerankers below always use the real query.
    inputs = retrieval_inputs(resolved_query, hypothetical)

    t0 = time.perf_counter()
    q_emb = MODEL.encode(inputs["dense"]).tolist()
    print(f"[timing] Query embedding: {time.perf_counter() - t0:.3f}s")

    t0 = time.perf_counter()
    sem = collection.query(query_embeddings=q_emb, n_results=min(10, n))
    print(f"[timing] ChromaDB search: {time.perf_counter() - t0:.3f}s")
    semantic_idx = []
    for rank in range(len(sem["ids"][0])):  # interleave: real-query hit first, then HyDE hit
        for row, ids in enumerate(sem["ids"]):
            if row > 0 and rank >= 5:       # HyDE adds at most 5 extra candidates
                continue
            semantic_idx.append(int(ids[rank].split("_")[1]))
    semantic_idx = list(dict.fromkeys(semantic_idx))

    t0 = time.perf_counter()
    scores = bm25.get_scores(bm25_tokens(inputs["bm25"], drop_stopwords=True))
    bm25_idx = [i for i in sorted(range(n), key=lambda i: scores[i], reverse=True)[:10]
            if scores[i] > 0]
    print(f"[timing] BM25 search: {time.perf_counter() - t0:.3f}s")

    combined = list(dict.fromkeys(semantic_idx + bm25_idx))  # dedupe, keep order
    if not combined:
        return [], [], float("-inf")

    # CrossEncoder scores: always computed (baseline ranking + evidence threshold)
    pairs = [[inputs["rerank"], items[i]["text"]] for i in combined]
    rerank_scores = RERANKER.predict(pairs)
    ce_order = sorted(zip(rerank_scores, combined), reverse=True)
    best_score = float(ce_order[0][0])      # stays a CrossEncoder logit
    ranked = [i for _, i in ce_order]       # baseline ranking

    if USE_LOGISTIC_RERANKING:
        try:
            docs = [items[i]["text"] for i in combined]
            lr_probs = score_pairs(inputs["rerank"], docs)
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
    """Order item indices using the selected relevance reranker."""
    if len(idx_list) < 2:
        return list(idx_list)

    docs = [items[i]["text"] for i in idx_list]

    if USE_LOGISTIC_RERANKING:
        try:
            scores = score_pairs(query, docs)

            if len(scores) == len(idx_list):
                return [
                    i for _, i in sorted(
                        zip(scores, idx_list),
                        reverse=True
                    )
                ]

            print("[lr-rerank] Unexpected output length; using CrossEncoder")

        except Exception as e:
            print(f"[lr-rerank] Failed; using CrossEncoder: {e}")

    scores = RERANKER.predict([[query, doc] for doc in docs])

    return [
        i for _, i in sorted(
            zip(scores, idx_list),
            reverse=True
        )
    ]


def infer_unlabeled_table(label, page_no, items):
    """Fallback when no extracted table carries the label (its caption was not linked to a table):
    find pages whose TEXT contains a caption-looking 'TABLE IV' / 'Table 4' line, and return the
    chunks of the ONE unlabeled table on those pages. Several candidates -> [] (never guess)."""
    pages = set()
    for it in items:
        if it["type"] != "text" or (page_no is not None and it["page"] != page_no):
            continue
        hits = [m.group(1) for m in TABLE_LINE_RE.finditer(it["text"])] + \
               [m.group(1) for m in TABLE_CAPS_RE.finditer(it["text"])]
        if any(f"table {ref_number_to_int(h)}" == label for h in hits):
            pages.add(it["page"])
    groups = {}
    for i, it in enumerate(items):
        if it["type"] == "table" and not it.get("label") and it["page"] in pages:
            groups.setdefault(it.get("table_id", i), []).append(i)
    return list(groups.values())[0] if len(groups) == 1 else []


def verify_answer(answer, context, query, reference=None, use_llm=True, table_items=None):
    """Support check -> (verdict, detail), verdict in YES | NO | UNCLEAR | SKIPPED.
    1) free numeric guard: every decimal / 3+ digit number in the answer must occur in the
       reference evidence (or the question); 2) one LLM judge call, skipped for 'the document does
       not say' answers. A heuristic safety net - it does not prove the answer is correct."""
    ref = context if reference is None else reference
    if table_items:  # analytical table answer: simple differences are allowed, see derived_table_numbers
        ref = ref + "\n" + " ".join(derived_table_numbers(table_items))
    bad = unsupported_numbers(answer, ref, query)
    if bad:
        return "NO", "These numbers are not in the retrieved evidence: " + ", ".join(bad[:6])
    if table_items:  # a number can exist in the table and still belong to another method / metric
        wrong = table_attribution_errors(answer, table_items)
        if wrong:
            return "NO", "Table values attributed to the wrong method or metric: " + "; ".join(wrong[:4])
    if is_abstention(answer):
        return "YES", "answer states that the document does not contain the information"
    if not use_llm:
        return "SKIPPED", ""
    try:
        raw = check_faithfulness_llm(answer, context)
    except Exception as e:
        print(f"[faithfulness] check failed: {e}")
        return "UNCLEAR", ""
    return parse_verdict(raw), verdict_reason(raw)


def cautious_answer(selected):
    """Reply used when even the regenerated answer could not be supported by the evidence."""
    pages = sorted({it["page"] for it in selected})
    page_txt = ", ".join(str(p) for p in pages) if pages else "unknown"
    lines = ["I couldn't produce an answer that I could confirm against the retrieved document text, "
             "so I'm not going to guess. Please check the source directly "
             f"(most relevant page(s): {page_txt}).", "", "Closest evidence found:"]
    for it in selected[:2]:
        snippet = " ".join(it["text"].split())[:300]
        lines.append(f"- (Page {it['page']}) {snippet}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/media/<path:filename>")
def media(filename):
    return send_from_directory(MEDIA_DIR, filename)


@app.errorhandler(LLMError)
def handle_llm_error(e):
    return jsonify({"answer": str(e), "used_retrieval": False}), 503


@app.route("/upload", methods=["POST"])
def upload():
    # Atomic check-and-set: two simultaneous uploads cannot both pass.
    if not upload_lock.acquire(blocking=False):
        return jsonify({"message": "Another document is still being processed. "
                                   "Please wait or cancel it first."}), 409
    job.update(active=True, id="", stage="Starting", current=0, total=0, committing=False)
    upload_id = ""
    new_collection, committed = None, False
    try:
        file = request.files.get("file")
        upload_id = request.form.get("upload_id", "")
        job["id"] = upload_id
        if file is None or not file.filename:
            return jsonify({"message": "No file was received. Please choose a PDF."}), 400

        pdf_path = os.path.join(UPLOAD_DIR, "current.pdf")
        file.save(pdf_path)
        if upload_id in cancelled_ids:  # cancelled while the file was still arriving
            return jsonify({"message": "Upload cancelled.", "cancelled": True})

        def on_progress(message, current, total):
            job.update(stage=message, current=current, total=total)

        def should_cancel():
            return upload_id in cancelled_ids

        # Everything for the NEW document is built on the side; the old one stays usable.
        shutil.rmtree(STAGING_MEDIA_DIR, ignore_errors=True)
        items = process_pdf(pdf_path, on_progress, should_cancel, media_dir=STAGING_MEDIA_DIR)
        if not items:
            return jsonify({"message": "No readable content found in this PDF "
                                       "(scanned PDFs need OCR, which is not included)."}), 400

        on_progress("Building the search index", job["total"], job["total"])
        collection = build_collection(items)
        new_collection = collection          # the finally block deletes it unless it was committed
        bm25 = build_bm25_index(items)
        # Last cancel check and point of no return are ONE atomic step: /cancel takes the same lock,
        # so a cancel either lands before this (honoured) or sees "committing" (told it is too late).
        with commit_lock:
            if should_cancel():
                raise UploadCancelled()
            job["committing"] = True

        # ---- swap: only now does the new document replace the old one ----
        old_collection = state["collection"]
        swap_media_dirs()                    # old media is kept until the new media is in place
        state.update(items=items, collection=collection, bm25=bm25,
                     chat_history=[], last_images=[], total_pages=job["total"])
        committed = True
        shutil.rmtree(OLD_MEDIA_DIR, ignore_errors=True)
        if old_collection is not None:
            try:
                client.delete_collection(name=old_collection.name)
            except Exception:
                pass

        counts = {t: sum(1 for it in items if it["type"] == t) for t in ("text", "table", "image")}
        return jsonify({
            "message": (f"Document indexed — {counts['text']} text chunks, "
                        f"{counts['table']} table chunks, {counts['image']} images/diagrams ready to search."),
            "counts": counts,
        })
    except UploadCancelled:
        return jsonify({"message": "Upload cancelled.", "cancelled": True})
    except Exception as e:
        traceback.print_exc()
        print(f"[upload] failed: {e}")
        return jsonify({"message": "This PDF could not be read. It may be corrupted, "
                                   "password-protected or not a valid PDF. Your previously "
                                   "loaded document (if any) is still available."}), 400
    finally:
        if new_collection is not None and not committed:   # cancelled / failed: drop the half-built index
            try:
                client.delete_collection(name=new_collection.name)
            except Exception:
                pass
        shutil.rmtree(STAGING_MEDIA_DIR, ignore_errors=True)
        job.update(active=False, committing=False)
        cancelled_ids.discard(upload_id)
        upload_lock.release()


@app.route("/progress")
def progress():
    return jsonify({"active": job["active"], "stage": job["stage"],
                    "current": job["current"], "total": job["total"]})


@app.route("/debug/tables")
def debug_tables():
    """Which tables were extracted and under which (normalised) label. Read-only helper for testing."""
    groups = {}
    for it in state["items"]:
        if it["type"] == "table":
            groups.setdefault(it.get("table_id", id(it)), []).append(it)
    return jsonify([{"table_id": k, "page": g[0]["page"], "label": g[0].get("label", ""),
                     "caption": g[0].get("caption", ""), "header": g[0].get("header", []),
                     "data_rows": sum(len(it.get("rows") or []) for it in g)}
                    for k, g in groups.items()])


@app.route("/cancel", methods=["POST"])
def cancel():
    data = request.get_json(silent=True) or {}
    upload_id = data.get("upload_id", "") if isinstance(data, dict) else ""
    if upload_id:
        with commit_lock:
            if job.get("active") and job.get("committing") and job.get("id") == upload_id:
                # The new document is already being switched in: cancelling now would half-apply it.
                return jsonify({"message": "Too late to cancel: the new document has just finished "
                                           "indexing and is being activated.", "cancelled": False})
            if len(cancelled_ids) > 50:
                cancelled_ids.clear()
            cancelled_ids.add(upload_id)  # the running upload (or one still arriving) checks this
    # No state reset: state is only replaced after a new document is fully indexed.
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

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"answer": "Invalid request: expected a JSON body with a \"question\".",
                        "used_retrieval": False}), 400
    question = data.get("question")
    if not isinstance(question, str):
        return jsonify({"answer": "Invalid request: \"question\" must be text.",
                        "used_retrieval": False}), 400
    query = question.strip()
    if not query:
        return jsonify({"answer": "Please type a question.", "used_retrieval": False})
    history = state["chat_history"]

    # ---- 1. Routing (rule-based, context-aware, no LLM call) ----
    if not needs_retrieval(query, history):
        try:
            answer = llm(f"Answer the following message naturally and briefly: {query}")
        except LLMError as e:
            return jsonify({"answer": str(e), "used_retrieval": False}), 503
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
    elif find_table_ref(query):
        resolved_query = query  # explicit table reference is self-contained: no LLM rewrite, no extra call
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

    # ---- 4. Named table lookup (Arabic or Roman numerals, e.g. "Table 4" == "Table IV") ----
    table_ref = find_table_ref(resolved_query)            # (normalised label, display) or None
    fig_match = FIG_REF.search(resolved_query)
    image_idx = [i for i, it in enumerate(items) if it["type"] == "image"]

    all_named_tables, named_tables, table_inferred = [], [], False
    if table_ref:
        all_named_tables = [i for i, it in enumerate(items)
                            if it["type"] == "table" and it.get("label") == table_ref[0]]
        named_tables = [i for i in all_named_tables
                        if page_no is None or items[i]["page"] == page_no]
        if not named_tables:  # caption not linked to a table: try to locate it from the page text
            named_tables = infer_unlabeled_table(table_ref[0], page_no, items)
            table_inferred = bool(named_tables)
        if not named_tables:
            # Never answer an explicit table request from unrelated chunks: that is how values got invented.
            disp = table_ref[1]
            if page_no is not None and all_named_tables:
                other = ", ".join(str(p) for p in sorted({items[i]["page"] for i in all_named_tables}))
                msg = f"{disp} was not found on page {page_no} (the extracted {disp} is on page {other})."
            elif page_no is not None:
                msg = f"{disp} was not found on page {page_no}."
            else:
                msg = f"{disp} was not found among the extracted tables."
            return _no_evidence(msg + " I can't reproduce or summarise its values and I won't guess "
                                "them. (It may be an image, or its caption may not have been "
                                "recognised during indexing.)", resolved_query)
    exact_table = bool(table_ref and named_tables)

    # ---- 5. Hybrid retrieval ----
    # An exact table request skips general retrieval: the table's own chunks (plus prose from its
    # page) are the evidence, so values from other tables / experiments can never be mixed in.
    if exact_table:
        hypothetical = ""
        top_idx, ranked = [], []
        best_score = float(max(RERANKER.predict(
            [[resolved_query, items[i]["text"]] for i in named_tables[:4]])))
    else:
        # HyDE only widens the dense search; skipped when the user points at a page / figure.
        use_hyde = USE_HYDE and page_no is None and not fig_match
        hypothetical = generate_hypothetical_answer(resolved_query) if use_hyde else ""
        top_idx, ranked, best_score = hybrid_retrieve(resolved_query, hypothetical)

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

    # For named-table questions, use only same-page prose that explicitly mentions
    # the requested table. This prevents unrelated experiments from entering the context.
    support_idx = []
    if exact_table:
        t_pages = {items[i]["page"] for i in named_tables}
        prose = [i for i, it in enumerate(items) if it["type"] == "text"
                 and it["page"] in t_pages and not numeric_heavy(it["text"])]
        # Whole passages only, never truncated: the table must be mentioned near the start and
        # no other table may be mentioned (see table_support_prose).
        mention = [i for i in prose if table_support_prose(items[i]["text"], table_ref[0])]
        support_idx = mention[:3]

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
    if exact_table:  # the named table first, then its page prose; no other tables, no general hits
        priority = ([focus_idx] if focus_idx is not None else []) + named_tables + support_idx
        merged = list(dict.fromkeys(priority))
    else:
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
    if table_inferred:
        notes.append(f"The caption of {table_ref[1]} was not linked to an extracted table; the table "
                     f"used is the only unlabeled table on the page where that caption appears.")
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
    # Exact reproduction is checked against table values only. Analytical table answers
    # are checked against the table plus the selected, table-specific supporting prose.
    table_reproduction = bool(exact_table and is_table_reproduction_request(resolved_query))
    reference_text = ("\n\n".join(it["text"] for it in selected if it["type"] == "table")
                      if table_reproduction else context)

    notice_rule = ""
    if notice:
        notice_rule = (f"\nIMPORTANT: {notice} Do not describe or invent what the missing "
                       f"diagram looks like. Say clearly that it was not available, and only "
                       f"report what the text context states.\n")

    def make_prompt(extra=""):
        if table_reproduction:  # A. exact reproduction request: copy-only rules
            return f"""You are answering a question about ONE extracted PDF table ({table_ref[1]}).
Rules:
- Copy method names, row labels, column headings and numbers exactly as written in the table blocks below. Do not round, convert, reorder or calculate numbers.
- Take numbers ONLY from the table blocks. The other passages are for explanation only; never take values from them.
- If a requested row, column or value is not in the table blocks, write "unavailable in the extracted table" for it. Never invent rows, methods or values.
- Use values from this table only; never mix in numbers from other tables or experiments.
- Mention the page number(s), e.g. (Page 12).
{notice_rule}{extra}
Context:
{context}

Question: {resolved_query}

Answer:"""
        if exact_table:  # B. analytical question about a named table
            return f"""You are answering a question about ONE extracted PDF table ({table_ref[1]}). The table blocks below are the authoritative data; any text passages only explain this table.
Rules:
- You may compare, rank, find the highest/lowest and do simple arithmetic (such as a difference) when the question asks for it and the table supports it.
- Attribute every number to the correct method (row) AND metric (column): write the method and the metric next to each value.
- Take numbers ONLY from the table blocks (or calculate them from those numbers). Use the text passages for explanation only; never copy numbers from them.
- If several rows share the best or worst value, name all of them (a tie).
- Use values from this table only; never mix in numbers from other tables or experiments.
- If the table does not contain enough information to answer, say so clearly instead of guessing. Never invent rows, methods or values.
- Mention the page number(s), e.g. (Page 12).
{notice_rule}{extra}
Context:
{context}

Question: {resolved_query}

Answer:"""
        return f"""Answer the question using only the context below.
The context includes text, tables (in markdown), and descriptions of images/diagrams.
Mention the page number(s) your answer comes from, e.g. (Page 12).
If the question is about a diagram, explain its components and how they relate.
If the context does not contain the answer, say that the document does not contain it. Never invent details.
{notice_rule}{extra}
Context:
{context}

Question: {resolved_query}

Answer:"""

    # ---- 11b. Answer generation (+ support check, one regeneration, cautious fallback) ----
    answer_mode, regenerated, verdict, detail = "llm", False, "SKIPPED", ""
    table_items = [items[i] for i in named_tables]
    # Table-aware attribution runs only for ANALYTICAL named-table answers, never for reproduction.
    analytic_items = table_items if (exact_table and not table_reproduction) else None

    if exact_table and EXACT_TABLE_VERBATIM and is_table_reproduction_request(resolved_query):
        # Exact reproduction: print the extracted table as is. No LLM text -> nothing to fabricate.
        answer_mode = "verbatim_table"
        table_md, n_rows, had_empty = render_table_verbatim(table_items, table_ref[1])
        answer = f"{table_ref[1]}, copied verbatim from the extracted PDF table:\n\n{table_md}"
        asked = requested_row_count(resolved_query)
        if asked is not None and asked != n_rows:
            answer += (f"\n\nNote: you asked for {asked}, but the extracted table has {n_rows} data "
                       f"row(s). I did not add anything that was not extracted.")
        if had_empty:
            answer += "\n\nCells marked 'unavailable' were empty in the extraction."
    else:
        answer = llm(make_prompt(), temperature=0 if exact_table else None)
        # The free numeric guard always runs for exact table requests; the LLM judge only when
        # CHECK_FAITHFULNESS is on. Both are heuristics, not proof of correctness.
        if CHECK_FAITHFULNESS or exact_table:
            verdict, detail = verify_answer(answer, context, resolved_query, reference_text,
                                            use_llm=CHECK_FAITHFULNESS, table_items=analytic_items)
            attempts = 0
            while verdict == "NO" and attempts < FAITHFULNESS_RETRIES:
                attempts += 1
                regenerated = True
                reason = f" ({detail})" if detail else ""
                answer = llm(make_prompt(
                    "\nA reviewer found statements in an earlier draft that the context does not "
                    f"support{reason}. Write a new answer using ONLY facts stated explicitly in the "
                    "context. Leave out anything you cannot find there, and say what is not available.\n"),
                    temperature=0)
                verdict, detail = verify_answer(answer, context, resolved_query, reference_text,
                                                use_llm=CHECK_FAITHFULNESS, table_items=analytic_items)
            if verdict == "NO":
                answer_mode = "cautious"
                if exact_table:
                    table_md, _, _ = render_table_verbatim(table_items, table_ref[1])
                    answer = ("I couldn't write an answer about this table that I could confirm against "
                              "the extracted values, so here is the table exactly as extracted:\n\n"
                              + table_md)
                else:
                    answer = cautious_answer(selected)

    shown_answer = answer
    if verdict == "UNCLEAR":
        shown_answer += ("\n\n⚠️ The automatic support check was inconclusive. Please verify the "
                         "answer against the source pages.")
    if notice:
        shown_answer = f"⚠️ {notice}\n\n{shown_answer}"

    if answer_mode == "verbatim_table" or not (CHECK_FAITHFULNESS or exact_table):
        faithfulness = "skipped"
    elif verdict == "SKIPPED":
        faithfulness = "skipped"
    else:
        faithfulness = verdict + (f"\n{detail}" if detail else "")

    history.append({"question": query, "answer": answer, "resolved": resolved_query,
                    "retrieved": True})

    sources = sorted({(it["page"], it["type"]) for it in selected})
    return jsonify({
        "answer": shown_answer,
        "used_retrieval": True,
        "resolved_query": resolved_query,
        "hypothetical_answer": hypothetical,   # debug only: never used as evidence or in the answer
        "faithfulness": faithfulness,
        "faithfulness_note": ("Automatic heuristic check (numeric match + LLM judge). It can miss "
                              "errors or raise false alarms and does not guarantee correctness."),
        "answer_mode": answer_mode,            # llm | verbatim_table | cautious
        "regenerated": regenerated,
        "best_score": best_score,
        "notice": notice,
        "top_chunks": [it["text"] for it in selected],
        "sources": [{"page": p, "type": t} for p, t in sources],
        "images": [{"url": f"/media/{it['image']}", "page": it["page"], "caption": it["text"]}
                   for it in shown_images],
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, threaded=True)  # reloader would load the models twice (RAM!)