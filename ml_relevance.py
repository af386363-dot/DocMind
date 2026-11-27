"""
ml_relevance.py
---------------
Shared code for the custom relevance model.

Both train_relevance.py (training) and the RAG app (inference) import from
this file, so the preprocessing and features are identical in both places.

Model idea: for a (query, document) pair, build features that describe how
well the two texts match (TF-IDF cosine, term overlap, shared-term weights),
then let Logistic Regression estimate P(relevant).
"""

import math
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_MODEL_PATH = Path("trained_models") / "relevance_model.joblib"


# ---------------------------------------------------------------------------
# 1. Parsing the CISI files (format verified on the Kaggle archive:
#    CISI.ALL / CISI.QRY use ".I id" + ".T/.A/.W/.X" markers, CISI.REL has
#    4 whitespace-separated columns: query_id doc_id 0 0.000000)
# ---------------------------------------------------------------------------
_MARKER = re.compile(r"^\.([ITAWBXKC])(\s|$)")


def parse_marked_file(path):
    """Parse CISI.ALL or CISI.QRY into {id: {field_letter: text}}."""
    records = {}
    current_id = None
    field = None
    fields = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = _MARKER.match(line)
            if m:
                letter = m.group(1)
                if letter == "I":
                    if current_id is not None:
                        records[current_id] = {k: " ".join(v) for k, v in fields.items()}
                    current_id = int(line.split()[1])
                    fields = defaultdict(list)
                    field = None
                else:
                    field = letter
            elif field is not None:
                fields[field].append(line.strip())
    if current_id is not None:
        records[current_id] = {k: " ".join(v) for k, v in fields.items()}
    return records


def load_cisi(data_dir):
    """Return (docs, queries, relevant) where
    docs, queries: {id: text};  relevant: {query_id: set(doc_ids)}."""
    data_dir = Path(data_dir)
    raw_docs = parse_marked_file(data_dir / "CISI.ALL")
    raw_qrys = parse_marked_file(data_dir / "CISI.QRY")

    # Document text = title + abstract. The .X field holds citation links,
    # not content, so it is deliberately ignored.
    docs = {i: (r.get("T", "") + " " + r.get("W", "")).strip() for i, r in raw_docs.items()}
    queries = {i: r.get("W", "").strip() for i, r in raw_qrys.items()}

    relevant = defaultdict(set)
    with open(data_dir / "CISI.REL", "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                relevant[int(parts[0])].add(int(parts[1]))
    return docs, queries, dict(relevant)


# ---------------------------------------------------------------------------
# 2. Features for query-document pairs
# ---------------------------------------------------------------------------
class PairFeaturizer:
    """Turns (query, document) text pairs into a numeric feature matrix.

    Dense features (6):  cosine, query coverage, jaccard, log shared terms,
                         log doc length, log query length
    Sparse features:     element-wise product of the two TF-IDF vectors
                         (optional) - one column per vocabulary word, nonzero
                         only for words that appear in BOTH texts.
    """

    N_DENSE = 6

    def __init__(self, use_product=True, max_features=20000):
        self.use_product = use_product
        self.max_features = max_features
        self.tfidf = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            sublinear_tf=True,
            max_features=max_features,
        )

    def fit(self, corpus_texts):
        """Learn vocabulary and IDF from the document collection only
        (no labels are used, so this does not leak relevance information)."""
        self.tfidf.fit(corpus_texts)
        return self

    def vectorize(self, texts):
        return self.tfidf.transform(texts)

    def pair_features(self, Q, D):
        """Q and D are TF-IDF matrices with the same number of rows;
        row i of Q is paired with row i of D."""
        cosine = np.asarray(Q.multiply(D).sum(axis=1)).ravel()  # rows are L2-normalised

        Qb = (Q > 0).astype(np.float32)
        Db = (D > 0).astype(np.float32)
        shared = np.asarray(Qb.multiply(Db).sum(axis=1)).ravel()
        nq = np.asarray(Qb.sum(axis=1)).ravel()
        nd = np.asarray(Db.sum(axis=1)).ravel()

        coverage = shared / np.maximum(nq, 1)
        jaccard = shared / np.maximum(nq + nd - shared, 1)
        dense = np.column_stack([
            cosine,
            coverage,
            jaccard,
            np.log1p(shared),
            np.log1p(nd),
            np.log1p(nq),
        ])
        dense_sp = sparse.csr_matrix(dense)
        if not self.use_product:
            return dense_sp
        return sparse.hstack([dense_sp, Q.multiply(D)], format="csr")

    def transform(self, query_texts, doc_texts):
        return self.pair_features(self.vectorize(query_texts), self.vectorize(doc_texts))


# ---------------------------------------------------------------------------
# 3. Inference helpers (what the RAG app will call)
# ---------------------------------------------------------------------------
_cache = {}


def load_model(path=DEFAULT_MODEL_PATH):
    """Load the saved model bundle once and reuse it."""
    path = str(path)
    if path not in _cache:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found. Run train_relevance.py first to create it."
            )
        _cache[path] = joblib.load(path)
    return _cache[path]


def score_pairs(query, documents, path=DEFAULT_MODEL_PATH):
    """Return a list of P(relevant) values, one per document, for one query."""
    if not documents:
        return []
    bundle = load_model(path)
    feat, clf = bundle["featurizer"], bundle["classifier"]
    q_vec = feat.vectorize([query])
    d_mat = feat.vectorize(list(documents))
    q_mat = sparse.vstack([q_vec] * d_mat.shape[0], format="csr")
    X = feat.pair_features(q_mat, d_mat)
    return clf.predict_proba(X)[:, 1].tolist()


def score_pair(query, document, path=DEFAULT_MODEL_PATH):
    """Score a single query-document pair."""
    return score_pairs(query, [document], path)[0]