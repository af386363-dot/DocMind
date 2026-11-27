"""
train_relevance.py
------------------
Trains and evaluates a TF-IDF + Logistic Regression relevance model on the
Kaggle CISI dataset, then saves it to trained_models/relevance_model.joblib

Run from the project folder:
    python train_relevance.py
    python train_relevance.py --data-dir data/cisi --seed 42
"""

import argparse
import random
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler

from ml_relevance import DEFAULT_MODEL_PATH, PairFeaturizer, load_cisi

K = 10  # cut-off for Precision@K and Recall@K


# ---------------------------------------------------------------------------
# Building training pairs
# ---------------------------------------------------------------------------
def build_pairs(query_ids, relevant, all_doc_ids, cosine_rank, rng, n_random=2, n_hard=2):
    """Return a list of (query_id, doc_id, label).

    Positives: every judged-relevant document of the query.
    Negatives: for each positive, `n_random` random unjudged documents plus
    `n_hard` unjudged documents taken from the query's top-50 TF-IDF matches.
    Hard negatives teach the model to separate look-alikes, but they are also
    the most likely to be relevant documents nobody judged (label noise).
    """
    pairs = []
    for qid in query_ids:
        pos = sorted(relevant[qid])
        unjudged = [d for d in all_doc_ids if d not in relevant[qid]]
        hard_pool = [d for d in cosine_rank[qid][:50] if d not in relevant[qid]]
        for d in pos:
            pairs.append((qid, d, 1))
        for _ in pos:
            for d in rng.sample(unjudged, n_random):
                pairs.append((qid, d, 0))
            if hard_pool:
                for d in rng.sample(hard_pool, min(n_hard, len(hard_pool))):
                    pairs.append((qid, d, 0))
    return pairs


def pairs_to_matrix(pairs, feat, Q_all, D_all, q_index, d_index):
    qi = [q_index[q] for q, _, _ in pairs]
    di = [d_index[d] for _, d, _ in pairs]
    y = np.array([lab for _, _, lab in pairs])
    return feat.pair_features(Q_all[qi], D_all[di]), y


# ---------------------------------------------------------------------------
# Ranking evaluation: score EVERY document for each query
# ---------------------------------------------------------------------------
def rank_metrics(scores_fn, query_ids, relevant, doc_ids, Q_all, D_all, q_index, k=K):
    p_at_k, r_at_k, rr = [], [], []
    n_docs = len(doc_ids)
    for qid in query_ids:
        q_rows = sparse.vstack([Q_all[q_index[qid]]] * n_docs, format="csr")
        scores = scores_fn(q_rows, D_all)
        order = np.argsort(-scores)
        ranked_ids = [doc_ids[i] for i in order]
        rel = relevant[qid]
        hits_at_k = sum(1 for d in ranked_ids[:k] if d in rel)
        p_at_k.append(hits_at_k / k)
        r_at_k.append(hits_at_k / len(rel))
        first = next((i for i, d in enumerate(ranked_ids, 1) if d in rel), None)
        rr.append(1.0 / first if first else 0.0)
    return {"P@K": float(np.mean(p_at_k)), "R@K": float(np.mean(r_at_k)), "MRR": float(np.mean(rr))}


def fit_classifier(X, y, C):
    clf = make_pipeline(
        MaxAbsScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
    )
    return clf.fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/cisi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 1-3. Load documents, queries and relevance judgments
    docs, queries, relevant = load_cisi(args.data_dir)
    judged = sorted(q for q in queries if q in relevant)
    doc_ids = sorted(docs)
    print(f"Documents: {len(docs)} | Queries: {len(queries)} | "
          f"Queries WITH judgments: {len(judged)} | Judged pairs: {sum(len(v) for v in relevant.values())}")
    print("Queries without any judgment are skipped (nothing to learn or evaluate from).")

    # 6. Split by QUERY so no query appears in both train and test
    shuffled = judged[:]
    rng.shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * args.test_fraction))
    test_q, train_q = sorted(shuffled[:n_test]), sorted(shuffled[n_test:])
    print(f"Train queries: {len(train_q)} | Test queries: {len(test_q)}\n")

    # TF-IDF vocabulary/IDF is learned from document text only (no labels).
    def make_featurizer(use_product):
        return PairFeaturizer(use_product=use_product).fit([docs[d] for d in doc_ids])

    base_feat = make_featurizer(False)
    D_all = base_feat.vectorize([docs[d] for d in doc_ids])
    q_ids_all = sorted(queries)
    Q_all = base_feat.vectorize([queries[q] for q in q_ids_all])
    q_index = {q: i for i, q in enumerate(q_ids_all)}
    d_index = {d: i for i, d in enumerate(doc_ids)}

    # TF-IDF cosine ranking per query (used for hard negatives and as a baseline)
    cos = (Q_all @ D_all.T).toarray()
    cosine_rank = {q: [doc_ids[j] for j in np.argsort(-cos[q_index[q]])] for q in q_ids_all}

    # Baseline: rank by plain TF-IDF cosine similarity (no learning at all)
    def cosine_scores(Q, D):
        return np.asarray(Q.multiply(D).sum(axis=1)).ravel()

    baseline = rank_metrics(cosine_scores, test_q, relevant, doc_ids, Q_all, D_all, q_index)

    # 7. Choose settings (hard negatives or not, product features or not, C) using
    #    ONLY the training queries (query-grouped cross-validation). The test
    #    queries are never used for any choice.
    print("Choosing settings with 5-fold query-grouped CV on the training queries...")
    cv_results = {}
    for n_hard in (0, 2):
        pairs_h = build_pairs(train_q, relevant, doc_ids, cosine_rank, random.Random(args.seed), n_hard=n_hard)
        groups = np.array([q for q, _, _ in pairs_h])
        for use_product in (False, True):
            feat = make_featurizer(use_product)
            X_all, y_all = pairs_to_matrix(pairs_h, feat, Q_all, D_all, q_index, d_index)
            for C in (0.1, 1.0, 10.0):
                mrrs = []
                for tr, va in GroupKFold(n_splits=5).split(X_all, y_all, groups):
                    clf = fit_classifier(X_all[tr], y_all[tr], C)
                    val_q = sorted(set(groups[va]))
                    m = rank_metrics(
                        lambda Q, D: clf.predict_proba(feat.pair_features(Q, D))[:, 1],
                        val_q, relevant, doc_ids, Q_all, D_all, q_index)
                    mrrs.append(m["MRR"])
                key = (n_hard, use_product, C)
                cv_results[key] = float(np.mean(mrrs))
                print(f"  hard_neg={n_hard}  use_product={use_product!s:5}  C={C:<5}  CV MRR={cv_results[key]:.4f}")
    best_hard, best_product, best_C = max(cv_results, key=cv_results.get)
    print(f"Selected: hard_neg={best_hard}, use_product={best_product}, C={best_C}\n")

    # 7. Final training on all training queries with the selected settings
    feat = make_featurizer(best_product)
    train_pairs_all = build_pairs(train_q, relevant, doc_ids, cosine_rank,
                                  random.Random(args.seed), n_hard=best_hard)
    X_train, y_train = pairs_to_matrix(train_pairs_all, feat, Q_all, D_all, q_index, d_index)
    clf = fit_classifier(X_train, y_train, best_C)
    print(f"Training pairs: {len(y_train)} ({int(y_train.sum())} positive, "
          f"{int((y_train == 0).sum())} negative)")

    # 8a. Classification metrics on held-out test pairs (same sampling scheme)
    test_pairs = build_pairs(test_q, relevant, doc_ids, cosine_rank,
                             random.Random(args.seed + 1), n_hard=best_hard)
    X_test, y_test = pairs_to_matrix(test_pairs, feat, Q_all, D_all, q_index, d_index)
    pred = clf.predict(X_test)
    print(f"\n=== Classification on test pairs ({len(y_test)} pairs, "
          f"{int(y_test.sum())} positive) ===")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, pred, zero_division=0):.4f}")
    print(f"F1       : {f1_score(y_test, pred, zero_division=0):.4f}")
    print(f"(Always predicting 'not relevant' would score accuracy "
          f"{1 - y_test.mean():.4f}, so accuracy alone is misleading here.)")

    # 8b. Retrieval metrics: rank all 1460 documents for each test query
    model_metrics = rank_metrics(
        lambda Q, D: clf.predict_proba(feat.pair_features(Q, D))[:, 1],
        test_q, relevant, doc_ids, Q_all, D_all, q_index)
    print(f"\n=== Ranking all {len(doc_ids)} documents, {len(test_q)} test queries ===")
    print(f"{'':28}{'P@'+str(K):>9}{'R@'+str(K):>9}{'MRR':>9}")
    for name, m in (("TF-IDF cosine (no learning)", baseline), ("Logistic Regression model", model_metrics)):
        print(f"{name:28}{m['P@K']:>9.4f}{m['R@K']:>9.4f}{m['MRR']:>9.4f}")
    print("Note: documents nobody judged count as wrong here, so all ranking scores are pessimistic.")

    # 9. Save
    DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "featurizer": feat,
        "classifier": clf,
        "meta": {"n_hard_negatives": best_hard, "use_product": best_product, "C": best_C, "seed": args.seed,
                 "train_queries": train_q, "test_queries": test_q,
                 "test_metrics": model_metrics, "baseline_metrics": baseline},
    }, DEFAULT_MODEL_PATH)
    print(f"\nSaved model to {DEFAULT_MODEL_PATH}")


if __name__ == "__main__":
    main()