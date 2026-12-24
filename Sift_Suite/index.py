"""Module 2 - Sift: ranked retrieval (BM25 / TF-IDF cosine), "more like this" and Ward clustering.

Improvement over the original Sift: both models now share ONE analyser (same stop words and
token pattern), which removes the tokenisation mismatch noted in the original report.
"""
import html
import re

import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b"
S = {}
DOCS = []


def build(docs):
    DOCS[:] = docs
    S.clear()
    texts = [d["text"] for d in docs]
    if not texts:
        return
    cv = CountVectorizer(stop_words="english", token_pattern=TOKEN)
    tf = cv.fit_transform(texts).toarray().astype(float)
    df = (tf > 0).sum(0)
    S.update(cv=cv, tf=tf, terms=np.array(cv.get_feature_names_out()),
             idf=np.log(1 + (len(texts) - df + 0.5) / (df + 0.5)), dl=tf.sum(1), avg=max(tf.sum(1).mean(), 1))
    tv = TfidfVectorizer(vocabulary=cv.vocabulary_, sublinear_tf=True, stop_words="english", token_pattern=TOKEN)
    S["tv"], S["X"] = tv, tv.fit_transform(texts).toarray()


def snippet(text, words):
    m = re.search("|".join(map(re.escape, words)), text, re.I) if words else None
    a = max((m.start() if m else 0) - 70, 0)
    s = html.escape(text[a:a + 240])
    if words:
        s = re.sub("(" + "|".join(map(re.escape, words)) + ")", r"<mark>\1</mark>", s, flags=re.I)
    return ("… " if a else "") + s + " …"


def search(q, model="bm25"):
    if not q or not S:
        return []
    qi = np.nonzero(S["cv"].transform([q]).toarray()[0])[0]
    if not len(qi):
        return []
    if model == "bm25":
        tf, k1, b = S["tf"][:, qi], 1.5, 0.75
        w = S["idf"][qi] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * S["dl"][:, None] / S["avg"]))
    else:
        w = S["X"][:, qi] * S["tv"].transform([q]).toarray()[0][qi]
    sc = w.sum(1)
    order = [i for i in np.argsort(-sc) if sc[i] > 0][:10]
    words = [S["terms"][j] for j in qi]
    return [{"id": DOCS[i]["id"], "name": DOCS[i]["name"], "url": DOCS[i].get("url"), "score": round(float(sc[i]), 3),
             "rel": float(sc[i] / sc[order[0]]), "terms": [S["terms"][qi[j]] for j in np.argsort(-w[i])[:3] if w[i][j] > 0],
             "snippet": snippet(DOCS[i]["text"], words)} for i in order]


def similar(doc_id):
    idx = next((i for i, d in enumerate(DOCS) if d["id"] == doc_id), None)
    if idx is None or not S:
        return []
    sim = S["X"] @ S["X"][idx]
    return [{"id": DOCS[i]["id"], "name": DOCS[i]["name"], "sim": round(float(sim[i]), 2)}
            for i in np.argsort(-sim) if i != idx][:5]


def top_terms(doc_ids, n=3):
    """Label for any set of documents: the highest mean TF-IDF terms."""
    pos = [i for i, d in enumerate(DOCS) if d["id"] in set(doc_ids)]
    if not S or not pos:
        return []
    return [str(t) for t in S["terms"][np.argsort(-S["X"][pos].mean(0))[:n]]]


def explore(k):
    n = len(DOCS)
    if n < 3:
        return {"error": "Add at least 3 documents to explore."}
    k = max(2, min(k, n - 1))
    Z = linkage(S["X"], "ward")
    lab = fcluster(Z, k, "maxclust")
    ids = sorted(set(lab))
    gi = {c: g for g, c in enumerate(ids)}
    cut = float((Z[n - k - 1, 2] + Z[n - k, 2]) / 2)
    groups = []
    for c in ids:
        idx = np.where(lab == c)[0]
        groups.append({"label": " · ".join(S["terms"][np.argsort(-S["X"][idx].mean(0))[:3]]),
                       "docs": [{"id": DOCS[i]["id"], "name": DOCS[i]["name"]} for i in idx]})
    d = dendrogram(Z, no_plot=True)
    leaves, lc = d["leaves"], []
    for ic, dc in zip(d["icoord"], d["dcoord"]):
        lc.append(-1 if max(dc) > cut else gi[lab[leaves[int((min(ic) - 5) / 10)]]])
    return {"groups": groups, "cut": cut, "ic": d["icoord"], "dc": d["dcoord"], "lc": lc,
            "leaves": [{"name": DOCS[i]["name"], "g": gi[lab[i]]} for i in leaves]}
