"""Module 5 - Opinion mining and sentiment analysis (lexicon based, written from scratch).

Document and sentence sentiment, subjectivity, opinion-lexicon expansion, aspect-based
mining, comparative opinions, opinion search, opinion-spam detection, review utility and
a recommender that uses social context.
"""
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP, TfidfVectorizer


def _lex(s):
    return {w: float(v) for w, v in (x.split(":") for x in s.split())}


LEX = _lex("""good:1.5 great:2.5 excellent:3 amazing:3 awesome:3 fantastic:3 love:2.5 loved:2.5 like:1 nice:1.5 perfect:3
best:3 superb:3 brilliant:2.5 impressive:2 solid:1.5 smooth:1.5 fast:1.5 reliable:2 comfortable:2 beautiful:2 bright:1.5
sharp:1.5 lightweight:1 durable:2 affordable:1.5 recommend:2 happy:2 satisfied:2 worth:1.5 easy:1 clear:1 quiet:1
responsive:1.5 premium:1.5 elegant:2 stunning:2.5 wonderful:2.5 pleasant:1.5 helpful:1.5 polished:1.5 fun:1.5 enjoy:2
enjoyed:2 bad:-1.5 terrible:-3 awful:-3 horrible:-3 poor:-2 worst:-3 hate:-2.5 disappointing:-2 disappointed:-2 slow:-1.5
broken:-2.5 cheap:-1 expensive:-1.5 ugly:-2 useless:-2.5 uncomfortable:-2 noisy:-1.5 heavy:-1 fragile:-1.5 unreliable:-2
buggy:-2 annoying:-2 overpriced:-2 flaw:-1.5 flawed:-1.5 problem:-1.5 problems:-1.5 issue:-1 issues:-1 defective:-2.5
garbage:-3 junk:-3 waste:-2.5 avoid:-2 regret:-2.5 mediocre:-1.5 weak:-1.5 dim:-1.5 blurry:-2 frustrating:-2 painful:-2
lacking:-1.5 unusable:-3""")
NEGATORS = {"not", "no", "never", "hardly", "barely", "cannot", "without"}
INTENS = {"very": 1.4, "really": 1.3, "extremely": 1.7, "incredibly": 1.7, "absolutely": 1.6, "so": 1.3, "quite": 1.2,
          "too": 1.3, "slightly": 0.6, "somewhat": 0.7, "fairly": 0.8}
COPULA = {"is", "are", "was", "were", "feels", "feel", "looks", "seems", "very", "really", "so", "quite", "too", "extremely", "and", "but"}
CUE = re.compile(r"\b(i|we) (think|feel|believe|love|hate|recommend|prefer|like|enjoy)\b|in my opinion")
DET = {"the", "a", "an", "its", "this", "my", "their", "our", "his", "her", "that", "your"}
ASP_STOP = {"overall", "thing", "things", "product", "one", "got", "get", "bought", "use", "used", "using", "time", "day", "week",
            "weeks", "month", "months", "year", "days", "since", "make", "makes", "feels", "feel", "life", "june", "march", "september"}
COMP = {"better": 1, "worse": -1, "faster": 1, "slower": -1, "brighter": 1, "dimmer": -1, "sharper": 1, "lighter": 1,
        "heavier": -1, "cheaper": 1, "pricier": -1, "quieter": 1, "smoother": 1, "stronger": 1, "weaker": -1, "clearer": 1,
        "nicer": 1, "more comfortable": 1, "less comfortable": -1, "more expensive": -1, "less expensive": 1,
        "more reliable": 1, "less reliable": -1}
COMP_RE = re.compile(r"\b(" + "|".join(sorted(COMP, key=len, reverse=True)) + r")\b((?:\s+\w+){0,2})\s+than\b")
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?|[,;!?]")


# ---------------- sentiment, subjectivity ----------------
def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def tokens(s):
    return TOK.findall(s.lower())


def score_tokens(toks, lex):
    """Sum of opinion-word scores with negation (3-word window), intensifiers and 'but' weighting."""
    but = toks.index("but") if "but" in toks else -1
    hits, total = [], 0.0
    for i, t in enumerate(toks):
        v = lex.get(t)
        if v is None:
            continue
        if i and toks[i - 1] in INTENS:
            v *= INTENS[toks[i - 1]]
        if any(p in NEGATORS or p.endswith("n't") for p in toks[max(0, i - 3):i]):
            v *= -0.75
        if but >= 0:
            v *= 1.4 if i > but else 0.7
        hits.append((i, t, v))
        total += v
    return total, hits


def polarity(total):
    return total / (total * total + 6) ** 0.5


def label_of(x, t=0.15):
    return "positive" if x > t else "negative" if x < -t else "neutral"


def analyse_text(text, lex):
    out = []
    for s in sentences(text):
        toks = tokens(s)
        total, hits = score_tokens(toks, lex)
        subj = bool(hits) or bool(CUE.search(s.lower()))
        sc = polarity(total)
        out.append({"text": s, "toks": toks, "hits": hits, "score": sc, "subjective": subj,
                    "label": label_of(sc) if subj else "objective"})
    return out


def analyse_units(units, lex):
    res = []
    for u in units:
        sents = analyse_text(u["text"], lex)
        subj = [s["score"] for s in sents if s["subjective"]]
        sc = float(np.mean(subj)) if subj else 0.0
        res.append({**u, "sents": sents, "score": sc, "label": label_of(sc, 0.1),
                    "subjectivity": len(subj) / len(sents) if sents else 0.0})
    return res


def accuracy(analysed):
    """Agreement between review sentiment and star rating (4-5 positive, 1-2 negative)."""
    ok = n = 0
    for u in analysed:
        if u["rating"] is None or u["rating"] == 3:
            continue
        n += 1
        ok += (u["label"] == "positive") == (u["rating"] >= 4) and u["label"] != "neutral"
    return {"accuracy": round(ok / n, 3) if n else None, "n": n}


# ---------------- opinion lexicon expansion ----------------
def expand_lexicon(units, rounds=3, min_votes=2):
    """Bootstrap new opinion words from conjunctions: 'and' keeps polarity, 'but' flips it."""
    lex, new = dict(LEX), {}
    toks_all = [tokens(s) for u in units for s in sentences(u["text"])]
    for _ in range(rounds):
        votes, found = defaultdict(float), defaultdict(int)
        for toks in toks_all:
            for i, t in enumerate(toks):
                if t not in ("and", "but", "yet") or i < 1 or i + 1 >= len(toks):
                    continue
                li = i - 2 if toks[i - 1] == "," and i >= 2 else i - 1
                a, b, sign = toks[li], toks[i + 1], (1 if t == "and" else -1)
                a_ok = li > 0 and toks[li - 1] in COPULA | {","}
                b_end = i + 2 >= len(toks) or toks[i + 2] in {",", ";", "!", "?", "and", "but", "yet"}
                for known, cand, ok in ((a, b, b_end), (b, a, a_ok)):
                    if known in lex and cand not in lex and cand.isalpha() and cand not in STOP and len(cand) > 2 and ok:
                        votes[cand] += sign * (1 if lex[known] > 0 else -1)
                        found[cand] += 1
        added = False
        for w, v in votes.items():
            if abs(v) >= min_votes:
                lex[w] = 1.5 if v > 0 else -1.5
                new[w] = {"word": w, "polarity": "positive" if v > 0 else "negative", "votes": abs(v), "seen": found[w]}
                added = True
        if not added:
            break
    return lex, sorted(new.values(), key=lambda d: -d["votes"])


# ---------------- aspect based mining ----------------
def find_aspects(analysed, lex, exclude=(), min_count=4, top=10):
    exclude = set(exclude)
    total, afterdet, co = Counter(), Counter(), Counter()

    def cand(t):
        return (t.isalpha() and len(t) > 2 and t not in STOP and t not in lex and t not in INTENS and t not in NEGATORS
                and t not in exclude and t not in ASP_STOP and not t.endswith("ly"))
    for u in analysed:
        for s in u["sents"]:
            toks = s["toks"]
            for i, t in enumerate(toks):
                if cand(t):
                    total[t] += 1
                    if (i and toks[i - 1] in DET) or (i > 1 and toks[i - 2] in DET):
                        afterdet[t] += 1
            if s["hits"]:
                near = {toks[j] for h in s["hits"] for j in range(max(0, h[0] - 4), min(len(toks), h[0] + 5)) if cand(toks[j])}
                co.update(near)
    return [t for t, c in co.most_common() if c >= min_count and afterdet[t] / total[t] >= 0.4][:top]


def aspect_opinions(analysed, aspects):
    """(unit index, aspect, value) for each aspect mention with an opinion word within 5 tokens."""
    out = []
    for ui, u in enumerate(analysed):
        for s in u["sents"]:
            for j, t in enumerate(s["toks"]):
                if t in aspects and s["hits"]:
                    h = min(s["hits"], key=lambda h: abs(h[0] - j))
                    if abs(h[0] - j) <= 5:
                        out.append((ui, t, h[2]))
    return out


# ---------------- comparative opinions ----------------
def _find(names, text):
    low = text.lower()
    return [n for n in names if n.lower() in low]


def comparatives(analysed, names, aspects=()):
    """'X is better than Y' / 'I prefer X over Y' / 'X beats Y' -> (winner, loser) pairs."""
    names = sorted(set(names), key=len, reverse=True)
    out = []
    for u in analysed:
        for s in u["sents"]:
            low = s["text"].lower()
            m = COMP_RE.search(low)
            winner = loser = None
            if m:
                left, right = _find(names, low[:m.start()]), _find(names, low[m.end():])
                left = left or [u["title"]]
                if right and left[0] != right[0]:
                    winner, loser = (left[0], right[0]) if COMP[m.group(1)] > 0 else (right[0], left[0])
                    asp = [w for w in m.group(2).split() if w in aspects]
            else:
                p = re.search(r"prefer (.+?) (?:over|to) (.+)", low)
                v = re.search(r"(.+?) (?:beats|outperforms) (.+)", low)
                if p or v:
                    mm = p or v
                    l, r = _find(names, mm.group(1)), _find(names, mm.group(2))
                    if l and r and l[0] != r[0]:
                        winner, loser, asp = l[0], r[0], []
            if winner:
                out.append({"winner": winner, "loser": loser, "aspect": asp[0] if asp else "", "sentence": s["text"], "page": u["title"]})
    return out


def leaderboard(pairs):
    sc = defaultdict(lambda: [0, 0])
    for p in pairs:
        sc[p["winner"]][0] += 1
        sc[p["loser"]][1] += 1
    return sorted(({"name": n, "wins": w, "losses": l, "net": w - l} for n, (w, l) in sc.items()), key=lambda d: -d["net"])


# ---------------- opinion search ----------------
def sentence_index(analysed):
    rows = [{"doc": u["doc"], "title": u["title"], "user": u["user"], "rating": u["rating"], "text": s["text"],
             "score": s["score"], "label": s["label"]} for u in analysed for s in u["sents"] if s["subjective"]]
    if not rows:
        return None
    tv = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    X = tv.fit_transform([r["text"] for r in rows])
    return {"rows": rows, "tv": tv, "X": X}


def opinion_search(idx, q, pol="any", n=10):
    if not idx or not q.strip():
        return {"results": [], "summary": {}}
    qv = idx["tv"].transform([q])
    sim = (idx["X"] @ qv.T).toarray().ravel()
    order = [i for i in np.argsort(-sim) if sim[i] > 0]
    pool = order[:60]
    summ = Counter(idx["rows"][i]["label"] for i in pool)
    per = defaultdict(list)
    for i in pool:
        per[idx["rows"][i]["title"]].append(idx["rows"][i]["score"])
    if pol != "any":
        order = [i for i in order if idx["rows"][i]["label"] == pol]
    return {"results": [{**{k: v for k, v in idx["rows"][i].items()}, "match": round(float(sim[i]), 3)} for i in order[:n]],
            "summary": dict(summ), "by_page": sorted(({"title": t, "mean": round(float(np.mean(v)), 2), "n": len(v)}
                                                       for t, v in per.items()), key=lambda d: -d["mean"])}


# ---------------- opinion spam ----------------
def spam_detect(analysed):
    rows = [u for u in analysed if u["user"]]
    if len(rows) < 3:
        return []
    X = TfidfVectorizer().fit_transform([u["text"] for u in rows])
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0)
    by_user = defaultdict(list)
    for u in rows:
        by_user[u["user"]].append(u["rating"])
    out = []
    for i, u in enumerate(rows):
        flags = []
        d = int((sim[i] >= 0.85).sum())
        if d:
            flags.append(f"near-duplicate of {d} other review(s)")
        if u["rating"] is not None and ((u["rating"] >= 4 and u["score"] <= -0.3) or (u["rating"] <= 2 and u["score"] >= 0.3)):
            flags.append("rating contradicts text")
        r = [x for x in by_user[u["user"]] if x is not None]
        if len(r) >= 4 and sum(x in (1, 5) for x in r) / len(r) >= 0.9:
            flags.append("reviewer only gives 1 or 5 stars")
        if len(u["text"].split()) < 10 and u["text"].count("!") >= 2:
            flags.append("short hype text")
        out.append({"rid": u["rid"], "doc": u["doc"], "title": u["title"], "user": u["user"], "rating": u["rating"],
                    "text": u["text"], "flags": flags, "spam": len(flags) >= 2})
    return out


# ---------------- review utility ----------------
def utility(analysed, aspects, spam_ids):
    comps = {id(u): 0 for u in analysed}
    out = []
    for u in analysed:
        words = len(u["text"].split())
        asp = {t for s in u["sents"] for t in s["toks"] if t in aspects}
        has_comp = any(COMP_RE.search(s["text"].lower()) for s in u["sents"])
        bal = 1.0 if 0 < u["subjectivity"] < 1 else 0.5
        score = 100 * (0.35 * min(words, 60) / 60 + 0.35 * min(len(asp), 4) / 4 + 0.2 * bal + 0.1 * has_comp)
        if u["rid"] in spam_ids:
            score *= 0.2
        out.append({"rid": u["rid"], "title": u["title"], "user": u["user"], "text": u["text"], "utility": round(score, 1),
                    "helpful": u.get("helpful", 0), "aspects": sorted(asp)})
    votes = [o["helpful"] for o in out]
    rho = spearmanr([o["utility"] for o in out], votes)[0] if len(out) > 3 and len(set(votes)) > 1 else None
    return out, (round(float(rho), 3) if rho is not None else None)


# ---------------- recommender with social context ----------------
def ratings_matrix(analysed, drop=()):
    R = defaultdict(dict)
    for u in analysed:
        if u["user"] and u["rating"] is not None and u["rid"] not in drop:
            R[u["user"]][u["doc"]] = u["rating"]
    return R


def _mean(d):
    return sum(d.values()) / len(d) if d else 3.0


def predict(R, follows, u, i, method="social", k=5, lam=0.5):
    """Predict u's rating of item i.
    mean   : average rating of the item
    ucf    : item mean + user bias + similar users' residuals (cosine on rating vectors)
    social : same, but neighbour weight = lam * similarity + (1 - lam) * 'follows' tie (social context)."""
    others = [v for v in R if v != u and i in R[v]]
    imean = {}

    def item_mean(j, skip=None):
        if j not in imean:
            xs = [R[v][j] for v in R if v != skip and j in R[v]]
            imean[j] = sum(xs) / len(xs) if xs else None
        return imean[j]
    base = item_mean(i, u)
    if base is None:
        base = _mean(R.get(u, {}))
    if method == "mean" or not others or u not in R:
        return base

    def resid(v, excl):  # mean residual of v's ratings against item means
        r = [R[v][j] - item_mean(j) for j in R[v] if j != excl and item_mean(j) is not None]
        return sum(r) / len(r) if r else 0.0
    bu = resid(u, i)
    scored = []
    for v in others:
        co = [j for j in R[u] if j in R[v] and j != i]
        sim = 0.0
        if len(co) >= 2:
            a = np.array([R[u][j] - _mean(R[u]) for j in co])
            b = np.array([R[v][j] - _mean(R[v]) for j in co])
            den = np.linalg.norm(a) * np.linalg.norm(b)
            sim = float(a @ b / den) if den else 0.0
        trust = 1.0 if (v in follows.get(u, ()) or u in follows.get(v, ())) else 0.0
        w = max(sim, 0) if method == "ucf" else lam * max(sim, 0) + (1 - lam) * trust
        if w > 0:
            scored.append((w, v))
    scored = sorted(scored, reverse=True)[:k]
    nb = sum(w * (R[v][i] - base - resid(v, i)) for w, v in scored) / sum(w for w, _ in scored) if scored else 0.0
    return float(min(5, max(1, base + 0.5 * bu + 0.5 * nb)))


def evaluate_recommender(R, follows, methods=("mean", "ucf", "social")):
    """Leave-one-out RMSE: hide each known rating, predict it, compare."""
    err = {m: [] for m in methods}
    for u in list(R):
        for i in list(R[u]):
            R2 = {x: dict(r) for x, r in R.items()}
            del R2[u][i]
            for m in methods:
                err[m].append((predict(R2, follows, u, i, m) - R[u][i]) ** 2)
    items = {i for r in R.values() for i in r}
    n = sum(len(r) for r in R.values())
    return {"rmse": {m: round(float(np.sqrt(np.mean(e))), 3) for m, e in err.items() if e}, "ratings": n,
            "users": len(R), "items": len(items), "sparsity": round(1 - n / max(1, len(R) * len(items)), 3),
            "cold_items": sum(1 for i in items if sum(i in r for r in R.values()) < 2)}


def recommend(R, follows, user, titles, method="social", n=5):
    if user not in R:
        return []
    items = {i for r in R.values() for i in r} - set(R[user])
    out = []
    for i in items:
        p = predict(R, follows, user, i, method)
        fans = [v for v in R if i in R[v] and R[v][i] >= 4 and (v in follows.get(user, ()) or user in follows.get(v, ()))]
        out.append({"doc": i, "title": titles.get(i, str(i)), "predicted": round(p, 2), "followed_fans": fans})
    return sorted(out, key=lambda d: -d["predicted"])[:n]
