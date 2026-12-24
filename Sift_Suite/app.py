"""Sift Suite - one app that combines
   1. Web crawler (BFS, live results)          2. Sift: search + clustering of documents
   3. Community analysis of the link graph      4. Opinion mining and sentiment analysis
Run:  python app.py   ->  http://127.0.0.1:5000
"""
import io
import json
import threading
import time
import webbrowser
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, request, stream_with_context

import crawler
import demo_site
import index as ix
import network as nw
import opinion as op
from corpus import DEMO

app = Flask(__name__, static_folder="static", static_url_path="")
app.register_blueprint(demo_site.bp)
MAX_DEPTH, MAX_PAGES = 3, 100

DOCS = [{"id": i, "name": d["name"], "text": d["text"], "source": "demo-corpus", "url": None, "reviews": []}
        for i, d in enumerate(DEMO)]
STATE = {"next_id": len(DOCS), "snap": 0}
SNAPS, FOLLOWS, CACHE = {}, {}, {}
LOCK = threading.Lock()


def rebuild():
    ix.build(DOCS)
    CACHE.clear()


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def save_crawl(pages, depth, start):
    """Add crawled pages to the library and keep the link graph as a snapshot."""
    if not pages:
        return None
    with LOCK:
        urls = {p["url"] for p in pages if p["in_graph"]}
        DOCS[:] = [d for d in DOCS if d["url"] not in {p["url"] for p in pages}]
        for p in pages:
            DOCS.append({"id": STATE["next_id"], "name": p["title"], "text": p["text"], "source": "crawl", "url": p["url"],
                         "reviews": p["reviews"], "depth": p["depth"]})
            STATE["next_id"] += 1
            for u, f in p["follows"].items():
                FOLLOWS[u] = f
        STATE["snap"] += 1
        sid = STATE["snap"]
        SNAPS[sid] = {"id": sid, "label": f"#{sid} {urlparse(start).netloc}{urlparse(start).path} (depth {depth}, {len(pages)} pages)",
                      "time": time.strftime("%H:%M:%S"), "start": start,
                      "nodes": {p["url"]: {"title": p["title"], "topic": p["topic"], "depth": p["depth"]} for p in pages if p["in_graph"]},
                      "edges": sorted({(p["url"], l) for p in pages if p["in_graph"] for l in p["links"] if l in urls and l != p["url"]})}
        rebuild()
        return sid


# ---------------------------------------------------------------- crawler
@app.get("/crawl")
def crawl_route():
    url = request.args.get("url", "").strip()
    if url and "://" not in url:
        url = "https://" + url
    if not crawler.is_valid_url(url):
        return Response(sse("problem", {"message": "That doesn't look like a valid URL."}), mimetype="text/event-stream")
    raw = request.args.get("depth", "1")
    depth = max(0, min(int(raw) if raw.isdigit() else 1, MAX_DEPTH))
    same = request.args.get("same_domain", "1") == "1"
    robots = request.args.get("robots", "1") == "1"
    try:
        delay = max(0.0, min(float(request.args.get("delay", "0")), 2.0))
    except ValueError:
        delay = 0.0

    def gen():
        pages, saved = [], False
        try:
            for ev, d in crawler.crawl_events(url, depth, same, MAX_PAGES, delay, robots):
                if ev == "page":
                    pages.append(d)
                    yield sse("page", {"url": d["url"], "title": d["title"], "num_links": d["num_links"], "depth": d["depth"],
                                       "reviews": len([r for r in d["reviews"] if r["user"]])})
                elif ev == "done":
                    d["snapshot"] = save_crawl(pages, depth, url)
                    saved = True
                    yield sse("done", d)
                else:
                    yield sse(ev, d)
        finally:
            if not saved:  # Stop pressed: keep what was gathered
                save_crawl(pages, depth, url)
    return Response(stream_with_context(gen()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- search / explore / library
@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/search")
def search():
    return jsonify(ix.search(request.args.get("q", "").strip(), request.args.get("model", "bm25")))


@app.get("/api/similar/<int:doc_id>")
def similar(doc_id):
    return jsonify(ix.similar(doc_id))


@app.get("/api/explore")
def explore():
    return jsonify(ix.explore(int(request.args.get("k", 4))))


def read_upload(f):
    raw, name = f.read(), f.filename
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
    if name.lower().endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(raw)).paragraphs)
    return raw.decode("utf-8", errors="ignore")


def doc_list():
    return [{"id": d["id"], "name": d["name"], "words": len(d["text"].split()), "source": d["source"], "url": d["url"]} for d in DOCS]


@app.get("/api/docs")
def docs():
    return jsonify(doc_list())


@app.post("/api/docs")
def add_docs():
    for f in request.files.getlist("files"):
        try:
            text = read_upload(f)
        except Exception:
            continue
        if text.strip():
            DOCS.append({"id": STATE["next_id"], "name": f.filename, "text": text, "source": "upload", "url": None,
                         "reviews": [{"user": None, "rating": None, "helpful": 0, "text": text[:4000]}]})
            STATE["next_id"] += 1
    rebuild()
    return jsonify(doc_list())


@app.delete("/api/docs/<int:doc_id>")
def remove_doc(doc_id):
    DOCS[:] = [d for d in DOCS if d["id"] != doc_id]
    rebuild()
    return jsonify(doc_list())


# ---------------------------------------------------------------- module 4: communities
def snap_arg(name="snap"):
    sid = request.args.get(name, type=int) or (max(SNAPS) if SNAPS else None)
    return SNAPS.get(sid)


@app.get("/api/net/snapshots")
def snapshots():
    return jsonify([{"id": s["id"], "label": s["label"], "nodes": len(s["nodes"]), "edges": len(s["edges"])} for s in SNAPS.values()])


def community_view(snap, method, k):
    G = nw.build_graph(snap)
    comms = nw.detect(G, method, k)
    return G, comms


@app.get("/api/net/communities")
def net_communities():
    snap = snap_arg()
    if not snap:
        return jsonify(error="Crawl something first (try the demo site on the Crawl tab).")
    method, k = request.args.get("method", "louvain"), request.args.get("k", 4, type=int)
    G, comms = community_view(snap, method, k)
    truth = {u: d["topic"] for u, d in snap["nodes"].items() if d.get("topic")}
    m = nw.metrics(G, comms, truth)
    url2id = {d["url"]: d["id"] for d in DOCS if d["url"]}
    for i, c in enumerate(comms):
        m["per_community"][i]["label"] = " · ".join(ix.top_terms([url2id[u] for u in c if u in url2id])) or f"community {i}"
        m["per_community"][i]["members"] = [G.nodes[u]["title"] for u in sorted(c, key=lambda u: -G.degree(u))]
    where = {u: i for i, c in enumerate(comms) for u in c}
    pos = nw.layout(G, request.args.get("layout", "spring"))
    return jsonify(metrics=m, method=nw.METHODS.get(method, method),
                   nodes=[{"id": u, "title": G.nodes[u]["title"], "topic": G.nodes[u]["topic"], "c": where[u], "deg": G.degree(u),
                           "xy": pos[u]} for u in G],
                   edges=[[u, v] for u, v in G.edges])


@app.get("/api/net/gexf")
def net_gexf():
    snap = snap_arg()
    if not snap:
        return jsonify(error="no snapshot"), 404
    G, comms = community_view(snap, request.args.get("method", "louvain"), request.args.get("k", 4, type=int))
    return Response(nw.gexf(G, comms), mimetype="application/xml",
                    headers={"Content-Disposition": "attachment; filename=link_graph.gexf"})


@app.get("/api/net/evolution")
def net_evolution():
    a, b = snap_arg("a"), snap_arg("b")
    if not a or not b or a is b:
        return jsonify(error="Crawl the site twice (e.g. demo epoch 1 and epoch 2) and pick two different snapshots.")
    return jsonify(nw.evolution(nw.build_graph(a), nw.build_graph(b), request.args.get("method", "louvain")))


@app.get("/api/net/diffusion")
def net_diffusion():
    snap = snap_arg()
    if not snap:
        return jsonify(error="Crawl something first.")
    G, comms = community_view(snap, "louvain", 4)
    res = nw.diffusion(G, comms, request.args.get("model", "ic"), request.args.get("p", 0.2, type=float),
                       max(1, min(request.args.get("k", 3, type=int), 10)), request.args.get("strategy", "greedy"))
    res["seeds"] = list(res["seeds"])
    return jsonify(res)


# ---------------------------------------------------------------- module 5: opinions
def analysis(sid, expand):
    key = ("ana", sid, expand)
    if key in CACHE:
        return CACHE[key]
    snap = SNAPS.get(sid)
    urls = set(snap["nodes"]) if snap else None
    units, rid = [], 0
    for d in DOCS:
        if d["source"] != "crawl" or (urls is not None and d["url"] not in urls):
            continue
        for r in d["reviews"]:
            units.append({"rid": rid, "doc": d["id"], "title": d["name"], "url": d["url"], **r})
            rid += 1
    lex, new = (op.expand_lexicon(units) if expand else (dict(op.LEX), []))
    res = {"units": op.analyse_units(units, lex), "lex": lex, "new": new, "raw": units}
    CACHE[key] = res
    return res


def ctx():
    snap = snap_arg()
    sid = snap["id"] if snap else None
    a = analysis(sid, request.args.get("expand", "0") == "1")
    return snap, sid, a


NO_DATA = {"error": "No crawled pages with text yet. Crawl the demo site first."}


@app.get("/api/op/overview")
def op_overview():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    base = op.accuracy(analysis(sid, False)["units"])
    full = op.accuracy(analysis(sid, True)["units"])
    pages = {}
    for u in a["units"]:
        pages.setdefault(u["doc"], {"title": u["title"], "scores": [], "pos": 0, "neg": 0, "neu": 0, "subj": []})
        p = pages[u["doc"]]
        p["scores"].append(u["score"])
        p["subj"].append(u["subjectivity"])
        p["pos" if u["label"] == "positive" else "neg" if u["label"] == "negative" else "neu"] += 1
    rows = sorted(({"title": p["title"], "mean": round(sum(p["scores"]) / len(p["scores"]), 3), "pos": p["pos"], "neg": p["neg"],
                    "neu": p["neu"], "subjectivity": round(sum(p["subj"]) / len(p["subj"]), 2), "n": len(p["scores"])}
                   for p in pages.values()), key=lambda d: -d["mean"])
    sample = max(a["units"], key=lambda u: len(u["sents"]))
    return jsonify(pages=rows, accuracy={"seed": base, "expanded": full}, new_words=analysis(sid, True)["new"][:40],
                   lexicon_size={"seed": len(op.LEX), "expanded": len(analysis(sid, True)["lex"])},
                   example={"title": sample["title"], "label": sample["label"], "score": round(sample["score"], 2),
                            "sentences": [{"text": s["text"], "label": s["label"], "score": round(s["score"], 2)} for s in sample["sents"]]})


def asp_list(a):
    names = {t for u in a["units"] for t in op.tokens(u["title"])}
    return op.find_aspects(a["units"], a["lex"], names)


@app.get("/api/op/aspects")
def op_aspects():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    asp = asp_list(a)
    ops = op.aspect_opinions(a["units"], set(asp))
    G, comms = community_view(snap, "louvain", 4)
    url2c = {u: i for i, c in enumerate(comms) for u in c}
    url2id = {d["url"]: d["id"] for d in DOCS if d["url"]}
    label = {i: " · ".join(ix.top_terms([url2id[u] for u in c if u in url2id])) or f"community {i}" for i, c in enumerate(comms)}
    cell, tot = {}, {}
    for ui, t, v in ops:
        c = url2c.get(a["units"][ui]["url"])
        cell.setdefault((c, t), []).append(v)
        tot.setdefault(t, []).append(v)
    mean = lambda xs: round(sum(xs) / len(xs), 2)
    return jsonify(aspects=asp,
                   overall=[{"aspect": t, "mean": mean(tot[t]), "pos": sum(v > 0 for v in tot[t]), "neg": sum(v < 0 for v in tot[t])} for t in asp if t in tot],
                   communities=[{"community": i, "label": label[i], "size": len(c),
                                 "cells": {t: (mean(cell[(i, t)]) if (i, t) in cell else None) for t in asp}} for i, c in enumerate(comms)])


@app.get("/api/op/compare")
def op_compare():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    names = [d["title"] for d in a["units"]]
    pairs = op.comparatives(a["units"], names, set(asp_list(a)))
    return jsonify(leaderboard=op.leaderboard(pairs), pairs=pairs[:40], total=len(pairs))


@app.get("/api/op/search")
def op_search():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    key = ("sidx", sid, request.args.get("expand", "0"))
    if key not in CACHE:
        CACHE[key] = op.sentence_index(a["units"])
    return jsonify(op.opinion_search(CACHE[key], request.args.get("q", ""), request.args.get("pol", "any")))


@app.get("/api/op/spam")
def op_spam():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    res = op.spam_detect(a["units"])
    flagged = [r for r in res if r["spam"]]
    out = {"total": len(res), "flagged": len(flagged), "reviews": sorted(res, key=lambda r: -len(r["flags"]))[:30]}
    if snap and "/demo/" in snap["start"]:
        epoch = 2 if "/demo/e2" in snap["start"] else 1
        truth = demo_site.truth(epoch)["spam"]
        url_by_rid = {u["rid"]: u["url"] for u in a["units"]}
        slug = lambda rid: url_by_rid[rid].rstrip("/").split("/")[-1]
        actual = {(slug(r["rid"]), r["user"]) for r in res}
        t = truth & actual
        pred = {(slug(r["rid"]), r["user"]) for r in flagged}
        tp = len(pred & t)
        out["evaluation"] = {"precision": round(tp / len(pred), 3) if pred else None, "recall": round(tp / len(t), 3) if t else None,
                             "true_spam": len(t), "flagged_spam": len(pred)}
    return jsonify(out)


def spam_ids(a):
    return {r["rid"] for r in op.spam_detect(a["units"]) if r["spam"]}


@app.get("/api/op/utility")
def op_utility():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    rows, rho = op.utility(a["units"], set(asp_list(a)), spam_ids(a))
    rows = sorted(rows, key=lambda r: -r["utility"])
    return jsonify(spearman=rho, n=len(rows), top=rows[:6], bottom=rows[-6:][::-1])


@app.get("/api/op/recommend")
def op_recommend():
    snap, sid, a = ctx()
    if not a["units"]:
        return jsonify(NO_DATA)
    clean = request.args.get("clean", "1") == "1"
    drop = spam_ids(a) if clean else set()
    R = op.ratings_matrix(a["units"], drop)
    titles = {u["doc"]: u["title"] for u in a["units"]}
    user = request.args.get("user") or (sorted(u for u in R if not u.startswith("s")) or [""])[0]
    method = request.args.get("method", "social")
    return jsonify(users=sorted(u for u in R if not u.startswith("s")), user=user, method=method,
                   evaluation=op.evaluate_recommender(R, FOLLOWS), recommendations=op.recommend(R, FOLLOWS, user, titles, method),
                   follows=FOLLOWS.get(user, []), rated=len(R.get(user, {})), spam_removed=len(drop))


if __name__ == "__main__":
    rebuild()
    threading.Timer(1, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(port=5000, threaded=True)
