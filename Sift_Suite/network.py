"""Module 4 - Community analysis of the crawled link graph.

Community detection (Louvain, greedy modularity, label propagation, Girvan-Newman,
spectral), community evaluation (modularity, coverage, performance, conductance,
NMI/ARI against known topics), community evolution between two crawls, graph
layouts (spring, Kamada-Kawai, multidimensional scaling), Gephi (GEXF) export and
information diffusion (independent cascade / linear threshold).
"""
import itertools
import random
import warnings

import networkx as nx
import numpy as np
from networkx.algorithms import community as nxc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

METHODS = {"louvain": "Louvain", "greedy": "Greedy modularity (CNM)", "lpa": "Label propagation",
           "girvan_newman": "Girvan-Newman", "spectral": "Spectral clustering"}


def build_graph(snap):
    G = nx.Graph()
    for u, d in snap["nodes"].items():
        G.add_node(u, title=d["title"], topic=d.get("topic") or "")
    for u, v in snap["edges"]:
        if u != v and u in G and v in G:
            G.add_edge(u, v)
    return G


def detect(G, method="louvain", k=4):
    if G.number_of_nodes() == 0:
        return []
    if G.number_of_edges() == 0:
        return [{n} for n in G]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "greedy":
            comms = nxc.greedy_modularity_communities(G)
        elif method == "lpa":
            comms = list(nxc.asyn_lpa_communities(G, seed=7))
        elif method == "girvan_newman":
            comms, best, since = None, -2, 0
            for level in itertools.islice(nxc.girvan_newman(G), 25):
                q = nxc.modularity(G, level)
                if q > best:
                    comms, best, since = level, q, 0
                else:
                    since += 1
                    if since >= 4:
                        break
        elif method == "spectral":
            from sklearn.cluster import SpectralClustering
            nodes = list(G)
            A = nx.to_numpy_array(G, nodelist=nodes) + 1e-6
            k = max(2, min(int(k), len(nodes) - 1))
            lab = SpectralClustering(k, affinity="precomputed", random_state=0).fit_predict(A)
            comms = [{nodes[i] for i in np.where(lab == c)[0]} for c in sorted(set(lab))]
        else:
            comms = nxc.louvain_communities(G, seed=7)
    comms = [set(c) for c in comms]
    return sorted(comms, key=lambda c: (-len(c), sorted(c)[0]))


def metrics(G, comms, truth=None):
    n = G.number_of_nodes()
    cov, perf = nxc.partition_quality(G, comms)
    per = []
    for c in comms:
        sub = G.subgraph(c)
        cond = nx.conductance(G, c) if 0 < len(c) < n and G.number_of_edges() else 0.0
        per.append({"size": len(c), "internal_edges": sub.number_of_edges(),
                    "density": round(nx.density(sub), 3) if len(c) > 1 else 0.0, "conductance": round(cond, 3)})
    out = {"nodes": n, "edges": G.number_of_edges(), "communities": len(comms),
           "modularity": round(nxc.modularity(G, comms), 4), "coverage": round(cov, 3),
           "performance": round(perf, 3), "per_community": per}
    if truth:
        where = {u: i for i, c in enumerate(comms) for u in c}
        shared = [u for u in truth if u in where]
        if len(shared) > 2 and len({truth[u] for u in shared}) > 1:
            a, b = [truth[u] for u in shared], [where[u] for u in shared]
            out["nmi"] = round(normalized_mutual_info_score(a, b), 3)
            out["ari"] = round(adjusted_rand_score(a, b), 3)
            out["truth_nodes"] = len(shared)
    return out


def layout(G, name="spring"):
    if G.number_of_nodes() == 0:
        return {}
    if name == "mds":
        from sklearn.manifold import MDS
        nodes = list(G)
        sp = dict(nx.all_pairs_shortest_path_length(G))
        far = max((max(d.values()) for d in sp.values()), default=1) + 1
        D = np.array([[sp[a].get(b, far) for b in nodes] for a in nodes], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xy = MDS(n_components=2, dissimilarity="precomputed", random_state=3, n_init=1, max_iter=300).fit_transform(D)
        pos = {n: xy[i] for i, n in enumerate(nodes)}
    elif name == "kamada":
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, seed=3, k=1.2 / max(1, G.number_of_nodes()) ** 0.5, iterations=200)
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    sx, sy = (max(xs) - min(xs)) or 1, (max(ys) - min(ys)) or 1
    return {n: [round(float((p[0] - min(xs)) / sx), 4), round(float((p[1] - min(ys)) / sy), 4)] for n, p in pos.items()}


def gexf(G, comms):
    H = G.copy()
    where = {u: i for i, c in enumerate(comms) for u in c}
    for n in H:
        H.nodes[n]["label"] = H.nodes[n].get("title", n)
        H.nodes[n]["community"] = int(where.get(n, -1))
        H.nodes[n]["topic"] = H.nodes[n].get("topic", "")
        H.nodes[n]["degree"] = int(G.degree(n))
    return "\n".join(nx.generate_gexf(H))


def evolution(GA, GB, method="louvain", min_share=0.3):
    """Match communities of two snapshots by overlap and name what happened to each."""
    ca, cb = detect(GA, method), detect(GB, method)
    ua, ub = set(GA), set(GB)
    key = (lambda G, u: u) if len(ua & ub) >= 0.5 * min(len(ua), len(ub)) else (lambda G, u: G.nodes[u]["title"])
    A = [{key(GA, u) for u in c} for c in ca]
    B = [{key(GB, u) for u in c} for c in cb]
    title = {key(GA, u): GA.nodes[u]["title"] for u in GA} | {key(GB, u): GB.nodes[u]["title"] for u in GB}
    events, matched_b = [], set()
    best = {}
    for i, a in enumerate(A):
        ov = [(len(a & b) / len(a), len(a & b) / len(a | b), j) for j, b in enumerate(B) if a & b]
        succ = [j for share, _, j in ov if share >= min_share]
        matched_b.update(succ)
        if not succ:
            events.append({"kind": "dissolved", "a": i, "b": [], "text": f"Community A{i} ({len(a)} pages) dissolved"})
            continue
        if len(succ) >= 2:
            kind = "split"
        else:
            j = succ[0]
            back = [i2 for i2, a2 in enumerate(A) if len(a2 & B[j]) / len(B[j]) >= min_share]
            kind = "merged" if len(back) >= 2 else "continues"
        top = max(ov, key=lambda t: t[1])
        best[i] = top[2]
        j = top[2]
        events.append({"kind": kind, "a": i, "b": succ, "jaccard": round(top[1], 2), "size_a": len(a), "size_b": len(B[j]),
                       "joined": sorted(title[x] for x in B[j] - a), "left": sorted(title[x] for x in a - B[j]),
                       "text": f"A{i} -> {', '.join('B%d' % x for x in succ)}"})
    for j, b in enumerate(B):
        if j not in matched_b and not any(len(a & b) / len(b) >= min_share for a in A):
            events.append({"kind": "formed", "a": None, "b": [j], "text": f"New community B{j} ({len(b)} pages) formed",
                           "members": sorted(title[x] for x in b)})
    where_a = {u: i for i, a in enumerate(A) for u in a}
    where_b = {u: j for j, b in enumerate(B) for u in b}
    moved = [{"page": title[u], "from": f"A{where_a[u]}", "to": f"B{where_b[u]}"}
             for u in where_a if u in where_b and best.get(where_a[u]) is not None and best[where_a[u]] != where_b[u]]
    return {"A": [sorted(title[x] for x in a) for a in A], "B": [sorted(title[x] for x in b) for b in B],
            "events": events, "moved": moved, "appeared": sorted(title[x] for x in set(where_b) - set(where_a)),
            "disappeared": sorted(title[x] for x in set(where_a) - set(where_b)),
            "modularity": [round(nxc.modularity(GA, ca), 3) if GA.number_of_edges() else 0,
                           round(nxc.modularity(GB, cb), 3) if GB.number_of_edges() else 0]}


# ---------- information diffusion ----------
def run_ic(G, seeds, p, rng):
    rounds = {s: 0 for s in seeds}
    frontier, r = list(seeds), 0
    while frontier:
        r += 1
        new = []
        for u in frontier:
            for v in G[u]:
                if v not in rounds and rng.random() < p:
                    rounds[v] = r
                    new.append(v)
        frontier = new
    return rounds


def run_lt(G, seeds, rng):
    thr = {v: rng.random() for v in G}
    rounds = {s: 0 for s in seeds}
    r, changed = 0, True
    while changed:
        changed, r, new = False, r + 1, []
        for v in G:
            if v in rounds or not G.degree(v):
                continue
            if sum(1 for u in G[v] if u in rounds) / G.degree(v) >= thr[v]:
                new.append(v)
        for v in new:
            rounds[v] = r
            changed = True
    return rounds


def spread(G, seeds, model, p, runs, seed=1):
    rng = random.Random(seed)
    vals = [len(run_ic(G, seeds, p, rng) if model == "ic" else run_lt(G, seeds, rng)) for _ in range(runs)]
    return float(np.mean(vals)), float(np.std(vals))


def diffusion(G, comms, model="ic", p=0.2, k=3, strategy="greedy", runs=200):
    nodes = list(G)
    k = max(1, min(k, len(nodes)))
    by_deg = sorted(nodes, key=lambda u: -G.degree(u))
    rng = random.Random(5)
    seeds = {"degree": by_deg[:k], "random": rng.sample(nodes, k)}
    cm, picks, i = [sorted(c, key=lambda u: -G.degree(u)) for c in comms], [], 0
    while len(picks) < k and any(cm):
        c = cm[i % len(cm)]
        if c:
            picks.append(c.pop(0))
        i += 1
    seeds["community"] = picks
    chosen = []
    for _ in range(k):  # greedy hill-climbing on the 25 highest-degree candidates
        cands = [c for c in by_deg[:25] if c not in chosen]
        chosen.append(max(cands, key=lambda c: spread(G, chosen + [c], model, p, 25)[0]))
    seeds["greedy"] = chosen
    table = []
    for name, s in seeds.items():
        m, sd = spread(G, s, model, p, runs)
        table.append({"strategy": name, "seeds": [G.nodes[x]["title"] for x in s], "mean": round(m, 2), "std": round(sd, 2),
                      "share": round(m / len(nodes), 3)})
    trace = (run_ic(G, seeds[strategy], p, random.Random(9)) if model == "ic" else run_lt(G, seeds[strategy], random.Random(9)))
    where = {u: i for i, c in enumerate(comms) for u in c}
    reach = {}
    for u in trace:
        reach[where[u]] = reach.get(where[u], 0) + 1
    return {"table": table, "seeds": seeds[strategy], "trace": trace, "rounds": max(trace.values()),
            "community_reach": [{"community": i, "reached": reach.get(i, 0), "size": len(c)} for i, c in enumerate(comms)]}
