"""Built-in demo website so the whole suite can be shown offline.

Four product categories form four link communities. Each product page carries
user reviews (with ratings), the hub page carries a reviewer "follows" list, and
a few spam reviewers are hidden among the honest ones. Epoch 2 is the same site
a "month later" (one product removed, two added, one product re-wired to another
community) so community evolution can be demonstrated.
"""
import random
import re
from flask import Blueprint, abort

bp = Blueprint("demo", __name__)

BASE = {
    "phones": ["Nimbus X1", "Orbit P2", "Vela S3", "Pulse A4", "Quartz M5", "Ember N6"],
    "laptops": ["Atlas L1", "Borealis B2", "Cobalt C3", "Drift D4", "Echo E5", "Falcon F6"],
    "cameras": ["Glint G1", "Halo H2", "Iris I3", "Jade J4", "Kite K5", "Lumen L6"],
    "headphones": ["Muse H1", "Nova H2", "Onyx H3", "Prism H4", "Quill H5", "Rune H6"],
}
SINGULAR = {"phones": "phone", "laptops": "laptop", "cameras": "camera", "headphones": "pair of headphones"}
ASPECTS = {
    "phones": ["battery", "screen", "camera", "price", "software", "design"],
    "laptops": ["keyboard", "battery", "screen", "performance", "build", "price"],
    "cameras": ["lens", "autofocus", "battery", "sensor", "price", "viewfinder"],
    "headphones": ["sound", "bass", "battery", "comfort", "microphone", "price"],
}
ADDED = {2: [("Mirage M7", "cameras"), ("Nebula N8", "cameras")]}
REMOVED = {2: {"ember-n6"}}
MOVED = {2: {"falcon-f6": "headphones"}}  # link structure moves, page content does not

P_ADJ = ["good", "great", "excellent", "solid", "smooth", "impressive", "reliable", "bright", "sharp"]
N_ADJ = ["bad", "poor", "slow", "weak", "terrible", "disappointing", "mediocre"]
NEW_POS = ["snappy", "crisp", "sturdy", "silky", "punchy", "buttery", "vivid"]   # not in the seed lexicon
NEW_NEG = ["laggy", "flimsy", "clunky", "muddy", "tinny", "grainy", "sluggish"]  # not in the seed lexicon
POS_T = ["The {a} is {p} and {np}.", "I love the {a}, it feels {np}.", "The {a} is really {p}.",
         "Great {a}.", "The {a} is not bad at all.", "Overall it feels {np}.", "I am happy with the {a}, very {p}.",
         "The {a} is {p}, and the {a2} is {p2} too."]
NEG_T = ["The {a} is {n} and {nn}.", "The {a} is {p} but {nn}.", "I hate the {a}, it feels {nn}.",
         "The {a} is not good.", "Disappointing {a}.", "The {a} is really {n}.", "The {a} is {nn}, and {a2} is {n}."]
SPAM_TEXT = {"s1": "Best product ever!!! Buy now, perfect, amazing!!!",
             "s2": "Terrible. Total garbage. Avoid.",
             "s3": "Not worth it. Broken after a day. Total waste."}
SPAM_RATING = {"s1": 5, "s2": 1, "s3": 5}


def slug(n):
    return re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-")


def _users():
    rng = random.Random(11)
    cats = list(BASE)
    users = {}
    for i in range(1, 21):
        users[f"u{i}"] = {"home": cats[(i - 1) // 5], "bias": rng.uniform(-0.6, 0.6)}
    follows = {}
    for u, d in users.items():
        same = [v for v, e in users.items() if e["home"] == d["home"] and v != u]
        other = [v for v, e in users.items() if e["home"] != d["home"]]
        follows[u] = rng.sample(same, 3) + rng.sample(other, 1)
    for s in SPAM_TEXT:
        follows[s] = []
    return users, follows


USERS, FOLLOWS = _users()


def products(epoch):
    """slug -> {name, cat, comm} for one epoch (cat = content, comm = link neighbourhood)."""
    items = {}
    for cat, names in BASE.items():
        for n in names:
            if slug(n) in REMOVED.get(epoch, ()):
                continue
            items[slug(n)] = {"name": n, "cat": cat, "comm": MOVED.get(epoch, {}).get(slug(n), cat)}
    for n, cat in ADDED.get(epoch, []):
        items[slug(n)] = {"name": n, "cat": cat, "comm": cat}
    return items


def quality(s):
    return random.Random("q" + s).uniform(2.0, 4.6)


def reviews_for(s, cat, items_in_cat):
    """Deterministic reviews for one product (identical in every epoch)."""
    rng = random.Random("r" + s)
    q, out = quality(s), []
    for u, d in USERS.items():
        if rng.random() > (0.7 if d["home"] == cat else 0.08):
            continue
        rating = q + d["bias"] + (0.3 if d["home"] == cat else -0.2) + rng.gauss(0, 0.5)
        rating = int(min(5, max(1, round(rating))))
        a = ASPECTS[cat]
        sents, n_asp = [], 0

        def pos():
            return rng.choice(POS_T).format(a=rng.choice(a), a2=rng.choice(a), p=rng.choice(P_ADJ), p2=rng.choice(P_ADJ), np=rng.choice(NEW_POS))

        def neg():
            return rng.choice(NEG_T).format(a=rng.choice(a), a2=rng.choice(a), p=rng.choice(P_ADJ), n=rng.choice(N_ADJ), nn=rng.choice(NEW_NEG))
        npos, nneg = {5: (3, 0), 4: (2, 1), 3: (1, 1), 2: (1, 2), 1: (0, 3)}[rating]
        sents += [pos() for _ in range(npos)] + [neg() for _ in range(nneg)]
        rng.shuffle(sents)
        n_asp = len(sents)
        if rng.random() < 0.5:
            sents.append(f"I bought it in {rng.choice(['March', 'June', 'September'])} and have used it for {rng.choice(['two', 'three', 'six'])} weeks.")
        others = [x for x in items_in_cat if x[0] != s]
        if others and rng.random() < 0.3:
            os_, on = rng.choice(others)
            better = q >= quality(os_)
            if rng.random() < 0.7:
                sents.append(f"This is {'better' if better else 'worse'} than the {on}.")
            else:
                sents.append(f"I prefer the {on if not better else dict(items_in_cat)[s]} over the {dict(items_in_cat)[s] if not better else on}.")
        votes = max(0, int(sum(len(x.split()) for x in sents) / 8 + 1.2 * n_asp + rng.gauss(0, 1.5)))
        out.append({"user": u, "rating": rating, "text": " ".join(sents), "helpful": votes, "spam": False})
    return out


def spam_for(s, order):
    """Spam reviews injected on a deterministic subset of products."""
    out = []
    rng = random.Random("s" + s)
    for u in SPAM_TEXT:
        hit = {"s1": order % 5 == 0, "s2": s.startswith(("glint", "halo", "iris", "jade", "kite", "lumen")),
               "s3": order % 6 == 1}[u]
        if hit:
            out.append({"user": u, "rating": SPAM_RATING[u], "text": SPAM_TEXT[u], "helpful": rng.randint(0, 1), "spam": True})
    return out


def all_reviews(epoch):
    items = products(epoch)
    res = {}
    for order, (s, p) in enumerate(items.items()):
        in_cat = [(k, v["name"]) for k, v in items.items() if v["cat"] == p["cat"]]
        res[s] = reviews_for(s, p["cat"], in_cat) + spam_for(s, order)
    return res


def truth(epoch=1):
    """Ground truth for evaluation: the injected spam reviews as (slug, user) pairs."""
    return {"spam": {(s, r["user"]) for s, rs in all_reviews(epoch).items() for r in rs if r["spam"]}}


def links_for(epoch):
    items = products(epoch)
    comms = {}
    for s, p in items.items():
        comms.setdefault(p["comm"], []).append(s)
    links = {s: set() for s in items}
    for members in comms.values():
        n = len(members)
        for i, s in enumerate(members):
            for k in (1, 2, 3):
                if n > k:
                    links[s].add(members[(i + k) % n])
    cats = list(comms)
    for c, cat in enumerate(cats):                      # sparse bridges between communities
        links[comms[cat][0]].add(comms[cats[(c + 1) % len(cats)]][0])
    links[comms[cats[0]][2]].add(comms[cats[2]][2])
    for a, i, b, j in ((0, 1, 1, 3), (1, 4, 3, 1), (2, 5, 0, 4), (3, 2, 1, 0)):  # a few more cross-links
        if len(comms[cats[a]]) > i and len(comms[cats[b]]) > j:
            links[comms[cats[a]][i]].add(comms[cats[b]][j])
    return links


def page(title, topic, body):
    meta = f'<meta name="topic" content="{topic}">' if topic else '<meta name="graph" content="exclude">'  # hub = index page
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>{meta}</head><body>{body}</body></html>"


@bp.route("/demo/e<int:epoch>/", strict_slashes=False)
def hub(epoch):
    if epoch not in (1, 2):
        abort(404)
    items = products(epoch)
    first = {}
    for s, p in items.items():
        first.setdefault(p["comm"], []).append(s)
    nav = "".join(f'<li><a href="/demo/e{epoch}/{s}">{items[s]["name"]}</a></li>' for v in first.values() for s in v[:2])
    users = "".join(f'<li data-user="{u}" data-follows="{" ".join(f)}">{u}</li>' for u, f in FOLLOWS.items())
    return page("Gadget Hub", None, f"<h1>Gadget Hub</h1><p>Browse gadget reviews.</p><nav><ul>{nav}</ul></nav><ul class='reviewers'>{users}</ul>")


@bp.route("/demo/e<int:epoch>/<s>", strict_slashes=False)
def product(epoch, s):
    items = products(epoch)
    if epoch not in (1, 2) or s not in items:
        abort(404)
    p = items[s]
    revs = "".join(f'<div class="review" data-user="{r["user"]}" data-rating="{r["rating"]}" data-helpful="{r["helpful"]}"><p>{r["text"]}</p></div>'
                   for r in all_reviews(epoch)[s])
    nav = "".join(f'<li><a href="/demo/e{epoch}/{t}">{items[t]["name"]}</a></li>' for t in sorted(links_for(epoch)[s]))
    body = (f"<h1>{p['name']}</h1><p>The {p['name']} is a {SINGULAR[p['cat']]} released in 2025 and comes with a one year warranty.</p>"
            f"<h2>Reviews</h2>{revs}<nav><h2>Related</h2><ul>{nav}</ul></nav>")
    return page(p["name"], p["cat"], body)
