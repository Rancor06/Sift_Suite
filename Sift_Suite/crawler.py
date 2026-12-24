"""Module 1 - Web crawler core (from the original Web Crawler project).

Breadth-first crawl with a visited set. Extended for the suite:
  * every page also returns its visible text, review blocks, user "follows" data
    and a topic tag (used by the Search, Network and Opinion modules)
  * URLs are normalised (lower-case host, no fragment, no trailing slash)
  * optional robots.txt support and a politeness delay
"""
import time
from collections import deque
from urllib import robotparser
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

UA = "SiftSuiteBot/1.0"


def is_valid_url(url):
    p = urlparse(url)
    return p.scheme in ("http", "https") and bool(p.netloc)


def normalise(url):
    p = urlparse(url)
    path = p.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    return urlunparse((p.scheme.lower(), p.netloc.lower(), path, "", p.query, ""))


def get_page_title(soup):
    if soup.title and soup.title.string and soup.title.string.strip():
        return soup.title.string.strip()
    return "(no title)"


def extract_links(soup, base_url):
    links = []
    for tag in soup.find_all("a", href=True):
        u = urljoin(base_url, tag["href"]).split("#")[0]
        if is_valid_url(u):
            links.append(normalise(u))
    return links


def extract_page(soup, url):
    """Everything the other modules need from one parsed page."""
    topic = soup.find("meta", attrs={"name": "topic"})
    follows = {}  # pages may opt out of the link graph with <meta name="graph" content="exclude"> (index pages)
    for el in soup.select("[data-follows]"):
        follows[el.get("data-user")] = el["data-follows"].split()
        el.decompose()
    reviews = []
    for el in soup.select(".review"):
        try:
            rating = float(el.get("data-rating"))
        except (TypeError, ValueError):
            rating = None
        try:
            helpful = int(el.get("data-helpful", 0))
        except ValueError:
            helpful = 0
        reviews.append({"user": el.get("data-user"), "rating": rating, "helpful": helpful,
                        "text": el.get_text(" ", strip=True)})
        el.decompose()
    for t in soup(["script", "style", "nav"]):
        t.decompose()
    body = soup.get_text(" ", strip=True)
    all_text = body + " " + " ".join(r["text"] for r in reviews)
    if not reviews and body:  # ordinary page: treat the body as one opinion unit
        reviews = [{"user": None, "rating": None, "helpful": 0, "text": body[:4000]}]
    graph = soup.find("meta", attrs={"name": "graph"})
    return {"text": all_text.strip(), "reviews": reviews, "follows": follows,
            "topic": topic.get("content") if topic else None,
            "in_graph": not (graph and graph.get("content") == "exclude")}


def crawl_events(start_url, max_depth, same_domain=True, max_pages=100, delay=0.0, use_robots=True):
    """Generator: yields (event, payload). Events: status, page, fail, done."""
    start_url = normalise(start_url)
    visited, queue = set(), deque([(start_url, 0)])
    host, crawled, failed, hit_limit = urlparse(start_url).netloc, 0, 0, False
    robots = {}

    def allowed(u):
        if not use_robots:
            return True
        netloc = urlparse(u).netloc
        if netloc not in robots:
            rp = robotparser.RobotFileParser()
            try:
                r = requests.get(f"{urlparse(u).scheme}://{netloc}/robots.txt", timeout=4, headers={"User-Agent": UA})
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.exceptions.RequestException:
                rp.parse([])
            robots[netloc] = rp
        return robots[netloc].can_fetch(UA, u)

    while queue:
        url, depth = queue.popleft()
        if url in visited or depth > max_depth:
            continue
        if crawled >= max_pages:
            hit_limit = True
            break
        visited.add(url)
        if not allowed(url):
            failed += 1
            yield "fail", {"url": url, "reason": "Blocked by robots.txt"}
            continue
        yield "status", {"url": url, "depth": depth}
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent": UA})
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            failed += 1
            yield "fail", {"url": url, "reason": str(e)[:160]}
            continue
        if "text/html" not in resp.headers.get("Content-Type", ""):
            failed += 1
            yield "fail", {"url": url, "reason": "Not an HTML page"}
            continue
        soup = BeautifulSoup(resp.text, "html.parser")
        title, links = get_page_title(soup), extract_links(soup, url)
        info = extract_page(soup, url)
        crawled += 1
        yield "page", {"url": url, "title": title, "num_links": len(links), "depth": depth,
                       "links": links, **info}
        if depth < max_depth:
            for l in links:
                if l in visited or (same_domain and urlparse(l).netloc != host):
                    continue
                queue.append((l, depth + 1))
        if delay:
            time.sleep(delay)
    yield "done", {"crawled": crawled, "failed": failed, "unique_discovered": crawled + failed,
                   "depth": max_depth, "hit_limit": hit_limit, "max_pages": max_pages}
