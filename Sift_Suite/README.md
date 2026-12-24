# Sift Suite: Web and Social Media Mining (CSDX501)

One Flask app that combines the Web Crawler project, the Sift IR project, and two new modules:
community analysis (Module IV) and opinion mining / sentiment analysis (Module V).

    pip install -r requirements.txt
    python app.py          # opens http://127.0.0.1:5000

Quickest demo: Crawl tab -> "demo site, epoch 1" -> Crawl, then "epoch 2" -> Crawl.
Then open Communities and Opinions.

## Feature map
| Module | Where | Files |
|---|---|---|
| Web crawler: BFS, depth limit, visited set, live SSE results, CSV, failed list, stop button, same-domain; new: robots.txt, politeness delay, URL normalisation | Crawl tab | crawler.py, app.py (/crawl) |
| Sift IR: BM25 + TF-IDF search, snippets, "more like this", Ward clustering + dendrogram, library upload | Search, Explore, Library | index.py |
| Community analysis: Louvain, greedy modularity, label propagation, Girvan-Newman, spectral; modularity / coverage / performance / conductance / NMI / ARI; evolution between two crawls; spring, Kamada-Kawai and MDS layouts; Gephi export; information diffusion (independent cascade, linear threshold) | Communities tab | network.py |
| Opinion mining: sentence subjectivity and sentiment, document sentiment, lexicon expansion, aspect-based mining, comparative opinions, opinion search, spam detection, review utility, recommender with social context | Opinions tab | opinion.py |
| Offline demo website (4 link communities, reviews, spam, follower graph, a "later" version of the site) | /demo/e1/ and /demo/e2/ | demo_site.py |

## How the modules connect
crawl -> pages become Library documents (search / clustering) and nodes of a link graph (communities)
-> review text on each page is mined for opinions -> opinions are aggregated per community
(Opinions > Aspects heat-map) -> the same reviews feed the recommender.

## Notes
* The demo site is synthetic. Spam precision/recall and the helpful-votes correlation are measured on data the demo
  generated, so they show the methods work, not how well they do on real sites.
* A page can opt out of the link graph with `<meta name="graph" content="exclude">` (used for index pages).
* Local use only: the crawler fetches any URL it is given.
