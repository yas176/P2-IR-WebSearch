"""kNN classification of My-collection into the five action areas with scikit-learn.

Runs k = 1, 2, 5 on the 5 seed documents alone (scikit-learn works out of the box up to k = 5), and
k = 10, 20 after a separate "booster phase" (instructor/TA answers on Moodle, 3-9 Dec 2026): the seed
set is grown with pseudo-labelled pages from My-collection until it has at least k training samples.
"""
import argparse
import csv
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack              # https://docs.scipy.org/doc/scipy/reference/sparse.html
from sklearn.feature_extraction.text import TfidfTransformer   # https://scikit-learn.org/stable/modules/feature_extraction.html
from sklearn.neighbors import KNeighborsClassifier       # https://scikit-learn.org/stable/modules/neighbors.html
from sklearn.metrics.pairwise import cosine_similarity   # https://scikit-learn.org/stable/modules/metrics.html

from common import AREAS, QUERIES, process
from indexer import load_index


def vector_space(index, ids):
    """Document-term count matrix of My-collection, rebuilt from the inverted index alone."""
    row = {d: r for r, d in enumerate(ids)}
    vocab, rows, cols, vals = {}, [], [], []
    for term, plist in index["index"].items():
        for d, tf in plist.items():
            if d in row:
                rows.append(row[d])
                cols.append(vocab.setdefault(term, len(vocab)))
                vals.append(tf)
    return csr_matrix((vals, (rows, cols)), shape=(len(ids), len(vocab))), vocab


def text_matrix(texts, vocab, stopwords):
    rows, cols, vals = [], [], []
    for r, text in enumerate(texts):
        for term, tf in Counter(process(text, stopwords)).items():
            if term in vocab:
                rows.append(r)
                cols.append(vocab[term])
                vals.append(tf)
    return csr_matrix((vals, (rows, cols)), shape=(len(texts), len(vocab)))


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def booster(X, seeds, cos, k, per_class=None, min_cos=0.0):
    """Booster phase: label every page with its nearest seed (1-NN), then add the most seed-like
    pages of each class to the training set until it holds at least k samples + 5 spare."""
    nearest = cos.argmax(axis=1)
    need = per_class or math.ceil(k / len(AREAS))
    chosen = []
    for j in range(len(AREAS)):
        members = [i for i in np.where((nearest == j) & (cos.max(axis=1) > max(min_cos, 0.0)))[0]]
        chosen += sorted(members, key=lambda i: -cos[i, j])[:need]
    labels = list(AREAS) + [AREAS[nearest[i]] for i in chosen]
    return vstack([seeds, X[chosen]]).tocsr(), labels, chosen


def incremental(X, seeds, cos, k, weights="distance", order="confidence", grow="all"):
    """Instructor's description of the booster (Moodle, 14 Dec 2026): with only 5 labelled documents, run 5NN, then
    6NN, 7NN, ... classifying pages one at a time; every classified page joins the labelled set until it holds k
    documents. From then on ordinary kNN with k neighbours (scikit-learn) classifies the remaining pages.
    order='confidence': most seed-like pages first (so the pseudo-labels the booster adds are the most reliable);
    order='crawl': in crawl order.
    grow='until-k': the labelled set stops growing at k documents, so every later page is compared with all k of
    them and the biggest class wins everywhere. grow='all': every classified page keeps joining the labelled set,
    so the k neighbours of a page are its closest labelled pages (ordinary kNN with a growing training set)."""
    n = X.shape[0]
    todo = list(np.argsort(-cos.max(axis=1), kind="stable")) if order == "confidence" else list(range(n))
    train, labels, added = seeds, list(AREAS), []
    pred = np.empty(n, dtype=object)
    for i in todo:
        if grow == "until-k" and train.shape[0] >= k:
            break
        knn = KNeighborsClassifier(n_neighbors=min(k, train.shape[0]), metric="cosine", weights=weights).fit(train, labels)
        pred[i] = knn.predict(X[i])[0]
        train, labels, added = vstack([train, X[i]]).tocsr(), labels + [pred[i]], added + [i]
    rest = [i for i in range(n) if pred[i] is None]
    if rest:
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights=weights).fit(train, labels)
        pred[rest] = knn.predict(X[rest])
    return pred, train, labels, added


def predict(train, labels, X, k, held_out=(), weights="distance"):
    """scikit-learn kNN (cosine distance, closer neighbours weigh more). A booster page is never
    allowed to vote for itself: it is classified by a model that does not contain it."""
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights=weights).fit(train, labels)
    pred = knn.predict(X)
    for pos, doc in held_out:                      # pos = row of the page in the training matrix
        keep = [r for r in range(train.shape[0]) if r != pos]
        small = KNeighborsClassifier(n_neighbors=min(k, len(keep)), metric="cosine", weights=weights)
        small.fit(train[keep], [labels[r] for r in keep])
        pred[doc] = small.predict(X[doc])[0]
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    ap.add_argument("--seeds", default="seeds")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20])
    ap.add_argument("--booster", choices=["batch", "incremental"], default="batch",
                    help="batch: add the most seed-like pages of every class at once (TA's description; default); "
                         "incremental: 5NN, 6NN, ... classifying pages one at a time (instructor's description). "
                         "Incremental results go to output/k<k>_inc")
    ap.add_argument("--grow", choices=["all", "until-k"], default="all",
                    help="incremental booster: keep adding every classified page to the labelled set (all) or stop "
                         "when k pages are labelled (until-k)")
    ap.add_argument("--order", choices=["confidence", "crawl"], default="confidence",
                    help="order in which the incremental booster classifies pages")
    ap.add_argument("--booster-per-class", type=int, default=None, help="pages added per class (default ceil(k/5))")
    ap.add_argument("--booster-min-cos", type=float, default=0.0,
                    help="only pages with at least this cosine similarity to their seed may join the booster set")
    ap.add_argument("--weights", choices=["distance", "uniform"], default="distance",
                    help="distance: closer neighbours weigh more; uniform: plain majority vote (ties go to the first class alphabetically). "
                         "A uniform run is written to output/k<k>_uniform")
    a = ap.parse_args()
    out = Path(a.out)
    suffix = (("_inc" + ("_untilk" if a.grow == "until-k" else "")) if a.booster == "incremental" else "") \
        + ("" if a.weights == "distance" else "_uniform")
    for old in out.glob("k*"):                          # remove results of earlier runs (no stale folders)
        if old.is_dir() and re.fullmatch(rf"k\d+{re.escape(suffix)}", old.name):
            shutil.rmtree(old)
    index = load_index(out / "jmsb-index.json")
    stop = set(index["stopwords"])
    pages = json.loads((out / "collections" / "My-collection" / "pages.json").read_text(encoding="utf-8"))
    ids = [p["id"] for p in pages]
    if not ids:
        raise SystemExit("My-collection is empty: crawl more pages.")
    url = {p["id"]: p["url"] for p in pages}
    member = {q: {p["id"] for p in json.loads((out / "collections" / q / "pages.json").read_text(encoding="utf-8"))}
              for q in QUERIES}
    seed_text = {c: (Path(a.seeds) / f"{c}.txt").read_text(encoding="utf-8") for c in AREAS}

    counts, vocab = vector_space(index, ids)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)     # idf from My-collection
    X = tfidf.transform(counts)
    seeds = tfidf.transform(text_matrix([seed_text[c] for c in AREAS], vocab, stop))
    cos = cosine_similarity(X, seeds)                           # pages x 5 seed documents
    no_match = cos.max(axis=1) == 0

    # (a) tf-idf score: the seed is the query; score(seed, page) = sum over terms of w(t, seed) * w(t, page), with
    # w(t, page) = (1 + log tf) * idf NOT length-normalised, and w(t, seed) the length-normalised tf-idf of the seed.
    # Cosine (b) is the same dot product with the page vector normalised as well, so (a) favours long pages.
    raw = counts.astype(float).tocsr()
    raw.data = 1 + np.log(raw.data)
    raw = raw.multiply(tfidf.idf_).tocsr()
    score = np.asarray((raw @ seeds.T).todense())

    info = {"documents": len(ids), "vocabulary": len(vocab),
            "documents with no word in common with any seed": int(no_match.sum())}
    print(info)
    (out / "classification_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    assigned = {}
    for k in a.k:
        if a.booster == "incremental" and a.weights == "distance" and k <= len(AREAS):
            continue                             # no booster needed: identical to output/k<k>
        if k <= len(AREAS):                      # scikit-learn works as it is: 5 seeds are enough
            train, labels, chosen, mode = seeds, list(AREAS), [], "5 seed documents only"
            pred = predict(train, labels, X, k, (), a.weights)
        elif a.booster == "incremental":
            if len(ids) + len(AREAS) < k:
                print(f"SKIPPED k={k}: only {len(ids)} pages to classify; crawl more pages.")
                continue
            pred, train, labels, chosen = incremental(X, seeds, cos, k, a.weights, a.order, a.grow)
            mode = (f"5 seeds + {len(chosen)} pseudo-labelled pages (incremental booster: 5NN, 6NN, ... up to {k}NN, "
                    f"{a.order} order)")
        else:
            train, labels, chosen = booster(X, seeds, cos, k, a.booster_per_class, a.booster_min_cos)
            mode = f"5 seeds + {len(chosen)} pseudo-labelled pages (batch booster)"
            if k > train.shape[0]:
                print(f"SKIPPED k={k}: only {train.shape[0]} training samples; crawl more pages "
                      f"or raise --booster-per-class.")
                continue
            held = [(len(AREAS) + n, i) for n, i in enumerate(chosen)]
            pred = predict(train, labels, X, k, held, a.weights)
        pred = np.where(no_match, "unassigned", pred)
        assigned[k] = pred
        run = out / f"k{k}{suffix}"
        run.mkdir(exist_ok=True)
        tags = lambda i: ", ".join(q for q in QUERIES if ids[i] in member[q])

        with open(run / "assignments.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "url", "class", "cosine_to_class_seed", "tfidf_score", "collections"])
            for i, d in enumerate(ids):
                j = AREAS.index(pred[i]) if pred[i] in AREAS else None
                w.writerow([d, url[d], pred[i], "" if j is None else f"{cos[i, j]:.4f}",
                            "" if j is None else f"{score[i, j]:.2f}", tags(i)])
        if chosen:
            with open(run / "booster_pages.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["pseudo_label", "url"])
                w.writerows((lab, url[ids[i]]) for lab, i in zip(labels[len(AREAS):], chosen))

        md = [f"# kNN run, k = {k} ({a.weights} votes)", "", f"Training set: {mode} ({train.shape[0]} samples).", "",
              *table(["class", "documents"], [(c, int((pred == c).sum())) for c in AREAS + ["unassigned"]])]
        matrix = []
        for j, c in enumerate(AREAS):
            members = [i for i in range(len(ids)) if pred[i] == c]
            by_cos = sorted(members, key=lambda i: -cos[i, j])
            by_score = sorted(members, key=lambda i: -score[i, j])
            md += ["", f"## {c}", "", "**Two documents closest to the seed document:**"]
            md += [f"{n}. {url[ids[i]]} (cosine similarity {cos[i, j]:.3f})" for n, i in enumerate(by_cos[:2], 1)] \
                  or ["(no document assigned to this class)"]
            for label, order, val, fmt in (("(a) tf-idf score (seed as query, not length-normalised)", by_score, score, ".2f"),
                                           ("(b) cosine distance to seed (smaller is closer)", by_cos, 1 - cos, ".3f")):
                md += ["", f"### Top 10 by {label}", "",
                       *table(["rank", "value", "collections", "url"],
                              [(n, format(val[i, j], fmt), tags(i), url[ids[i]]) for n, i in enumerate(order[:10], 1)])]
            for label, order in (("tf-idf", by_score), ("cosine", by_cos)):
                top = order[:10]
                matrix.append((c, label, len(top), *(sum(ids[i] in member[q] for i in top) for q in QUERIES)))
        md += ["", "## Top-10 lists against the query collections", "",
               *table(["class", "ranking", "n", *QUERIES], matrix),
               "", "## All documents of each class against the query collections", "",
               *table(["class", "n", *QUERIES],
                      [(c, int((pred == c).sum()),
                        *(sum(ids[i] in member[q] for i in range(len(ids)) if pred[i] == c) for q in QUERIES))
                       for c in AREAS])]
        (run / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"k={k} [{a.weights}] ({mode}):", dict(Counter(pred)))

    ks = list(assigned)
    lines = ["# How much do the runs agree?", "", "Share of pages that get the same class in both runs.", "",
             *table(["run A", "run B", "same class"],
                    [(f"k={x}", f"k={y}", f"{100 * np.mean(assigned[x] == assigned[y]):.1f}%")
                     for n, x in enumerate(ks) for y in ks[n + 1:]])]
    (out / f"comparison{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
