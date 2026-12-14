"""kNN classification of My-collection into the five action areas with scikit-learn.

Runs k = 1, 2, 5 on the 5 seed documents alone (scikit-learn works out of the box up to k = 5), and
k = 10, 20 after a separate "booster phase" where the seed
set is grown with pseudo-labelled pages from My-collection until it has at least k training samples.
"""
import argparse
import csv
import json
import math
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


def booster(X, seeds, cos, k, per_class=None):
    """Booster phase: label every page with its nearest seed (1-NN), then add the most seed-like
    pages of each class to the training set until it holds at least k samples + 5 spare."""
    nearest = cos.argmax(axis=1)
    need = per_class or math.ceil(k / len(AREAS))
    chosen = []
    for j in range(len(AREAS)):
        members = [i for i in np.where((nearest == j) & (cos.max(axis=1) > 0))[0]]
        chosen += sorted(members, key=lambda i: -cos[i, j])[:need]
    labels = list(AREAS) + [AREAS[nearest[i]] for i in chosen]
    return vstack([seeds, X[chosen]]).tocsr(), labels, chosen


def predict(train, labels, X, k, held_out=()):
    """scikit-learn kNN (cosine distance, closer neighbours weigh more). A booster page is never
    allowed to vote for itself: it is classified by a model that does not contain it."""
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance").fit(train, labels)
    pred = knn.predict(X)
    for pos, doc in held_out:                      # pos = row of the page in the training matrix
        keep = [r for r in range(train.shape[0]) if r != pos]
        small = KNeighborsClassifier(n_neighbors=min(k, len(keep)), metric="cosine", weights="distance")
        small.fit(train[keep], [labels[r] for r in keep])
        pred[doc] = small.predict(X[doc])[0]
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    ap.add_argument("--seeds", default="seeds")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 5, 10, 20])
    ap.add_argument("--booster-per-class", type=int, default=None, help="pages added per class (default ceil(k/5))")
    a = ap.parse_args()
    out = Path(a.out)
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

    # (a) tf-idf score: summed (not length-normalised) tf-idf weight of the terms the seed contains
    raw = counts.astype(float).tocsr()
    raw.data = 1 + np.log(raw.data)
    raw = raw.multiply(tfidf.idf_).tocsr()
    score = np.asarray((raw @ (seeds > 0).astype(float).T).todense())

    info = {"documents": len(ids), "vocabulary": len(vocab),
            "documents with no word in common with any seed": int(no_match.sum())}
    print(info)
    (out / "classification_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    assigned = {}
    for k in a.k:
        if k <= len(AREAS):
            train, labels, chosen, mode = seeds, list(AREAS), [], "5 seed documents only"
        else:
            train, labels, chosen = booster(X, seeds, cos, k, a.booster_per_class)
            mode = f"5 seeds + {len(chosen)} pseudo-labelled pages (booster phase)"
        if k > train.shape[0]:
            print(f"SKIPPED k={k}: only {train.shape[0]} training samples; crawl more pages "
                  f"or raise --booster-per-class.")
            continue
        held = [(len(AREAS) + n, i) for n, i in enumerate(chosen)]
        pred = predict(train, labels, X, k, held)
        pred = np.where(no_match, "unassigned", pred)
        assigned[k] = pred
        run = out / f"k{k}"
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

        md = [f"# kNN run, k = {k}", "", f"Training set: {mode} ({train.shape[0]} samples).", "",
              *table(["class", "documents"], [(c, int((pred == c).sum())) for c in AREAS + ["unassigned"]])]
        matrix = []
        for j, c in enumerate(AREAS):
            members = [i for i in range(len(ids)) if pred[i] == c]
            by_cos = sorted(members, key=lambda i: -cos[i, j])
            by_score = sorted(members, key=lambda i: -score[i, j])
            md += ["", f"## {c}", "", "**Two documents closest to the seed document:**"]
            md += [f"{n}. {url[ids[i]]} (cosine similarity {cos[i, j]:.3f})" for n, i in enumerate(by_cos[:2], 1)] \
                  or ["(no document assigned to this class)"]
            for label, order, val, fmt in (("(a) tf-idf score", by_score, score, ".1f"),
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
        print(f"k={k} ({mode}):", dict(Counter(pred)))

    ks = list(assigned)
    lines = ["# How much do the runs agree?", "", "Share of pages that get the same class in both runs.", "",
             *table(["run A", "run B", "same class"],
                    [(f"k={x}", f"k={y}", f"{100 * np.mean(assigned[x] == assigned[y]):.1f}%")
                     for n, x in enumerate(ks) for y in ks[n + 1:]])]
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
