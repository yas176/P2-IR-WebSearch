"""Streaming single-pass in-memory inverted index (tokens are added as each page arrives) with Project 1 compression."""
import json
from collections import Counter, defaultdict

from common import QUERIES, fold, is_number, raw_tokens, stem


class IndexBuilder:
    def __init__(self):
        self.postings = defaultdict(dict)      # term -> {doc_id: tf}; no numbers, case folded
        self.docs = {}                         # doc_id -> {url, title, length}
        self._raw = defaultdict(set)           # only kept for the compression statistics table
        self._nonum = defaultdict(set)

    def add(self, doc_id, url, title, text):
        tokens = raw_tokens(text)
        for t in set(tokens):
            self._raw[t].add(doc_id)
            if not is_number(t):
                self._nonum[t].add(doc_id)
        counts = Counter(fold(t) for t in tokens if not is_number(t))
        for term, tf in counts.items():
            self.postings[term][doc_id] = tf   # append directly to the postings, no sorting of pairs
        self.docs[doc_id] = {"url": url, "title": title, "length": sum(counts.values())}

    def finalize(self, protect_queries=True):
        """Remove corpus-derived stop words (30, then 150), then stem. Returns (index_dict, stats)."""
        cf = Counter({t: sum(p.values()) for t, p in self.postings.items()})
        ranked = [t for t, _ in sorted(cf.items(), key=lambda kv: (-kv[1], kv[0]))]
        protected = set(QUERIES) if protect_queries else set()
        would_remove = [t for t in ranked[:150] if t in set(QUERIES)]
        candidates = [t for t in ranked if t not in protected]
        stop30, stop150 = set(candidates[:30]), set(candidates[:150])

        def size(d):
            return len(d), sum(len(p) for p in d.values())

        stats = [("unfiltered", *size(self._raw)),
                 ("no numbers", *size(self._nonum)),
                 ("case folding", *size(self.postings)),
                 ("30 stop words", *size({t: p for t, p in self.postings.items() if t not in stop30})),
                 ("150 stop words", *size({t: p for t, p in self.postings.items() if t not in stop150}))]

        stemmed = defaultdict(Counter)
        for term, plist in self.postings.items():
            if term not in stop150:
                stemmed[stem(term)].update(plist)
        stats.append(("stemming", *size(stemmed)))

        index = {
            "stopwords": sorted(stop150),
            "protected_query_terms": sorted(protected),
            "query_terms_in_top150": would_remove,
            "compression_stats": stats,
            "docs": {str(k): v for k, v in self.docs.items()},
            "index": {t: {str(d): tf for d, tf in sorted(p.items())} for t, p in sorted(stemmed.items())},
        }
        return index, stats


def save_index(index, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))


def load_index(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def print_stats(stats):
    print(f"{'step':16}{'terms':>9}{'delta':>7}{'cum':>7}{'postings':>11}{'delta':>7}{'cum':>7}")
    prev, first = stats[0], stats[0]
    for name, terms, posts in stats:
        pct = lambda new, old: f"{round(100 * (new - old) / old) if old else 0:+d}%"
        print(f"{name:16}{terms:>9}{pct(terms, prev[1]):>7}{pct(terms, first[1]):>7}"
              f"{posts:>11}{pct(posts, prev[2]):>7}{pct(posts, first[2]):>7}")
        # percentages follow the layout of Table 5.1 in Manning, Raghavan & Schuetze
        prev = (name, terms, posts)
