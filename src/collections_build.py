"""Run the queries on jmsb-index.json, save one collection per query and My-collection."""
import argparse
import gzip
import json
import shutil
from collections import Counter
from pathlib import Path

from common import QUERIES, process
from indexer import load_index

# further "interesting" queries; every word of a query must occur (Boolean AND)
EXTRA = ["recycling", "carbon", "energy", "indigenous", "responsible investment",
         "circular economy", "fair trade", "food waste"]


def search(index, query):
    terms = process(query, set(index["stopwords"]))
    if not terms:
        return []
    sets = [set(index["index"].get(t, {})) for t in terms]
    return sorted(set.intersection(*sets), key=int)


def save(index, out, name, ids, with_texts):
    folder = out / "collections" / name
    if with_texts:
        shutil.rmtree(folder, ignore_errors=True)      # no stale pages from an earlier run
    folder.mkdir(parents=True, exist_ok=True)
    pages = [{"id": i, "url": index["docs"][i]["url"], "title": index["docs"][i]["title"]} for i in ids]
    (folder / "pages.json").write_text(json.dumps(pages, indent=1, ensure_ascii=False), encoding="utf-8")
    for i in ids if with_texts else []:                # save the retrieved pages' text
        cached = out / "tmp_text" / f"{i}.gz"
        if cached.exists():
            with gzip.open(cached, "rt", encoding="utf-8") as f:
                (folder / f"{i}.txt").write_text(index["docs"][i]["url"] + "\n\n" + f.read(), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="output")
    ap.add_argument("--extra", nargs="*", default=EXTRA)
    ap.add_argument("--jmsb-only", action="store_true",
                    help="only retrieve pages whose URL path contains /jmsb (default: every crawled page)")
    ap.add_argument("--keep-temp", action="store_true",
                    help="keep the temporary page texts in output/tmp_text (needed to run this script more than once)")
    ap.add_argument("--no-texts", action="store_true", help="only rewrite pages.json, leave saved page texts untouched")
    a = ap.parse_args()
    out = Path(a.out)
    index = load_index(out / "jmsb-index.json")
    with_texts = not a.no_texts
    if with_texts and not (out / "tmp_text").exists():
        raise SystemExit("output/tmp_text is missing: it is deleted after the first run unless --keep-temp is used, "
                         "so the page texts cannot be saved again. Run crawler.py again (and use --keep-temp here), "
                         "or pass --no-texts to rewrite only the page lists.")
    if a.jmsb_only:
        index["docs"] = {i: d for i, d in index["docs"].items() if "/jmsb" in d["url"].lower()}
        keep = set(index["docs"])
        index["index"] = {t: {d: tf for d, tf in p.items() if d in keep} for t, p in index["index"].items()}
        index["index"] = {t: p for t, p in index["index"].items() if p}

    results = {q: search(index, q) for q in QUERIES}
    for q, ids in results.items():
        save(index, out, q, ids, with_texts)
    times = Counter(i for ids in results.values() for i in ids)
    mine = sorted(times, key=int)
    save(index, out, "My-collection", mine, with_texts)

    jmsb = lambda ids: sum("/jmsb" in index["docs"][i]["url"] for i in ids)
    lines = ["| query | pages | under /jmsb | also returned by another query |", "|---|---|---|---|"]
    for q, ids in results.items():
        lines.append(f"| {q} | {len(ids)} | {jmsb(ids)} | {sum(times[i] > 1 for i in ids)} |")
    multi = sum(n > 1 for n in times.values())
    areas_only = set().union(*(results[q] for q in QUERIES if q != "sustainability"))
    lines += ["", f"Total results over the 6 queries: {sum(times.values())}",
              f"My-collection (unique pages): {len(mine)}",
              f"Pages returned more than once: {multi}",
              f"Unique pages from the 5 action-area queries only: {len(areas_only)}", "",
              "| number of queries returning a page | pages |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(Counter(times.values()).items())]
    lines += ["", "| extra query | pages | not already in My-collection |", "|---|---|---|"]
    for q in a.extra:
        ids = search(index, q)
        lines.append(f"| {q} | {len(ids)} | {len(set(ids) - set(mine))} |")
    report = "\n".join(lines)
    (out / "query_summary.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    if not a.keep_temp and with_texts:                                # page texts were only needed to save the collections
        shutil.rmtree(out / "tmp_text", ignore_errors=True)


if __name__ == "__main__":
    main()
