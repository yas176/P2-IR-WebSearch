"""Quick look at output/jmsb-index.json: documents, top terms, stop words, query words."""
import json
from collections import Counter

idx = json.load(open("output/jmsb-index.json", encoding="utf-8"))
print("crawl info:", idx["crawl"])
print("\nIndexed pages:")
for i, d in idx["docs"].items():
    print(f'{i:>3}  {d["length"]:>5} tokens  {d["url"]}  |  {d["title"][:60]}')
cf = Counter({t: sum(p.values()) for t, p in idx["index"].items()})
print("\n25 most frequent stems:", [t for t, _ in cf.most_common(25)])
print("\nFirst 30 stop words (alphabetical):", idx["stopwords"][:30])
print("\nDocument frequency of the query words (stemmed):")
for q in ["sustain", "food", "climat", "procur", "biodivers", "wast"]:
    print(f"  {q:12}", len(idx["index"].get(q, {})))