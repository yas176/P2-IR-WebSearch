# COMP 479 Project 2 - crawl, index and classify Concordia sustainability pages

Windows PowerShell, Python 3.12. 

## 0. Setup
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python tests/test_pipeline.py        # closed test set (local fake site); must end with ALL TESTS PASSED
```

## 1. Crawl and build the index (jmsb-index.json)
Smallest useful run first, then the real one. `--max-files` is mandatory.
```
python src/crawler.py --max-files 20
python src/crawler.py --max-files 1000 --delay 1.0 --prefer jmsb sustainab
```
Parameters: `--seed-url` (default https://www.concordia.ca/jmsb.html), `--allow-domain` (concordia.ca),
`--delay` (seconds between requests, raised automatically to a robots.txt Crawl-delay),
`--prefer WORD ...` (visit URLs containing these words first, e.g. `--prefer jmsb sustainab`; still inside the domain),
`--out` (output), `--no-protect` (let the six query words be removed as stop words).
Writes `output/jmsb-index.json` (index, stop words, compression table) and `output/crawl_log.json`.

## 2. Queries and collections
```
python src/collections_build.py
```
Writes `output/collections/<query>/` for sustainability, food, climate, procurement, biodiversity, waste and
My-collection (union of all six queries, no duplicates), plus `output/query_summary.md` (counts, repeats,
extra queries). The page texts are read from the temporary copies in `output/tmp_text`, which are deleted at
the end, so the script refuses to run a second time (use `--keep-temp` on the first run to allow reruns, or
`--no-texts` to rewrite only the page lists). Optional variant: `--jmsb-only` keeps only URLs containing /jmsb.

## 3. Seed documents
Download the Sustainability Action Plan PDF (https://www.concordia.ca/content/dam/concordia/services/sus
tainability/docs/Hub/plans/Sustainability-Action-Plan-Community-Version-2026-30.pdf) as `plan.pdf`, then
```
python src/seeds.py --pdf plan.pdf --out seeds
```
and CHECK seeds/food.txt, waste.txt, climate.txt, procurement.txt, biodiversity.txt against the PDF.
Fix them by hand if the cut is wrong 

## 4. kNN classification
```
python src/classify.py --seeds seeds
```
scikit-learn `KNeighborsClassifier` (cosine distance, votes weighted by closeness), default k = 1, 2, 3, 5, 10, 20.
k <= 5 uses the 5 seed documents only (scikit-learn needs at least k training samples). For k = 10 and 20 a
booster phase first grows the training set with pseudo-labelled pages. Default (`--booster batch`, the TA's
description): the most seed-like pages of every class are added at once (`--booster-per-class`,
`--booster-min-cos`). Comparison runs, written to their own folders: `--booster incremental` (the instructor's
description: 5NN, then 6NN, 7NN, ... classifying pages one at a time and adding each to the labelled set; folder
`output/k<k>_inc`; `--grow until-k` stops growing at k labelled pages, folder `_inc_untilk`; `--order
confidence|crawl` sets the order) and `--weights uniform` (plain majority vote, folder `_uniform`).
Each run folder replaces its earlier version.
Results: `output/k1`, `k2`, `k3`, `k5`, `k10`, `k20`, each with `results.md` (two pages closest to every seed,
top 10 by tf-idf and by cosine, comparison with the collections), `assignments.csv`, `booster_pages.csv` (k > 5),
and `output/comparison.md` (agreement between runs).

## Design notes
- Text extraction keeps the title and the main content; nav, header, footer, aside and form elements, French
  pages (html lang="fr"), pages marked noindex and pages with identical text are not indexed.
- The six query words are never chosen as stop words (a Project 1 lesson); `--no-protect` switches this off.
- `--max-files` bounds the pages downloaded; robots.txt files and headers of non-HTML files are extra requests.
- tf-idf score (a) = unnormalised tf-idf dot product with the seed vector (favours long pages); (b) = cosine.

## Libraries
requests https://requests.readthedocs.io | Beautiful Soup https://www.crummy.com/software/BeautifulSoup/bs4/doc/ |
Protego https://github.com/scrapy/protego | NLTK https://www.nltk.org | scikit-learn https://scikit-learn.org |
pdfplumber https://github.com/jsvine/pdfplumber | SciPy https://scipy.org
