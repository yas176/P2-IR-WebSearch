# COMP 479 Project 2 - crawl, index and classify Concordia sustainability pages

Windows PowerShell, Python 3.12. 

## Setup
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
python src/collections_build.py --jmsb-only      # variant: only URLs containing /jmsb
```
Writes `output/collections/<query>/` for sustainability, food, climate, procurement, biodiversity,
waste and My-collection, plus `output/query_summary.md` (counts, repeats, extra queries).

## 3. Seed documents
Download the Sustainability Action Plan PDF (link in the handout) as `plan.pdf`, then
```
python src/seeds.py --pdf plan.pdf --out seeds
```
and CHECK seeds/food.txt, waste.txt, climate.txt, procurement.txt, biodiversity.txt against the PDF.
Fix them by hand if the cut is wrong 

## 4. kNN classification
```
python src/classify.py --seeds seeds
```
k = 1, 2, 5 use the 5 seed documents only; k = 10, 20 use a booster phase (pseudo-labelled pages added
to the seeds, `--booster-per-class` to change). Results: `output/k1`, `k2`, `k5`, `k10`, `k20`, each with
`results.md` (two pages closest to every seed, top 10 by tf-idf and by cosine, comparison with the
collections), `assignments.csv`, and `output/comparison.md`.

## Libraries
requests https://requests.readthedocs.io | Beautiful Soup https://www.crummy.com/software/BeautifulSoup/bs4/doc/ |
Protego https://github.com/scrapy/protego | NLTK https://www.nltk.org | scikit-learn https://scikit-learn.org |
pdfplumber https://github.com/jsvine/pdfplumber | SciPy https://scipy.org