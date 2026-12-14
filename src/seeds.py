"""Cut the five action areas out of the Sustainability Action Plan PDF into seeds/<area>.txt.

Always compare the five files with the PDF afterwards and fix by hand if needed.
"""
import argparse
import re
from pathlib import Path

import pdfplumber   # https://github.com/jsvine/pdfplumber

# section sub-headings and action codes as printed in the 2026-30 plan
SECTIONS = {
    "food":         ("BUILDING A MORE SUSTAINABLE FOOD SYSTEM", r"\bF-?(?:[1-6]|[A-D])\b"),
    "waste":        ("ADVANCING A CIRCULAR APPROACH", r"\bW-?(?:[1-5]|[A-C])\b"),
    "climate":      ("ADVANCING CLIMATE ACTION", r"\bCL-?(?:1[0-2]|[1-9]|[A-C])\b"),
    "procurement":  ("EMBEDDING SUSTAINABILITY INTO PURCHASING", r"\bP-?(?:[1-5]|[A-C])\b"),
    "biodiversity": ("SUPPORTING HEALTHY CAMPUS ECOSYSTEMS", r"\bB-?(?:[1-5]|[A-D])\b"),
}


def squash(s):
    return re.sub(r"\W+", "", s).upper()


def split_areas(pages):
    starts = {}
    for area, (heading, _) in SECTIONS.items():
        hits = [n for n, text in enumerate(pages) if squash(heading) in squash(text)]
        if not hits:
            raise SystemExit(f"Heading for '{area}' not found: paste seeds/{area}.txt by hand from the PDF.")
        starts[area] = hits[0]
    out = {}
    for area, (_, code) in SECTIONS.items():
        begin = starts[area]
        limit = min([s for s in starts.values() if s > begin], default=len(pages))
        with_codes = [n for n in range(begin, limit) if re.search(code, pages[n])]
        end = with_codes[-1] + 1 if with_codes else limit
        out[area] = (begin, end, "\n".join(pages[begin:end]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", required=True, help="the downloaded Action Plan PDF")
    ap.add_argument("--out", default="seeds")
    a = ap.parse_args()
    with pdfplumber.open(a.pdf) as pdf:
        pages = [p.extract_text() or "" for p in pdf.pages]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for area, (begin, end, text) in split_areas(pages).items():
        (Path(a.out) / f"{area}.txt").write_text(text, encoding="utf-8")
        print(f"{area:13} PDF pages {begin + 1}-{end}, {len(text.split())} words")
        print(f"   starts: {text[:90]!r}\n   ends:   {text[-90:]!r}")


if __name__ == "__main__":
    main()
