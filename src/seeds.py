"""Cut the five action areas (FOOD, WASTE, CLIMATE, PROCUREMENT, BIODIVERSITY) out of the
Sustainability Action Plan 2026-30 PDF into seeds/<area>.txt.

Layout of the PDF (checked by hand): each area starts on a page whose first line is the area name and
that has a TARGETS list. The left column holds the introduction and the targets, the right-hand table
holds the themes and the planned actions. Climate continues on the next page (table only).
The "Plan Details" tables at the end repeat the same actions with lead departments and start years;
they are not part of the seeds. Always compare the five files with the PDF afterwards.
"""
import argparse
import re
from pathlib import Path

import pdfplumber   # https://github.com/jsvine/pdfplumber

AREAS = ["FOOD", "WASTE", "CLIMATE", "PROCUREMENT", "BIODIVERSITY"]
SPLIT_X = 300       # points; left column (text) | right column (strategy table) on a 612-point page


def undouble(s):
    """Page 16 prints its table header with every letter doubled (SSEECCTTIIOONN)."""
    return re.sub(r"(.)\1", r"\1", s)


def without_callouts(page):
    """Pull-out banners (e.g. 'Concordia has a Supplier Code of Conduct ...') are wide filled
    rectangles that cross the column split; their text is not part of the action area."""
    boxes = [r for r in page.rects if r["x1"] - r["x0"] > 250 and r["bottom"] - r["top"] < 200]

    def keep(obj):
        if obj.get("object_type") != "char":
            return True
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(b["x0"] <= cx <= b["x1"] and b["top"] <= cy <= b["bottom"] for b in boxes)
    return page.filter(keep)


def column_text(page, left):
    box = (0, 0, SPLIT_X, page.height) if left else (SPLIT_X, 0, page.width, page.height)
    text = without_callouts(page).crop(box).extract_text() or ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return [l for l in lines if undouble(l).upper() not in ("SECTION STRATEGY", "SECTION", "STRATEGY")]


def first_line(page):
    lines = (page.extract_text() or "").splitlines()
    return lines[0].strip().upper() if lines else ""


def build_seeds(pdf):
    pages = pdf.pages
    out = {}
    for area in AREAS:
        starts = [n for n, p in enumerate(pages)
                  if first_line(p) == area and "TARGETS" in (p.extract_text() or "")]
        if len(starts) != 1:
            raise SystemExit(f"Could not locate the {area} section page (found {starts}); "
                             f"cut and paste seeds/{area.lower()}.txt by hand from the PDF.")
        begin, end = starts[0], starts[0] + 1
        while end < len(pages) and undouble(first_line(pages[end])) == "SECTION STRATEGY":
            end += 1                                              # continuation pages (table only)
        lines = column_text(pages[begin], left=True)
        for n in range(begin, end):
            lines += column_text(pages[n], left=False)
        out[area.lower()] = (begin, end, "\n".join(lines))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", required=True, help="the downloaded Action Plan PDF")
    ap.add_argument("--out", default="seeds")
    a = ap.parse_args()
    with pdfplumber.open(a.pdf) as pdf:
        seeds = build_seeds(pdf)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for area, (begin, end, text) in seeds.items():
        (Path(a.out) / f"{area}.txt").write_text(text, encoding="utf-8")
        print(f"{area:13} PDF pages {begin + 1}-{end}, {len(text.split())} words")
        print(f"   starts: {text[:90]!r}\n   ends:   {text[-90:]!r}")


if __name__ == "__main__":
    main()
