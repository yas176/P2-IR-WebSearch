"""End-to-end test on the closed test set. Run: python tests/test_pipeline.py"""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "testsite")]
from serve import make_server   # noqa: E402

server = make_server(0)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}/index.html"
out = Path(tempfile.mkdtemp())


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "src" / script), "--out", str(out), *args], check=True)


def crawl(n, *extra):
    run("crawler.py", "--max-files", str(n), "--seed-url", base, "--allow-domain", "127.0.0.1", "--delay", "0", *extra)
    return json.loads((out / "jmsb-index.json").read_text(encoding="utf-8"))


small = crawl(3)
assert small["crawl"]["stats"]["files downloaded"] == 3, "upper bound not respected"
# --prefer: with only 2 files allowed, the preferred page must be visited right after the start page
pref = crawl(2, "--prefer", "biodiversity")
assert any(d["url"].endswith("biodiversity.html") for d in pref["docs"].values()), "--prefer not applied"
index = crawl(100)
names = {d["url"].rsplit("/", 1)[-1] for d in index["docs"].values()}
for banned in ("secret.html", "secret2.html", "noindex.html", "header-noindex.html", "never.html",
               "rel-hidden.html", "french.html"):
    assert banned not in names, banned + " must not be indexed"
assert "from-noindex.html" in names, "links on a noindex page may still be followed"
assert len(names) == len(index["docs"]) == 8
run("collections_build.py")
assert not (out / "tmp_text").exists(), "temporary page texts must be deleted after the collections are saved"
saved = sorted(p.name for p in (out / "collections" / "My-collection").glob("*.txt"))
assert saved, "page texts must be saved in the collections"
again = subprocess.run([sys.executable, str(ROOT / "src" / "collections_build.py"), "--out", str(out)], capture_output=True)
assert again.returncode != 0, "a second run without tmp_text must refuse instead of wiping the saved page texts"
assert saved == sorted(p.name for p in (out / "collections" / "My-collection").glob("*.txt"))
run("classify.py", "--seeds", str(ROOT / "testsite" / "seeds"))
run("classify.py", "--seeds", str(ROOT / "testsite" / "seeds"), "--weights", "uniform")
assert (out / "k1_uniform" / "results.md").exists() and (out / "k1" / "results.md").exists()
run("classify.py", "--seeds", str(ROOT / "testsite" / "seeds"), "--booster", "incremental")
run("classify.py", "--seeds", str(ROOT / "testsite" / "seeds"), "--booster", "incremental", "--grow", "until-k")
assert (out / "k10_inc" / "results.md").exists() and (out / "k10_inc_untilk" / "results.md").exists()
assert (out / "k10" / "results.md").exists() and not (out / "k1_inc").exists()
for k in (1, 2, 3, 5, 10):          # the 6-page test site is too small for k=20: that run is skipped
    assert (out / f"k{k}" / "results.md").exists()
assert not (out / "k20").exists()
assert (out / "k10" / "booster_pages.csv").exists()
server.shutdown()
shutil.rmtree(out)
print("ALL TESTS PASSED")
