"""Polite breadth-first crawler for concordia.ca that builds jmsb-index.json on the fly.

Robot exclusion (https://www.robotstxt.org, RFC 9309): robots.txt per host (including Crawl-delay),
<meta name="robots">, X-Robots-Tag headers and rel="nofollow" links.
"""
import argparse
import gzip
import hashlib
import json
import time
from collections import Counter, deque
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests                      # https://requests.readthedocs.io/
from bs4 import BeautifulSoup        # https://www.crummy.com/software/BeautifulSoup/bs4/doc/
from protego import Protego          # robots.txt parser used by Scrapy: https://github.com/scrapy/protego

from indexer import IndexBuilder, print_stats, save_index

USER_AGENT = "Comp479StudentCrawler/1.0 (Concordia course project)"
AGENT_TOKEN = "comp479studentcrawler"
SKIP_EXT = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".css", ".js", ".json",
            ".xml", ".zip", ".gz", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".mp3", ".mp4",
            ".mov", ".avi", ".ics", ".txt", ".woff", ".woff2")


class Crawler:
    def __init__(self, seed_url, max_files, allow_domain="concordia.ca", delay=1.0, out="output", prefer=()):
        if max_files < 1:
            raise ValueError("max_files must be at least 1")
        self.seed_url, self.max_files = seed_url, max_files
        self.prefer = tuple(k.lower() for k in prefer)    # URLs containing one of these are visited first
        self.domain, self.delay = allow_domain.lower(), delay
        self.out = Path(out)
        self.cache = self.out / "tmp_text"           # temporary page text, only for saving collections
        self.cache.mkdir(parents=True, exist_ok=True)
        for old in self.cache.glob("*.gz"):
            old.unlink()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.robots, self.last_hit = {}, {}
        self.builder = IndexBuilder()
        self.stats = Counter()
        self.log = []
        self.hashes = set()

    # ---------- URL handling ----------
    def normalize(self, base, href):
        try:
            p = urlsplit(urljoin(base, href.strip()))
            if p.scheme not in ("http", "https") or not p.hostname:
                return None
            netloc = p.hostname.lower() + (f":{p.port}" if p.port and p.port not in (80, 443) else "")
        except ValueError:
            return None
        # drop fragments and query strings (avoids duplicate pages and crawler traps)
        return urlunsplit((p.scheme, netloc, p.path or "/", "", ""))

    def preferred(self, url):
        return any(k in url.lower() for k in self.prefer)

    def in_domain(self, url):
        host = urlsplit(url).hostname or ""
        return host == self.domain or host.endswith("." + self.domain)

    # ---------- robot exclusion ----------
    def rules_for(self, url):
        p = urlsplit(url)
        root = f"{p.scheme}://{p.netloc}"
        if root not in self.robots:
            try:
                r = self.session.get(root + "/robots.txt", timeout=15)
                if r.status_code == 200:
                    text = r.text
                elif 400 <= r.status_code < 500:
                    text = ""                                    # no robots.txt: everything allowed
                else:
                    text = "User-agent: *\nDisallow: /"          # server error: assume disallowed
            except requests.RequestException:
                text = "User-agent: *\nDisallow: /"
            self.robots[root] = Protego.parse(text)
        return self.robots[root]

    def allowed(self, url):
        return self.rules_for(url).can_fetch(url, USER_AGENT)

    def wait(self, url):
        host = urlsplit(url).netloc
        delay = max(self.delay, self.rules_for(url).crawl_delay(USER_AGENT) or 0)
        pause = self.last_hit.get(host, 0) + delay - time.time()
        if pause > 0:
            time.sleep(pause)
        self.last_hit[host] = time.time()

    # ---------- fetching ----------
    def fetch(self, url):
        """Follow redirects by hand so every hop is checked against domain and robots rules."""
        for _ in range(6):
            if not self.in_domain(url):
                self.stats["skipped: off-domain redirect"] += 1
                return None
            if not self.allowed(url):
                self.stats["skipped: robots.txt"] += 1
                self.log.append(("robots.txt", url))
                return None
            self.wait(url)
            r = self.session.get(url, timeout=20, stream=True, allow_redirects=False)
            if r.is_redirect:
                url = self.normalize(url, r.headers["Location"])
                r.close()
                if url is None or url in self.visited:
                    return None
                self.visited.add(url)
                continue
            ctype = r.headers.get("Content-Type", "").lower()
            if r.status_code != 200 or "html" not in ctype:
                self.stats["skipped: error or not HTML"] += 1
                r.close()                                        # body is never downloaded
                return None
            return url, r.content, r.headers
        return None

    # ---------- parsing ----------
    @staticmethod
    def robot_directives(soup, headers):
        found = set()
        for meta in soup.find_all("meta"):
            if (meta.get("name") or "").lower() in ("robots", AGENT_TOKEN):
                found.update(d.strip() for d in (meta.get("content") or "").lower().split(","))
        found.update(d.strip() for d in headers.get("X-Robots-Tag", "").lower().split(","))
        if "none" in found:
            found.update(("noindex", "nofollow"))
        return found

    @staticmethod
    def main_text(soup):
        """Title + main content only. Menus and footers repeat on every page and would make
        every page match words that appear in the site navigation."""
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for tag in soup(["script", "style", "noscript", "template", "svg", "nav", "header",
                         "footer", "aside", "form"]):
            tag.decompose()
        for tag in soup.select('[role=navigation], [role=banner], [role=contentinfo], '
                               '[aria-hidden=true], .breadcrumb, .breadcrumbs'):
            tag.decompose()
        main = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup
        return title, f"{title}\n{main.get_text(' ', strip=True)}"

    def crawl(self):
        start = self.normalize(self.seed_url, "")
        queue, priority, self.visited = deque([start]), deque(), {start}
        downloaded = 0
        try:
            while (priority or queue) and downloaded < self.max_files:
                url = (priority or queue).popleft()          # preferred URLs first, otherwise breadth-first
                try:
                    result = self.fetch(url)
                except requests.RequestException as e:
                    self.stats["skipped: network error"] += 1
                    self.log.append((f"error {type(e).__name__}", url))
                    continue
                if result is None:
                    continue
                url, body, headers = result
                downloaded += 1
                soup = BeautifulSoup(body, "html.parser")
                directives = self.robot_directives(soup, headers)
                if "nofollow" not in directives:                 # collect links before pruning menus
                    for a in soup.find_all("a", href=True):
                        if "nofollow" in [x.lower() for x in a.get("rel", [])]:
                            continue
                        link = self.normalize(url, a["href"])
                        if (link and link not in self.visited and self.in_domain(link)
                                and not urlsplit(link).path.lower().endswith(SKIP_EXT)):
                            self.visited.add(link)
                            (priority if self.preferred(link) else queue).append(link)
                lang = (soup.html.get("lang") or "") if soup.html else ""
                if "noindex" in directives:
                    self.stats["not indexed: noindex"] += 1
                    self.log.append(("noindex", url))
                    continue
                if lang.lower().startswith("fr"):
                    self.stats["not indexed: French page"] += 1
                    continue
                title, text = self.main_text(soup)
                digest = hashlib.sha1(text.encode()).hexdigest()
                if digest in self.hashes:
                    self.stats["not indexed: duplicate text"] += 1
                    continue
                self.hashes.add(digest)
                doc_id = len(self.builder.docs) + 1
                self.builder.add(doc_id, url, title, text)       # tokens go straight into the index
                with gzip.open(self.cache / f"{doc_id}.gz", "wt", encoding="utf-8") as f:
                    f.write(text)
                if downloaded % 50 == 0:
                    print(f"downloaded {downloaded}/{self.max_files}, indexed {doc_id}, queued {len(queue) + len(priority)}")
        except KeyboardInterrupt:
            print("Interrupted: saving what has been indexed so far.")
        self.stats["files downloaded"] = downloaded
        self.stats["pages indexed"] = len(self.builder.docs)
        return self.builder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-files", type=int, required=True, help="upper bound on files downloaded")
    ap.add_argument("--seed-url", default="https://www.concordia.ca/jmsb.html")
    ap.add_argument("--allow-domain", default="concordia.ca")
    ap.add_argument("--delay", type=float, default=1.0, help="minimum seconds between requests to a host")
    ap.add_argument("--out", default="output")
    ap.add_argument("--prefer", nargs="*", default=[], metavar="WORD",
                    help="visit URLs containing one of these words first (e.g. jmsb sustainab); still inside the domain")
    ap.add_argument("--no-protect", action="store_true", help="let query words become stop words")
    a = ap.parse_args()
    if a.max_files < 1:
        ap.error("--max-files must be at least 1")

    crawler = Crawler(a.seed_url, a.max_files, a.allow_domain, a.delay, a.out, a.prefer)
    builder = crawler.crawl()
    if not builder.docs:
        raise SystemExit(f"Nothing indexed. Statistics: {dict(crawler.stats)}")
    index, stats = builder.finalize(protect_queries=not a.no_protect)
    index["crawl"] = {"seed": a.seed_url, "max_files": a.max_files, "prefer": a.prefer, "date": time.strftime("%Y-%m-%d"),
                      "stats": dict(crawler.stats)}
    save_index(index, Path(a.out) / "jmsb-index.json")
    (Path(a.out) / "crawl_log.json").write_text(json.dumps(crawler.log, indent=1), encoding="utf-8")
    print(dict(crawler.stats))
    print("Query words among the 150 most frequent terms:", index["query_terms_in_top150"])
    print_stats(stats)


if __name__ == "__main__":
    main()
