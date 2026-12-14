"""Closed test set: serves testsite/pages on http://127.0.0.1:8000 (https://docs.python.org/3/library/http.server.html)."""
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect.html":                 # redirect into a disallowed folder
            self.send_response(302)
            self.send_header("Location", "/private/secret2.html")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        if self.path == "/header-noindex.html":
            self.send_header("X-Robots-Tag", "noindex")
        super().end_headers()

    def log_message(self, *args):
        pass


def make_server(port=8000):
    root = str(Path(__file__).parent / "pages")
    return ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=root))


if __name__ == "__main__":
    print("Serving the closed test set on http://127.0.0.1:8000  (Ctrl-C to stop)")
    make_server().serve_forever()
