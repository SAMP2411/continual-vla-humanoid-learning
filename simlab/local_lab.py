"""Read-only loopback dashboard for G1 experiments. Python standard library only."""

import json
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "runs/dashboard"
if not (SITE / "index.html").is_file():
    SITE = ROOT / "desktop"
PORT = 8781


def trials(root=ROOT):
    rows = {}
    for letter in "ab":
        file = root / f"runs/auto_{letter}.jsonl"
        if file.exists():
            for line in file.read_text().splitlines(keepends=True):
                if line.endswith("\n"):
                    row = json.loads(line)
                    rows[row["seed"]] = row
    if not rows and (root / "autonomous.json").exists():
        return json.loads((root / "autonomous.json").read_text())
    return [rows[k] for k in sorted(rows)]


class Local(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self' data: blob:; "
            "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'none'",
        )
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def serve(self, head=False):
        if self.headers.get("Host") not in {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}:
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path in ("/", "/trials.json"):
            data = (
                (ROOT / "desktop/recovery.html").read_bytes()
                if path == "/"
                else json.dumps(trials()).encode()
            )
            self.send_response(200)
            self.send_header(
                "Content-Type",
                ("text/html" if path == "/" else "application/json") + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not head:
                self.wfile.write(data)
            return
        if not Path(self.translate_path(self.path)).resolve().is_relative_to(SITE.resolve()):
            self.send_error(403)
            return
        if head:
            super().do_HEAD()
        else:
            super().do_GET()

    def do_GET(self):
        self.serve()

    def do_HEAD(self):
        self.serve(True)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), partial(Local, directory=str(SITE))) as server:
        print(f"SimLab http://127.0.0.1:{PORT}/  (Ctrl+C to stop)", flush=True)
        if "--open" in sys.argv:
            webbrowser.open(f"http://127.0.0.1:{PORT}/")
        server.serve_forever()
