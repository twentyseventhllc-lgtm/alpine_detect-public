"""Petit serveur local pour l'outil d'étiquetage (127.0.0.1 uniquement).

    .venv/bin/python -m alpdet.label_server     # étiquetage : http://127.0.0.1:8765/work/label/
                                                # galerie    : http://127.0.0.1:8765/outputs/gallery.html
Les clics sont ajoutés à labels/labels.csv (id,label,time) ; la dernière étiquette d'un id fait foi.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import re
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .export import LABELS, ROOT

ALLOWED = {"animal", "pas_animal", "personne", "objet", "incertain"}
PUBLIC = ("/work/label/", "/work/chips/", "/outputs/")
ID_RE = re.compile(r"^[0-9]{4}_[0-9]{4}-[0-9]{4}_[bco][0-9]{4,5}x[0-9]{4,5}$")
_lock = threading.Lock()


def current_labels() -> dict:
    if not LABELS.exists():
        return {}
    with LABELS.open() as f:
        return {r["id"]: r["label"] for r in csv.DictReader(f)}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # silencieux, sauf erreurs
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/labels"):
            return self._json(200, current_labels())
        if self.path in ("/", "", "/label/", "/label"):
            self.send_response(302); self.send_header("Location", "/work/label/"); self.end_headers(); return
        # on ne sert que la page d'étiquetage, les vignettes et les sorties
        if not self.path.startswith(PUBLIC) or ".." in self.path:
            return self._json(404, {"error": "non servi"})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/label":
            return self._json(404, {"error": "inconnu"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            d = json.loads(self.rfile.read(min(n, 10_000)))
            i, l = str(d["id"]), str(d["label"])
            if l not in ALLOWED or not ID_RE.match(i):
                return self._json(400, {"error": "étiquette ou id invalide"})
        except Exception:
            return self._json(400, {"error": "requête invalide"})
        with _lock:
            LABELS.parent.mkdir(parents=True, exist_ok=True)
            new = not LABELS.exists()
            with LABELS.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["id", "label", "time"])
                w.writerow([i, l, time.strftime("%Y-%m-%dT%H:%M:%S")])
        return self._json(200, {"ok": True})


def main(port: int = 8765):
    handler = functools.partial(Handler, directory=str(ROOT))
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Étiquetage : http://127.0.0.1:{port}/work/label/   Galerie : http://127.0.0.1:{port}/outputs/gallery.html\n"
          f"(Ctrl-C pour arrêter) — étiquettes écrites dans {LABELS}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    main(ap.parse_args().port)
