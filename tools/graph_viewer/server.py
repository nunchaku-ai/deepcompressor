# -*- coding: utf-8 -*-
"""Serve exported graphs in a shell page that embeds Netron.

Netron ships as plain static files inside the installed ``netron`` package, and its browser host
loads whatever ``?url=`` points at. Serving those files and the exported ``.onnx`` from one origin
is enough to embed it; nothing is injected into the Netron page itself.
"""

import argparse
import os
import posixpath
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))


def netron_root() -> str:
    import netron

    return os.path.dirname(os.path.abspath(netron.__file__))


class _Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, models_dir: str, **kwargs) -> None:
        self.models_dir = models_dir
        self.netron_dir = netron_root()
        super().__init__(*args, **kwargs)

    def translate_path(self, path: str) -> str:
        clean = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        parts = [part for part in posixpath.normpath(clean).split("/") if part and part not in (".", "..")]
        if not parts:
            return os.path.join(APP_DIR, "index.html")
        if parts[0] == "netron":
            return os.path.join(self.netron_dir, *(parts[1:] or ["index.html"]))
        if parts[0] == "models":
            return os.path.join(self.models_dir, *parts[1:])
        return os.path.join(APP_DIR, *parts)

    def end_headers(self) -> None:
        # The exported graphs change every time they are re-exported; a stale cache is pure confusion.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Browse exported before/after graphs in Netron")
    parser.add_argument("models_dir", help="Directory written by `python -m deepcompressor.graph.export`")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)

    models_dir = os.path.abspath(args.models_dir)
    if not os.path.isfile(os.path.join(models_dir, "index.json")):
        raise FileNotFoundError(f"No index.json in {models_dir}; run the exporter first")
    handler = partial(_Handler, models_dir=models_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"serving {models_dir} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
