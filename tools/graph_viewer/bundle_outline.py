# -*- coding: utf-8 -*-
"""Fold an outline payload into the viewer, so the result is one file that opens anywhere.

``outline.html`` fetches ``data/<model>.json``, which means it needs a server: opened from disk,
the fetch is blocked and the page shows an error. That is fine on the machine that generated the
payload and useless everywhere else -- and everywhere else is where the outline gets looked at,
because the question it answers ("is the new plugin's structure and quantization configuration
written correctly?") is one you ask someone else about.

This substitutes the payload for the fetch and writes a standalone copy. Nothing else changes:
the same viewer, the same script, the same data.

    python -m tools.graph_viewer.bundle_outline boogu-image-0.1-edit-turbo -o /tmp/outline.html
"""

import argparse
import json
import os

VIEWER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outline.html")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

_FETCH = """      fetch(`data/${MODEL}.json`)
        .then((response) => {
          if (!response.ok) throw new Error(`${response.status} for data/${MODEL}.json`);
          return response.json();
        })
        .then((payload) => {"""

_EMBEDDED = """      Promise.resolve(EMBEDDED_PAYLOAD)
        .then((payload) => {"""


def bundle(model: str, viewer: str = VIEWER, data_dir: str = DATA) -> str:
    """Return the viewer with one model's payload embedded in place of the fetch."""
    with open(viewer, encoding="utf-8") as file:
        page = file.read()
    payload_path = os.path.join(data_dir, f"{model}.json")
    with open(payload_path, encoding="utf-8") as file:
        payload = file.read()
    if _FETCH not in page:
        raise RuntimeError(f"{viewer} no longer loads its payload the way this expects; update the substitution")
    # `</script>` inside a string literal would close the block early. It cannot appear in JSON
    # that came from json.dump, but the payload is read as text and this costs nothing.
    payload = payload.replace("</", "<\\/")
    embedded = f"      const EMBEDDED_PAYLOAD = {payload};\n{_EMBEDDED}"
    return page.replace(_FETCH, embedded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", help="a payload name under data/; omit to list what is there")
    parser.add_argument("-o", "--output", help="defaults to <model>.outline.html beside the payloads")
    args = parser.parse_args()

    available = sorted(name[: -len(".json")] for name in os.listdir(DATA) if name.endswith(".json"))
    if not args.model:
        print("payloads available:")
        for name in available:
            print(f"  {name}")
        return
    if args.model not in available:
        raise SystemExit(f"no payload for {args.model}; have {', '.join(available)}")
    output = args.output or os.path.join(DATA, f"{args.model}.outline.html")
    page = bundle(args.model)
    with open(output, "w", encoding="utf-8") as file:
        file.write(page)
    print(f"wrote {output} ({len(page) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
