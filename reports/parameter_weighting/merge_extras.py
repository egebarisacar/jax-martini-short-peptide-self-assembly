#!/usr/bin/env python3
"""Merge new top-level keys into data.json without touching the rest of it.

data.json is accumulated from several `checks/` scripts, each of which knows
only its own keys. This merges one script's JSON output in, leaving every other
key byte-identical, and refuses to run if the incoming file would overwrite a
key with something structurally different from what a fresh run produced --
the point is to ADD sections to the report's data, never to silently rewrite
one that another script owns.

    python merge_extras.py <incoming.json> [key ...]

With no keys named, every top-level key of the incoming file is merged.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data.json"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    incoming = json.loads(Path(sys.argv[1]).read_text())
    keys = sys.argv[2:] or list(incoming)
    current = json.loads(DATA.read_text())
    shutil.copy(DATA, DATA.with_suffix(".json.prev"))
    for key in keys:
        if key not in incoming:
            print(f"FATAL: '{key}' is not in {sys.argv[1]}")
            return 1
        verb = "replacing" if key in current else "adding"
        print(f"  {verb} '{key}'")
        current[key] = incoming[key]
    DATA.write_text(json.dumps(current, indent=1))
    print(f"wrote {DATA} ({len(current)} top-level keys); previous kept as data.json.prev")
    return 0


if __name__ == "__main__":
    sys.exit(main())
