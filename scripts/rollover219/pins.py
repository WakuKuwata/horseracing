"""Which sealed documents pin a source file's bytes? Read-only.

Before a patch touches a file, list every document reachable from the activation and the morning
settings that records that file's sha256. A pin whose sibling pins all still match the disk is
"live": something very likely compares it on load, so changing the file breaks that document.
A pin in a dictionary that is already stale elsewhere is not being compared any more.

    live/.venv/bin/python -m scripts.rollover219.pins scripts/jrdb_production187/past.py [more files]
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STARTS = ("config/source-exclusive-model180.json", "config/jrdb-morning184-20261128.json")
SHA = re.compile(r"^[0-9a-f]{64}$")
LIMIT = 5000


def _sha(path, cache={}):
    if path not in cache:
        try:
            cache[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            cache[path] = None
    return cache[path]


def _documents():
    """JSON documents reachable by following absolute paths, breadth first."""
    seen, queue = {}, [ROOT / s for s in STARTS]
    while queue and len(seen) < LIMIT:
        path = queue.pop(0)
        if path in seen or path.suffix != ".json" or not path.is_file() or path.stat().st_size > 64_000_000:
            continue
        try:
            seen[path] = json.loads(path.read_bytes())
        except ValueError:
            continue
        stack = [seen[path]]
        while stack:
            value = stack.pop()
            if isinstance(value, dict):
                stack.extend(value.values())
                stack.extend(k for k in value if isinstance(k, str))
            elif isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, str) and value.startswith(str(ROOT)) and value.endswith(".json"):
                queue.append(Path(value))
    return seen


def _pin_tables(value, where=""):
    """Every {path: sha256} dictionary inside a document, with its location."""
    if isinstance(value, dict):
        pins = {k: v for k, v in value.items() if isinstance(v, str) and SHA.match(v) and k.endswith(".py")}
        if pins:
            yield where, pins
        for key, child in value.items():
            yield from _pin_tables(child, f"{where}.{key}" if where else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _pin_tables(child, f"{where}[{index}]")


def report(files):
    targets = {str((ROOT / f).resolve()): f for f in files}
    rows = []
    for path, document in _documents().items():
        for where, pins in _pin_tables(document):
            for target, name in targets.items():
                if target in pins:
                    matching = sum(_sha(p) == h for p, h in pins.items())
                    rows.append({
                        "file": name,
                        "document": str(path.relative_to(ROOT)),
                        "table": where,
                        "pin_matches_disk": _sha(target) == pins[target],
                        "siblings_matching": f"{matching}/{len(pins)}",
                        "live": matching == len(pins),
                    })
    return rows


def main(argv=None):
    files = (argv if argv is not None else sys.argv[1:]) or sys.exit(__doc__)
    rows = report(files)
    for name in files:
        mine = [r for r in rows if r["file"] == name]
        live = [r for r in mine if r["live"]]
        print(f"{name}: {len(mine)} pins, {len(live)} live")
        tables = {}
        for r in live:
            tables.setdefault((r["document"].rsplit("/", 2)[0] if "/runs/" in r["document"] else r["document"], r["table"]), 0)
            tables[(r["document"].rsplit("/", 2)[0] if "/runs/" in r["document"] else r["document"], r["table"])] += 1
        for (document, table), count in sorted(tables.items()):
            print(f"  LIVE x{count}  {document} :: {table}")


if __name__ == "__main__":
    main()
