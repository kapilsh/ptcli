# /// script
# requires-python = ">=3.10"
# ///
"""Check that `torchcli mem` reads snapshots exactly as memory viz (the web viewer) does.

    cargo build --release && uv run scripts/mem_parity.py SNAPSHOT...

Needs a checkout of github.com/kapilsh/memory_viz at ../memory_viz (or ../oomscope),
or at MEMORY_VIZ_DIR, and node. Nothing to install: scripts/mem_dump.mjs imports the
viewer's src/lib, which has no dependencies. Every line of `torchcli mem dump` must
equal the viewer's: the numbers, every segment and block, who holds what,
pools, every band of the timeline and every total, a drawn frame of it pixel
for pixel, searches, the allocator's state at fifty events, and the structure.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLI = os.environ.get("TORCHCLI", os.path.join(HERE, "..", "target", "release", "torchcli"))


def lines(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{r.stderr}")
    return [json.loads(x) for x in r.stdout.splitlines()]


def first_diff(a, b, path=""):
    """Where two JSON values first differ, as a path and the two values."""
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return path, a, b
    if isinstance(a, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                return f"{path}.{k}", a.get(k, "<missing>"), b.get(k, "<missing>")
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path} (length {len(a)} vs {len(b)})", a[:6], b[:6]
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else (path, a, b)


bad = 0
for f in map(os.path.abspath, sys.argv[1:]):
    js = lines(["node", os.path.join(HERE, "mem_dump.mjs"), f])
    rs = lines([CLI, "mem", "dump", f])
    diffs = []
    for i, (a, b) in enumerate(zip(js, rs)):
        d = first_diff(a, b)
        if d:
            diffs.append((i, d))
    if len(js) != len(rs):
        diffs.append((min(len(js), len(rs)), (f" (memory viz {len(js)} lines, here {len(rs)})", "", "")))
    bad += bool(diffs)
    print(f"{'ok  ' if not diffs else 'DIFF'} {os.path.basename(f)}: {len(js):,} lines here and in memory viz")
    for i, (path, a, b) in diffs[:5]:
        what = next((k for k in js[i] if k != "view"), "?") if i < len(js) else "?"
        view = js[i].get("view") if i < len(js) else None
        print(f"   line {i} {what} {view}{path}\n      memory viz {json.dumps(a)[:300]}\n      here       {json.dumps(b)[:300]}")
sys.exit(1 if bad else 0)
