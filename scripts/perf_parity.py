# /// script
# requires-python = ">=3.10"
# ///
"""Check that `torchcli perf` reads traces exactly as perfview (the web viewer) does.

    cargo build --release && uv run scripts/perf_parity.py TRACE...

Needs a checkout of github.com/kapilsh/perfview with `npm install` run, at
../perfview or at PERFVIEW_DIR. The readers and the model here are a port of
perfview's, and every event must come out the same: its number, thread, group,
kind, name, start and length to the nanosecond, what it is inside, and what
launched it. Both are also checked against Perfetto (scripts/perf_verify.py).
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PV = os.environ.get("PERFVIEW_DIR", os.path.join(HERE, "..", "..", "perfview"))
CLI = os.environ.get("TORCHCLI", os.path.join(HERE, "..", "target", "release", "torchcli"))


def lines(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.splitlines()


bad = 0
for f in map(os.path.abspath, sys.argv[1:]):
    js = lines(["node", "scripts/dump.mjs", f], cwd=PV)
    rs = lines([CLI, "perf", "dump", f])
    hj, hr = json.loads(js[0]), json.loads(rs[0])
    same = js[1:] == rs[1:]
    gpus = [(d, round(us, 3)) for d, us in hj["gpus"]] == [(d, round(us, 3)) for d, us in hr["gpus"]]
    ok = same and gpus and abs(hj["span"] - hr["span"]) < 0.001
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {os.path.basename(f)}: {len(js) - 1:,} events here and in perfview")
    if not same:
        for a, b in [(a, b) for a, b in zip(js[1:], rs[1:]) if a != b][:4]:
            print("   perfview", a)
            print("   here    ", b)
sys.exit(1 if bad else 0)
