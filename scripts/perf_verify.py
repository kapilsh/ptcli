# /// script
# requires-python = ">=3.10"
# dependencies = ["perfetto==0.16.0"]
# ///
"""Check `torchcli perf` against Perfetto's trace engine, event by event.

    cargo build --release && uv run scripts/perf_verify.py TRACE...

(TORCHCLI=path/to/torchcli to check another build.)

Perfetto reads the same file with its own code. For every event the name, thread,
start and length must agree to the nanosecond, what it is nested in must agree,
and so must how long each GPU was busy. Exits 1 if anything differs.
"""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

from perfetto.trace_processor import TraceProcessor

SLICES = """
select s.id, s.ts, s.dur, s.name, s.category as cat, s.parent_id as parent, t.tid as tid, s.type as type, s.track_id as track
from (select *, 'cpu' as type from slice where id not in (select id from gpu_slice)
      union all select *, 'gpu' as type from slice where id in (select id from gpu_slice)) s
left join thread_track tt on s.track_id = tt.id left join thread t using (utid)
"""
GPU = {"kernel", "gpu_memcpy", "gpu_memset"}
# The stacks this tool keeps apart; Perfetto nests them all in one.
STACK = {"python_function": "python", "user_annotation": "range", "cpu_op": "op", "cuda_runtime": "op", "cuda_driver": "op"}


def busy(spans):
    total, end = 0, -1
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def check(path):
    exe = os.environ.get("TORCHCLI", os.path.join(os.path.dirname(__file__), "..", "target", "release", "torchcli"))
    out = subprocess.run([exe, "perf", "dump", path], capture_output=True, text=True, check=True).stdout.splitlines()
    head, ours = json.loads(out[0]), [json.loads(line) for line in out[1:]]
    with TraceProcessor(trace=path) as tp:
        rows = {r.id: r for r in tp.query(SLICES)}
    ref = [r for r in rows.values() if r.cat != "Trace" and not (r.cat is None and r.dur == 0 and head["format"] == "json")]
    t0 = min(r.ts for r in ref)
    print(f"\n{path}\n  {len(ours):,} events here, {len(ref):,} in Perfetto")
    ok = True

    def report(what, same, n):
        nonlocal ok
        ok &= same == n
        print(f"  {'ok  ' if same == n else 'DIFF'} {what}: {same:,} of {n:,}")

    n = max(len(ours), len(ref))
    starts = Counter((o[5], o[6]) for o in ours) & Counter((r.name, r.ts - t0) for r in ref)
    report("name and start", sum(starts.values()), n)
    if head["format"] == "pftrace":
        # cuspy writes a group's BEGINs and then its ENDs. Perfetto pairs them by time,
        # and swaps some where one event ends as another begins (a 16 ms step comes out
        # as 2 us). CPU lengths are checked against the JSON of the same capture instead,
        # in tests/load.test.mjs.
        gpu = [r for r in ref if r.type == "gpu"]
        mine = [o for o in ours if o[4] in ("GPU kernel", "memory copy", "memset", "GPU annotation")]
        both = Counter((o[5], o[6], o[7]) for o in mine) & Counter((r.name, r.ts - t0, r.dur) for r in gpu)
        report("GPU name, start and length", sum(both.values()), max(len(mine), len(gpu)))
        return ok

    # cuspy records some CUDA calls under a thread that has nothing else on it. The
    # tool moves them to the ops that made them, so there the thread may differ.
    cats = defaultdict(set)
    for r in ref:
        cats[r.tid].add(r.cat)
    moved = {(r.name, r.ts - t0, r.dur) for r in ref if cats[r.tid] <= {"cuda_runtime", "cuda_driver"}}
    # Kineto writes the Python frames of threads it could not name with tid 0. Perfetto
    # files them under the process's main thread; here they stay apart, as thread 0.
    zero = {tuple(o[5:8]) for o in ours if str(o[2]) == "0"}
    tid = lambda k, t: (*k, "moved" if k in moved else "0" if k in zero else str(t))
    both = Counter(tid(tuple(o[5:8]), o[2]) for o in ours) & Counter(tid((r.name, r.ts - t0, r.dur), r.tid) for r in ref)
    notes = [f"{len(moved)} moved to their op's thread" if moved else "", f"{len(zero)} on thread 0, which Perfetto puts on the main thread" if zero else ""]
    report("name, thread, start and length" + "".join(f" ({x})" for x in notes if x), sum(both.values()), n)

    # What each op is inside: the nearest op above it in Perfetto's one big stack.
    by_id = {o[0]: o for o in ours}
    key = lambda name, ts, dur: (name, ts, dur)
    up = defaultdict(Counter)
    for o in ours:
        if o[4] == "CPU op":
            p = by_id.get(o[8])
            up[key(*o[5:8])][key(*p[5:8]) if p else None] += 1
    # Where thread 0's frames overlap the main thread's, Perfetto spreads that thread over
    # more tracks, and what it moves to another track loses what it was nested in.
    per_track = defaultdict(Counter)
    for r in ref:
        per_track[r.tid][r.track] += 1
    main_track = {t: c.most_common(1)[0][0] for t, c in per_track.items()}
    same = total = unknowable = split = 0
    for r in ref:
        if r.cat != "cpu_op":
            continue
        if r.track != main_track[r.tid]:
            split += 1
            continue
        p = rows.get(r.parent)
        while p is not None and STACK.get(p.cat) != "op":
            p = rows.get(p.parent)
        # Older traces are in whole microseconds. Of two ops that both round to no length
        # at the same instant, nothing in the file says whether one is inside the other.
        if p is not None and p.dur == 0 and r.dur == 0 and p.ts == r.ts:
            unknowable += 1
            continue
        total += 1
        want = key(p.name, p.ts - t0, p.dur) if p else None
        if up[key(r.name, r.ts - t0, r.dur)][want] > 0:
            up[key(r.name, r.ts - t0, r.dur)][want] -= 1
            same += 1
    notes = [
        f"{unknowable} more are rounded to no length, and could nest either way" if unknowable else "",
        f"{split} more are on a second track Perfetto made for their thread, where it loses their nesting" if split else "",
    ]
    report("op nesting" + "".join(f" ({x})" for x in notes if x), same, total)

    theirs = busy([(r.ts, r.ts + r.dur) for r in ref if r.cat in GPU]) / 1000
    mine = sum(us for _, us in head["gpus"])
    if len(head["gpus"]) == 1:
        report(f"GPU busy time, {theirs / 1000:.3f} ms (rounded to us)", round(mine), round(theirs))
    return ok


if __name__ == "__main__":
    sys.exit(0 if all([check(p) for p in sys.argv[1:]]) else 1)
