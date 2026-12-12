#!/usr/bin/env python3
"""Record the witness fixtures: snapshots, and what torch said when it took them.

    python3 scripts/mem_make_fixtures.py            # all of them (needs a CUDA GPU and torch)
    python3 scripts/mem_make_fixtures.py fragmented # just one

Writes tests/fixtures/mem/w-NAME.pickle and w-NAME.witness.json. tests/mem_witness.rs holds
torchcli to what the witness file says, which comes from torch, not from torchcli:

  stats        torch.cuda.memory_stats() at the end: reserved, active, allocated and
               requested bytes, segments and live blocks, peaks, OOMs
  checkpoints  at points mid-run: memory_stats() and a full torch.cuda.memory._snapshot(),
               with how many trace events there were then. The allocator's state that
               torchcli rebuilds for that event, from the final snapshot alone, must be
               the one torch held.
  lines        which line of this script allocated how many bytes (and how many
               tensors) still alive at the end, from the frame that called torch.empty
  streams      a free that waits on another stream (active_pending_free) mid-run
  pools        what each private pool is (a CUDA graph's, or a MemPool), from the
               handles torch returned, and a MemPool's reserved bytes from its own
               pool.snapshot()

Each scenario runs in its own process: the caching allocator's state is global, and
expandable_segments has to be set before CUDA starts.
"""

import json
import os
import pathlib
import subprocess
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "mem"
SCENARIOS = {}


def scenario(fn=None, env=None):
    def wrap(f):
        SCENARIOS[f.__name__] = (f, env or {})
        return f
    return wrap(fn) if fn else wrap


STATS = [
    "reserved_bytes.all.current", "active_bytes.all.current", "allocated_bytes.all.current",
    "requested_bytes.all.current", "segment.all.current", "segment.large_pool.current",
    "segment.small_pool.current", "active.all.current", "reserved_bytes.all.peak",
    "requested_bytes.all.peak", "allocated_bytes.all.peak", "num_ooms",
]


class Witness:
    def __init__(self, name, max_entries=1_000_000):
        import torch
        self.torch = torch
        self.name = name
        self.w = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "checkpoints": [],
                  "lines": {}, "pools": {}, "pool_reserved": {}}
        torch.cuda.init()
        torch.cuda.memory._record_memory_history(max_entries=max_entries)
        torch.cuda.reset_peak_memory_stats()

    def stats(self):
        s = self.torch.cuda.memory_stats()
        return {k: s.get(k, 0) for k in STATS}

    def checkpoint(self):
        """The allocator's state now, and how many trace events led to it."""
        snap = self.torch.cuda.memory._snapshot()
        k = len(snap["device_traces"][0])
        self.w["checkpoints"].append({
            "k": k,
            "stats": self.stats(),
            "segments": sorted([s["address"], s["total_size"], list(s.get("segment_pool_id", (0, 0))), bool(s.get("is_expandable"))]
                               for s in snap["segments"] if s["device"] == 0),
            "blocks": sorted([b["address"], b["size"], b["requested_size"], b["state"]]
                             for s in snap["segments"] if s["device"] == 0 for b in s["blocks"]
                             if b["state"] != "inactive"),
        })

    def mark(self, t):
        """Count a tensor against the line that made it, as torch's stack will show it.
        Call it on that same line: w.mark(torch.empty(...))."""
        import inspect
        f = inspect.currentframe().f_back
        key = f"{f.f_code.co_filename}:{f.f_lineno}:{f.f_code.co_name}"
        b, c = self.w["lines"].get(key, [0, 0])
        self.w["lines"][key] = [b + t.untyped_storage().nbytes(), c + 1]
        return t

    def save(self):
        torch = self.torch
        torch.cuda.synchronize()
        self.w["stats"] = self.stats()
        path = OUT / f"w-{self.name}.pickle"
        torch.cuda.memory._dump_snapshot(str(path))
        torch.cuda.memory._record_memory_history(enabled=None)
        (OUT / f"w-{self.name}.witness.json").write_text(json.dumps(self.w, indent=1) + "\n")
        print(f"wrote {path.name} ({path.stat().st_size // 1024} KiB)")


def _model(d=256, layers=3):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x):
            return x + self.ff(self.ln(x))

    return nn.Sequential(*[Block() for _ in range(layers)]).cuda()


@scenario
def training():
    """A small model, three Adam steps, a checkpoint after each, and a buffer per line kept."""
    import torch
    w = Witness("training")
    keep = [w.mark(torch.empty(1 << 18, device="cuda"))]  # one buffer, from this line
    model = _model()
    opt = torch.optim.Adam(model.parameters())
    w.checkpoint()
    for _ in range(3):
        x = torch.randn(16, 128, 256, device="cuda")
        model(x).square().mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        w.checkpoint()
        keep.append(w.mark(torch.empty(3000, device="cuda")))  # 12,000 bytes asked, three times
    w.save()


@scenario
def fragmented():
    """Large and small interleaved, then the large freed: free space in pieces."""
    import torch
    w = Witness("fragmented")
    big, small = [], []
    for i in range(24):
        big.append(torch.empty(3 << 20, device="cuda"))
        small.append(w.mark(torch.empty(70_000, device="cuda")))  # survivors that pin their segments
        if i % 6 == 5:
            w.checkpoint()
    del big
    w.checkpoint()
    w.save()


@scenario
def oom():
    """Ask for more than the card has, twice; catch both."""
    import torch
    w = Witness("oom")
    keep = [w.mark(torch.empty(64 << 20, device="cuda"))]
    free, total = torch.cuda.mem_get_info()
    for ask in (total * 2, total // 4 * 3 + free):
        try:
            torch.empty(ask // 4, device="cuda")
        except torch.OutOfMemoryError:
            pass
        w.checkpoint()
    w.save()


@scenario(env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
def expandable():
    """Expandable segments: mapped and unmapped a piece at a time."""
    import torch
    w = Witness("expandable")
    xs = []
    for i in range(12):
        xs.append(torch.empty((i + 1) << 18, device="cuda"))
        if i % 4 == 3:
            w.checkpoint()
    keep = xs[::3]
    del xs
    torch.cuda.empty_cache()                      # unmaps what is free
    w.checkpoint()
    keep.append(w.mark(torch.empty(5 << 20, device="cuda")))
    w.checkpoint()
    w.save()


@scenario
def graphs():
    """Two graphs sharing a pool, one in a pool of its own: private pools by id."""
    import torch
    w = Witness("graphs")
    model = _model(d=192, layers=2)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            model(torch.randn(8, 64, 192, device="cuda"))
    torch.cuda.current_stream().wait_stream(s)
    shared = torch.cuda.graph_pool_handle()
    gs = []
    for b in (4, 8):
        x = torch.randn(b, 64, 192, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=shared):
            y = model(x)
        gs.append((g, x, y))
        w.checkpoint()
    own = torch.cuda.CUDAGraph()
    x = torch.randn(2, 64, 192, device="cuda")
    with torch.cuda.graph(own):
        y = model(x)
    gs.append((own, x, y))
    w.w["pools"][",".join(map(str, shared))] = "graph"
    w.w["pools"][",".join(map(str, own.pool()))] = "graph"
    for g, _, _ in gs:
        g.replay()
    w.checkpoint()
    w.save()


@scenario
def mempool():
    """A KV cache in a MemPool, a scratch pool half freed: per-pool reserved, from torch."""
    import torch
    w = Witness("mempool")
    kv, scratch = torch.cuda.MemPool(), torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(kv):
        cache = [w.mark(torch.empty(4 << 20, device="cuda")) for _ in range(6)]
    w.checkpoint()
    with torch.cuda.use_mem_pool(scratch):
        tmp = [torch.empty(3 << 20, device="cuda") for _ in range(8)]
    del tmp[::2]
    w.checkpoint()
    keep = [w.mark(torch.empty(1 << 20, device="cuda"))]
    for p in (kv, scratch):
        key = ",".join(map(str, p.id))
        w.w["pools"][key] = "mempool"
        w.w["pool_reserved"][key] = sum(s["total_size"] for s in p.snapshot())
    w.save()


@scenario
def streams():
    """A tensor freed while a side stream still uses it: pending, then freed."""
    import torch
    w = Witness("streams")
    s = torch.cuda.Stream()
    keep = [w.mark(torch.empty(1 << 20, device="cuda"))]
    for i in range(3):
        x = torch.empty(2 << 20, device="cuda")
        with torch.cuda.stream(s):
            torch.cuda._sleep(50_000_000)         # keep the side stream busy
            x.add_(1)
        x.record_stream(s)
        del x
        w.checkpoint()                            # x waits on the side stream: active_pending_free
        torch.cuda.synchronize()
        y = torch.empty(1024, device="cuda")      # the allocator sees the stream is done
        w.checkpoint()
        del y
    w.save()


@scenario
def wrapped():
    """A ring buffer far too small: the trace starts mid-run."""
    import torch
    w = Witness("wrapped", max_entries=300)
    keep = []
    for i in range(400):
        t = torch.empty(1000 + i * 37, device="cuda")
        if i % 10 == 0:
            keep.append(t)
    w.w["wrapped"] = True
    w.save()


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    if os.environ.get("MEMVIZ_SCENARIO"):
        fn, _ = SCENARIOS[os.environ["MEMVIZ_SCENARIO"]]
        fn()
        return
    for name in names:
        _, env = SCENARIOS[name]
        e = {**os.environ, **env, "MEMVIZ_SCENARIO": name}
        subprocess.run([sys.executable, __file__], env=e, check=True)


if __name__ == "__main__":
    main()
