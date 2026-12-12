---
name: torchcli
description: Find out why PyTorch code is slow, or what is holding GPU memory and why it ran out, with the torchcli command line tool. Use when asked to profile or speed up PyTorch training or inference, about CUDA OOMs, high or growing GPU memory, fragmentation or memory leaks; when given a torch.profiler trace (.json, .json.gz, .pt.trace.json, .pftrace) or a snapshot from torch.cuda.memory._dump_snapshot() (.pickle, or the same as JSON); or to check whether a change made a model faster or smaller.
---

# Reading PyTorch traces and memory snapshots with `torchcli`

`torchcli FILE` prints a summary of either kind of file. **Findings** in it name a rule, the
evidence, and the next command to run, ready for a shell. `torchcli perf` has the commands for
profiler traces (time) and `torchcli mem` those for memory snapshots; `torchcli --help` lists
them all. Install it with `cargo install --git https://github.com/kapilsh/torchcli`.

Output is plain when piped, and `--json` gives the same with every number: times are
microseconds in fields named `*_us`, sizes are bytes. Report numbers as torchcli prints them,
with the event id or address, so the user can look. Don't add estimates of your own to them.

Slow? Record a trace (A). Out of memory, or too much of it? Record a snapshot (B).

# A. Traces: where the time went

## Record a trace (skip if you have one)

```python
from torch.profiler import profile, schedule, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=2, active=3),  # skip compile and warmup
    with_stack=True,                                # lets blame name your functions
    record_shapes=True,
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json.gz"),
) as prof:
    for step, batch in enumerate(loader):
        train_step(batch)
        prof.step()
        if step == 6:
            break
```

Profile steady state, not the first steps. Keep `with_stack=True`: without it,
blame can only name ops, not the user's code.

## Read it, in this order

1. `torchcli trace.json.gz`: the summary. Read **GPU busy** and **Findings** first.
   Every finding names a rule, its evidence, and the command that shows more.
2. Follow what the summary points at:
   - GPU busy is low: `torchcli perf gaps TRACE`. It lists the longest idle stretches and
     what the main thread was in during each. Host syncs, data loading, Python overhead
     and Triton compilation show up here.
   - GPU busy is high: `torchcli perf kernels TRACE` and `torchcli perf blame TRACE`, for the
     kernels that cost most and the functions that launched them.
   - Waiting for the GPU: `torchcli perf events TRACE --kind runtime -g Synchronize --longest`,
     then `torchcli perf show TRACE ID` gives the Python line (`source`) that synced.
   - One step is slow: `torchcli perf steps TRACE`, then `--step N` on any command.
3. `torchcli perf show TRACE ID` for any id. It shows what the event is inside, what
   launched it and from which function, and what it launched.
4. After changing code, record again and run `torchcli perf diff before.json.gz after.json.gz`.
   It compares per step by default, so traces with different step counts still compare.

## Reading the answers right

- `blame` rows are functions: `file.py:N fn` means the function **defined** at line
  N, as Kineto records it, not the line that ran. Read the function to find the call.
- `(backward)` is autograd's work for what that function ran forward.
- "nearly all in F; by the op it called" means one function launched nearly
  everything (a whole model call), so the summary splits it by op instead. Use
  `torchcli perf blame TRACE --all-frames` or `--by module` to look deeper.
- Narrow any command with `--step 3`, `--range REGEX` (record_function ranges) or
  `--window 10ms..25ms`. Times are from the start of the trace.
- `torchcli perf info TRACE` shows the threads, streams, devices and a count of every record.
  Check it when something seems missing.

# B. Snapshots: what holds the memory

## Record a snapshot (skip if you have one)

```python
import torch
torch.cuda.memory._record_memory_history(max_entries=200_000)
try:
    run()                       # the code that OOMs, or a few training steps
finally:
    torch.cuda.memory._dump_snapshot("snap.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
```

Start recording before the memory you care about is allocated: what came before is
only in the end state. If the run is long, raise `max_entries`; a ring buffer that
wraps loses the start (torchcli says so). For torch.compile, pass
`compile_context=True` to see which compiled region each allocation came from.

## Read it, in this order

1. `torchcli snap.pickle`: the summary. Read **Findings** first; each names a rule, its
   evidence and the command that shows more. Then the numbers at the snapshot:
   *allocated* is what live tensors hold, *reserved* is what the caching allocator holds
   from the driver, and *free but reserved* is the gap.
2. Follow what it points at:
   - An OOM: `torchcli mem history snap.pickle` (it opens at the last OOM). It says why the
     request failed: a big enough block existed but in another pool or stream; enough
     was free but in pieces (fragmentation); or the cache was nearly empty and the card full.
   - Memory high at the peak, not at the end: `torchcli mem timeline snap.pickle` lists what
     was alive at the peak, by source. `--at N` for any other event.
   - Live memory at the snapshot: `torchcli mem allocations snap.pickle`, then `--stack` for
     the full stack of a source, or `--grep NAME` to find one.
   - Fragmentation: `torchcli mem segments snap.pickle --fragmented --sort free` shows
     segments pinned by small live blocks, and the free block sizes.
   - Private pools: `torchcli mem pools snap.pickle`; then `--pool ID` on any command.
3. `torchcli mem show snap.pickle 0x7f...` for an address (from an error or a log), or
   `torchcli mem show snap.pickle 123` for an event: what it is, its stack, and the state then.
4. A leak shows on `torchcli mem timeline` as live memory that climbs step after step and
   never comes back down; `torchcli mem allocations` names the line holding it.

## Reading the answers right

- A *source* is the innermost frame of the user's own code (not torch, not installed
  packages, not generated inductor code). A source like `AddmmBackward0 (autograd
  backward)` is an allocation made in backward, on autograd's thread, with no Python.
- The timeline's *live tensors* are requested bytes (the trace records what was asked
  for); allocated at the snapshot is rounded blocks. *Rounding waste* is the difference.
- A pool's kind comes with its evidence. "Inferred" means a guess from the streams.
- Free memory in a private pool cannot serve ordinary allocations, and
  `torch.cuda.empty_cache()` does not release it while the pool's owner is alive.
- `torchcli mem info snap.pickle` shows what was recorded (stacks, pool ids, user_metadata,
  compile context) when something seems missing.

For the fix, findings suggest the usual ones (`expandable_segments:True`, a different
`max_split_size_mb`, sharing a graph pool); check the next snapshot with the same
commands.
