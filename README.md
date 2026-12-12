# torchcli

PyTorch's profiler traces and CUDA memory snapshots in the terminal: what is slow, what
holds the memory, and why.

```
torchcli trace.json.gz      # torch.profiler: is the GPU busy, what kept it waiting, which of your functions cost the most
torchcli snap.pickle        # torch.cuda.memory._dump_snapshot(): who holds the memory, what is fragmented, why it went OOM
```

`torchcli FILE` works out which it is and prints a summary whose findings name the next
command to run. A 2.7 GB trace takes 1.3 s, a million-event snapshot 0.5 s.

It is made for people and for agents alike. On a terminal it draws colour and bars, and
`torchcli tui FILE` is a timeline to look around in; piped, it prints plain text with every
name whole, and `--json` gives every number. Nothing in a file is ever executed: the
pickle reader knows only values, and refuses anything that would build an object.

![torchcli tui on a trace: CPU threads above and the GPU below, a kernel chosen and another under the mouse](docs/perf-tui-timeline.png)

![torchcli tui on a snapshot: every allocation over a leaking training run, stacked as made, reserved drawn over](docs/mem-tui-timeline.png)

It is the terminal side of two web viewers, [perfview](https://github.com/kapilsh/perfview)
and [memory viz](https://github.com/kapilsh/memory_viz), and reads files with the same
models. It replaces `perfview-cli` and `memory-viz-cli`: `perfview X` is now
`torchcli perf X`, and `memviz X` is `torchcli mem X`.

## Install

```
cargo install --git https://github.com/kapilsh/torchcli
```

That puts `torchcli` in `~/.cargo/bin`. It needs Rust 1.88 or later ([rustup.rs](https://rustup.rs)).

## Commands

`torchcli perf` has the commands for traces, `torchcli mem` those for snapshots. Leave that
word out and the file decides: `torchcli tui FILE`, `torchcli kernels FILE`. Files may be
gzip or zstd; `-` is standard input. Every command takes `--json`.

### `torchcli perf`: profiler traces

Kineto's Chrome trace JSON, and cuspy's Perfetto `.pftrace`.

| Command | What it answers |
|---|---|
| `summary` | Everything at once: GPU use, steps, top kernels and ops, where GPU time came from, idle gaps, findings. |
| `kernels` | GPU kernels, copies and memsets by name: time, share, calls, average, longest. |
| `ops` | PyTorch's `key_averages()`: ops, or `--by calls`, `ranges`, `modules`, `python`. Total, self, GPU time, memory. |
| `blame` | GPU time by what asked for it: the functions of your code (`--by source`), `module`, `op` or `range`. |
| `gaps` | The longest stretches each GPU had nothing to run, and what the main thread was doing then. |
| `steps` | Each `ProfilerStep`: time, GPU busy, compute, communication, copies, kernels, CPU waits. |
| `diff A B` | What changed between two runs, per step: step time, GPU use, and the kernels and ops that moved most. |
| `events` | Find events by name (`-g`), `--kind`, `--thread`, `--min` length; by time or `--longest`. |
| `show FILE ID` | One event: what it is inside, what launched it and from which function, what it launched, its args. |
| `info` | What is in the file: devices, threads and streams, counters, and a count of every record. |
| `tui` | The timeline, with the tables beside it. |

Any table can be narrowed to `--step 3`, `--range 'forward'` (record_function ranges, a regex)
or `--window 10ms..25ms`. Times are from the start of the trace. Every row has an event id
(`#16935`) that `show` explains.

![torchcli on sync.json.gz: GPU use, steps, the costliest kernels and ops, which functions the GPU time came from, idle gaps, and a finding](docs/perf-summary.png)

The finding points at line 339 of the script that made the trace:
`[p.norm().item() for p in model.parameters()]`, a sync for every parameter.

`diff` compares per step, so runs of different lengths compare. Here, eager against
`torch.compile` of the same model:

![torchcli diff kineto.json.gz compiled.json.gz: step time, GPU use and copies before and after, and the kernels and ops that changed most](docs/perf-diff.png)

**What `blame` charges.** For each kernel, the launch that queued it, and the Python stack at
that moment: the innermost function that is not in torch, an installed package, a downloaded
kernel or Python itself. Kineto names a frame `file.py(N): fn`, where `N` is the line `fn` is
*defined* on, so a row is a function, not the line inside it that ran. Backward kernels run on
autograd's thread, which has no Python; they are charged to the function that ran the forward
op they belong to, marked `(backward)`. This needs a trace recorded `with_stack=True`; without
it, `blame` falls back to the op your code called.

### `torchcli mem`: memory snapshots

```python
torch.cuda.memory._record_memory_history(max_entries=100_000)
# ... run your model, or catch the OOM ...
torch.cuda.memory._dump_snapshot("snap.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

Without `_record_memory_history` there is still a snapshot, but only its end state: no
timeline, no history, and no stacks. A snapshot saved as JSON
(`json.dump(torch.cuda.memory._snapshot(), f)`) reads the same.

| Command | What it answers |
|---|---|
| `summary` | Everything at once: reserved, allocated, utilisation, free but reserved, fragmentation, rounding waste; the peaks and OOMs; pools; who holds it; findings. |
| `allocations` | Memory alive at the snapshot by the line of *your* code that allocated it (`--stack` for the rest of the stack, `--grep` to filter). Also `blame`. |
| `segments` | The memory map: every segment, drawn to scale on a terminal, with what is live and free in it (`--fragmented`, `--sort free`, `--blocks`); the sizes of the free blocks. |
| `pools` | The default pool and every private one (CUDA graphs, `MemPool`s): what each holds, what made it, and the evidence for that. |
| `structure` | The allocator's layers: device → pool → free list (pool, size class, stream) → segment → who holds it. |
| `timeline` | Memory over the trace: the peaks, the OOMs, and what was alive at the peak (or `--at` any event), by source. |
| `history` | The allocator's state right after any event (`--at N`, `oom`, `peak`): every segment and block as it stood. |
| `events` | The trace's events, by `--action`, `--min` size, `--range`, or `--grep` (an address, or text in the stack or metadata). |
| `search` | Every allocation over the trace that matches an address or text, as memory viz's search box finds them. |
| `show FILE WHAT` | One thing in detail: an address (`0x7f…`, anywhere inside a block), or an event (`2209`). |
| `info` | What is in the file: devices, a count of every record and the keys each kind carried, the allocator's settings. |
| `tui` | All of it to look around in, with the timeline drawn as memory viz draws it. |

Every command takes `--device N` and `--pool` (an id like `1,0`, a name from
`_set_memory_metadata({"pool": …})`, or a kind: `graph`, `mempool`, `default`), and then
counts that pool alone. Events are numbered from 0 in trace order (`#N`); addresses are hex.

![torchcli on 12-cuda-graphs.pickle: the numbers at the snapshot, memory over the trace, three pools, who holds it, and two findings](docs/mem-summary.png)

`timeline` finds the peak and says what was alive then, which is usually the question when a
run OOMs. Here, a training loop that appends every step's output to a list. The live-tensor
series is what the tensors asked for: the trace records requested sizes, not rounded blocks.

![torchcli timeline 07-leak.pickle: the series over the trace, the peaks, and what was alive at the peak by source](docs/mem-timeline.png)

`history` rebuilds the allocator's state at any event from the snapshot alone, by undoing the
trace back from it. It starts at the last OOM, if there is one, and says which of three ways it
failed: a big enough free block existed but in another pool or on another stream; enough was
free but in pieces; or the cache was nearly empty and the card was full.

![torchcli history 04-oom.pickle: the OOM, why it failed, and the segments as they stood then](docs/mem-history.png)

## The TUI

`torchcli tui FILE`. `?` lists every key; tabs are the number keys or a click.

**On a trace**, the CPU threads are on top, the main thread first, and the GPU streams keep
their place below a rule while the CPU rows scroll. The tabs are Timeline, History (every event
in time order beside the timeline), Kernels, Ops and Blame; Enter on a table's row shows its
longest event on the timeline.

| | |
|---|---|
| `w` `s` `a` `d`, the wheel, a drag | zoom and pan; a drag zooms to the stretch dragged over |
| arrows, click | the cursor and row; `z` or a double-click zooms to the event |
| `g` · `[` `]` | from a kernel to its launch and back · step through `ProfilerStep`s |
| right-click, `m` | a menu: its launch or its GPU work, highlight every one of its name, copy the command that shows it |
| `p` · `f` | the Python stack, hidden until asked for · fold or unfold a thread |
| `/` `n` `N` | search |

![A right-click on a kernel: zoom to it, go to its launch, highlight every one of its name, copy the command that shows it, fold its stream](docs/perf-tui-menu.png)

![The History tab: every event in time order beside the timeline, the chosen one lit in both](docs/perf-tui-history.png)

**On a snapshot**, the tabs are Overview, Timeline (every allocation as a band as tall as its
size), Segments (the memory map), Allocations, History (every event beside the allocator's
state right after it) and Structure.

| | |
|---|---|
| `w` `s` `a` `d`, the wheel, a drag, `0` | zoom and pan the timeline; `0` shows everything |
| hover, click | what a band is; pin it. `z` zooms to its lifetime, `h` opens History where it was made |
| `v` · `c` | segments, not allocations · colour by source line |
| `p` · `D` | pick a pool · a device, in every tab |
| `/` `n` `N` | search by address (one inside a block finds the block), file, function or metadata |
| `↑` `↓` · `t` · `o` | in History: step · pick a kind · go to the OOM |

![The Segments tab: a fragmented heap, one block chosen and its stack beside it](docs/mem-tui-segments.png)

![The History tab at the second OOM of 04-oom.pickle](docs/mem-tui-history.png)

## For agents

- Pipe it, or pass `--json`. Piped output has no colour, bars or cut names. In JSON, times are
  microseconds in fields named `*_us`, sizes are bytes, addresses are `0x…` strings.
- Findings name a rule, give their evidence, and the command that shows more, complete and
  quoted for a shell (`next` in JSON).
  Traces: `gpu-idle`, `host-sync`, `small-kernels`, `pageable-copy`, `slow-step`,
  `exposed-comm`, `out-of-memory`, `profiler-overhead`. Snapshots: `oom`, `fragmentation`,
  `idle-reserved`, `rounding-waste`, `small-pool`, `private-pools`, `healthy`.
- `torchcli diff before.json.gz after.json.gz --json` is the check after a change.
- Errors are one sentence on stderr, and exit code 2.
- [`skills/torchcli/SKILL.md`](skills/torchcli/SKILL.md) teaches an agent to record a trace or a
  snapshot and work through it. For Claude Code: `cp -r skills/torchcli ~/.claude/skills/`.

## Is it right?

Every number is checked against an answer that is not ours. `cargo test`, for traces:

| What | Against |
|---|---|
| Op and kernel tables: calls, total, self, GPU time, memory | PyTorch's `key_averages()` of the same capture |
| Links from GPU work to its launch, and from forward to backward | the links the profiler wrote in the file |
| `blame --by op` | the op Kineto's External id names for each kernel |
| What a wait on a CUDA event waited for | the call the profiler names, and that the work ended before the wait did |
| `.pftrace` reading | the JSON export of the same capture, to the nanosecond |
| Nothing left out | a count of every record in the file (`torchcli perf info`) |

and for snapshots, recorded on an RTX 4090 with torch 2.8 beside what torch said then
(`tests/fixtures/mem/w-*.witness.json`):

| What | Against |
|---|---|
| Reserved, active, allocated and requested bytes; segments; live blocks; OOMs | `torch.cuda.memory_stats()` when the snapshot was taken |
| The peaks of live tensors and of reserved memory | torch's `requested_bytes` and `reserved_bytes` peaks |
| The allocator's state rebuilt for an event mid-run, from the final snapshot alone | a snapshot torch took at that event, and `memory_stats()` then |
| Who holds what | the lines that made each kept tensor, and how many bytes each asked for |
| What each private pool is, and a MemPool's reserved bytes | the pool handles torch returned, and the pool's own `snapshot()` |
| Unpickling | Python's `pickle` and `json` of the same values, protocols 2–5 |

Three scripts check whole files against other programs, and agree on every sample here:

| | |
|---|---|
| `uv run scripts/perf_verify.py TRACE` | Perfetto's trace processor: every event's name, thread, start, length and nesting, and GPU busy time |
| `uv run scripts/perf_parity.py TRACE` | perfview, event for event |
| `uv run scripts/mem_parity.py SNAPSHOT` | memory viz: stats, blame, pools, blocks, every band of the timelines, a drawn frame pixel for pixel, searches, and the state at fifty events |

The known differences from `key_averages()` and Perfetto are perfview's, and are listed in
[its README](https://github.com/kapilsh/perfview#is-it-right). One number differs from memory
viz's Overview on purpose: with `expandable_segments:True` memory is mapped with `segment_map`,
which the Overview's "peak reserved" does not count. `torchcli` counts it, and agrees with torch.

## Is it fast?

On a 13th Gen i9-13900K (32 threads), from the file to the answer:

| | |
|---|---|
| `torchcli info`, a 2.7 GB trace (8.8 million events) | 0.9 s |
| `torchcli`, the same: everything | 1.3 s |
| `torchcli`, a 320 MB trace | 0.23 s |
| `torchcli`, a snapshot of 1M events (151 MB) | 0.51 s, 574 MB of memory |
| perfview in a browser, to open the 2.7 GB trace | 3.7 s |
| Perfetto's UI, to open it | 24.8 s |

Plain files are mapped, not read. Trace JSON is parsed in parallel. A pickle cannot be (its
memo refers back across the whole file), but a million events have a few hundred distinct
stacks, and the reader keeps each once. In the TUI a frame costs what is on screen, so the
biggest files scroll as smoothly as small ones.

## Development

[CLAUDE.md](CLAUDE.md) says how it is put together, and what to run before saying a change works.
