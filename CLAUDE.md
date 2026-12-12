# torchcli

A command line tool for what PyTorch's recorders write: profiler traces (`torchcli perf`:
Kineto's JSON, cuspy's `.pftrace`) and CUDA memory snapshots (`torchcli mem`: the pickle from
`torch.cuda.memory._dump_snapshot()`, or the same as JSON). Its readers are people at a
terminal and agents reading pipes, so both kinds of output matter equally.

It was made by joining perfview-cli and memory-viz-cli, which it replaces. Work here, not there.

## How it fits together

    src/source.rs   open a file (mmap, gzip, zstd, streams) and tell a trace from a snapshot
    src/perf/       a trace's bytes -> json.rs | pftrace.rs -> builder.rs -> assemble.rs -> Model
    src/mem/        a snapshot's bytes -> decode.rs (JSON | unpickle.rs) -> value.rs -> snapshot.rs -> Snapshot
    src/cli/mod.rs  the arguments; what may be left out of them (`route`); Out, shared by both halves
    src/cli/ui.rs   the one place that decides colour, bars and cutting: none of it when piped
    src/cli/perf/, src/cli/mem/   the commands (mod.rs: clap and scopes; tui.rs; the rest print)

The two halves share `source.rs`, `cli/mod.rs` and `cli/ui.rs`, and nothing else, on purpose:
each model is a port of a web viewer's and is compared with it line by line, down to how a
number rounds (so two `format.rs`). Share how things are opened and printed, not how they
are counted.

**perf**, a port of perfview (github.com/kapilsh/perfview, at ../perfview):
- `assemble.rs` sorts events so each lane is a contiguous run that does not overlap.
  Everything after it is binary searches over columns, and does not know the file's format.
- Times are i64 nanoseconds from the first event; `Model::t0` keeps the file's own origin.
- Big JSON is parsed in parallel chunks (`json.rs`). If any chunk does not end exactly where
  the next starts, it parses again in one pass. A test holds the parts equal to the whole.
- `model.rs` answers questions about one trace; `analysis.rs` holds what is built on those:
  blame, steps, findings, compare. Neither prints anything.

**mem**, a port of memory viz's `src/lib` (github.com/kapilsh/memory_viz, at ../oomscope or ../memory_viz):
- Same names, same order of work, same quirks: `snapshot.rs` is `snapshot.js`, `timeline.rs`
  is `allocTimeline.js`, `history.rs` is `history.js`, `structure.rs` is `structure.js` (no
  layout), `frames.rs` is `frames.js`. `analysis.rs` is the Overview's `Diagnosis` and the
  History's OOM card.
- `unpickle.rs` reads only value opcodes. GLOBAL, REDUCE, BUILD and the rest are refused by
  name: nothing in a file is ever executed. Keep it that way.
- `value.rs` keeps a finished list once and each short string once: pickle writes every
  event's stack in full, and a million events have a few hundred distinct ones. That, and
  reading each event dict in one pass, is what makes it fast.
- Device event indices (`#N`) are what every command prints. A pool's timeline is a list of
  device event indices; models built from it count positions in that list, and the CLI maps
  them back with `report::dev_event`.

## Rules

- **Numbers need an outside witness.** Don't test a number only against this code.
  `tests/perf_accuracy.rs` checks against `key_averages()`, the profiler's own links and ids,
  the JSON of the same capture, and a count of records; `tests/mem_witness.rs` against what
  torch reported when each `w-*` snapshot was taken; `tests/mem_unpickle.rs` against Python's
  `pickle`. No tolerances to make a mismatch pass: find the reason.
- **Same models as the viewers.** The parity scripts must print `ok` for every file. A reading
  bug is fixed in both repos, with a test in each. Where torchcli differs on purpose, the
  README says so.
- **A check must be able to fail.** When adding one, break the code it guards and watch it fail.
- **Nothing is dropped silently.** `info` counts every record. A snapshot that wrapped its ring
  buffer says so wherever a number depends on it.
- **Fast on big files.** The README's table is the bar; time a change to a reader against it.
  Columns, not structs per event. In the TUI a frame costs what is on screen.
- **No rayon inside a `OnceLock` initializer** (see `perf/model.rs`, `Cache`). A worker that
  blocks on the lock can starve the work that fills it, and the tests hang.
- **What we suggest has to run.** Every "→ torchcli …" is pasted into shells: name the group,
  put the file through `cli::arg`, and write an event as `2209`, as `#2209` is a comment to a
  shell. `tests/cli.rs` runs them all.
- **`source::kind` only says what it is sure of**, as `perf` and `mem` refuse a file on its
  word. Unsure is `None`, and then the user is asked to say.
- **Say what is true of the data.** A frame's line in Kineto is where the function is
  *defined*, so blame names functions, not lines. A memory event's size is what was asked for,
  so "live tensors" are requested bytes, not blocks. A pool's kind is evidence, and the
  evidence is printed. An agent will act on labels and help literally: write them with care.

## Fixtures

- `tests/fixtures/perf`: copies of perfview's public samples, made by its `scripts/make_traces.py`.
- `tests/fixtures/mem`: the numbered ones are memory viz's `public/samples` (made by its
  `scripts/make_test_snapshots.py`); `types_*` and `snapshot_shape.*` are its unpickler
  fixtures; `w-*` are recorded here by `scripts/mem_make_fixtures.py` on a GPU, each with its
  `.witness.json`.
- For big ones: memory viz's `scripts/make_big_snapshot.py F 1000000`. Don't check them in.

## To add

- **A command**: `Cmd` in `cli/perf/mod.rs` or `cli/mem/mod.rs`, with `--json`, a case in
  `tests/cli.rs` or `tests/mem_cli.rs`, and a line in the README's table. `route` and `--help`
  find it by themselves.
- **A finding**: a rule in that half's `analysis::findings` (for `mem`, in memory viz's
  Overview too). Give it a name, the evidence, and the command that shows more. Add a fixture
  where it fires, and check it stays quiet on the others.
- **A new event category, field or action**: in the viewer as well. `perf/kinds.rs` and
  `perf/pftrace.rs`; or `mem/snapshot.rs` (`Field`, `Act`), `mem/dump.rs` and `scripts/mem_dump.mjs`.

## Before saying it works

    cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release
    uv run scripts/perf_verify.py tests/fixtures/perf/*.gz
    uv run scripts/perf_parity.py tests/fixtures/perf/*.gz        # needs ../perfview with npm install
    uv run scripts/mem_parity.py tests/fixtures/mem/[0-9]*.pickle tests/fixtures/mem/w-*.pickle tests/fixtures/mem/snapshot_shape.*

Run the commands you changed on a fixture, on a terminal and piped, and look at the output.
For the TUI, `uv run scripts/drive_tui.py F "key:2;move:70,30;show"` runs it in a pty and prints
the screen after keys and mouse events (tmux cannot send mouse events). When what a command or
the TUI shows changes, `uv run scripts/screenshots.py` remakes docs/; look at them before committing.
