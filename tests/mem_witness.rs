//! Is it right? Each w-*.pickle was recorded on a GPU by scripts/mem_make_fixtures.py,
//! beside a w-*.witness.json of what torch itself said at the time. Nothing in
//! the witness comes from torchcli:
//!
//! - the end state against torch.cuda.memory_stats(): reserved, active, allocated
//!   and requested bytes, segments by pool, live blocks, OOMs, peaks;
//! - the allocator's state that torchcli rebuilds for an event mid-run, from the
//!   final snapshot alone, against the snapshot torch took at that event;
//! - who holds what, against the lines that made each kept tensor;
//! - what each private pool is, against the handles torch returned for it, and a
//!   MemPool's reserved bytes against its own pool.snapshot().

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::Value;
use torchcli::mem::history;
use torchcli::mem::snapshot::{Device, PoolKind, State};
use torchcli::mem::timeline::{self, Mode};

fn path(f: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mem").join(f)
}

fn fixtures() -> Vec<(String, torchcli::mem::Snapshot, Value)> {
    let mut out = vec![];
    for e in std::fs::read_dir(path("")).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(stem) = name.strip_prefix("w-").and_then(|n| n.strip_suffix(".pickle")) {
            let w: Value = serde_json::from_slice(&std::fs::read(path(&format!("w-{stem}.witness.json"))).unwrap()).unwrap();
            out.push((stem.to_owned(), torchcli::mem::load(&p).unwrap(), w));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(out.len() >= 8, "witness fixtures missing: run scripts/mem_make_fixtures.py");
    out
}

fn stat(w: &Value, k: &str) -> i64 {
    w[k].as_i64().unwrap_or_else(|| panic!("{k} not in the witness"))
}

fn dev0(s: &torchcli::mem::Snapshot) -> &Device {
    s.devices.iter().find(|d| d.id == 0).unwrap()
}

#[test]
fn the_end_state_is_torchs_memory_stats() {
    for (name, s, w) in fixtures() {
        let st = &dev0(&s).stats;
        let t = &w["stats"];
        assert_eq!(st.reserved, stat(t, "reserved_bytes.all.current"), "{name}: reserved");
        assert_eq!(st.active, stat(t, "active_bytes.all.current"), "{name}: active (allocated, with pending frees)");
        assert_eq!(st.allocated, stat(t, "allocated_bytes.all.current"), "{name}: allocated");
        assert_eq!(st.requested, stat(t, "requested_bytes.all.current"), "{name}: requested");
        assert_eq!(st.active_blocks, stat(t, "active.all.current"), "{name}: live blocks");
        // torch counts an expandable segment's mappings, not its address ranges.
        if st.expandable_segments == 0 {
            assert_eq!(st.segment_count, stat(t, "segment.all.current"), "{name}: segments");
            assert_eq!(st.large_segments, stat(t, "segment.large_pool.current"), "{name}: large segments");
            assert_eq!(st.small_segments, stat(t, "segment.small_pool.current"), "{name}: small segments");
        }
        assert_eq!(dev0(&s).timeline.ooms.len() as i64, stat(t, "num_ooms"), "{name}: OOMs");
    }
}

#[test]
fn the_peaks_are_torchs_peaks() {
    for (name, s, w) in fixtures() {
        if w.get("wrapped").is_some() {
            continue; // the trace does not reach back to the start
        }
        let d = dev0(&s);
        let segs: Vec<usize> = (0..d.segments.len()).collect();
        let t = &w["stats"];
        let blocks = timeline::build(d, &d.timeline.events, &segs, Mode::Blocks);
        let reserved = timeline::build(d, &d.timeline.events, &segs, Mode::Segments);
        // A trace event's size is what was asked for, so the timeline's tensors
        // add up to requested bytes, not to the rounded blocks.
        assert_eq!(blocks.peak, stat(t, "requested_bytes.all.peak"), "{name}: peak of live tensors");
        assert_eq!(d.timeline.peak_allocated, stat(t, "requested_bytes.all.peak"), "{name}: peak allocated");
        assert_eq!(reserved.peak, stat(t, "reserved_bytes.all.peak"), "{name}: peak reserved (segments over the trace)");
    }
}

/// The trace's "peak reserved" counts segment_alloc and segment_free, as memory
/// viz's does. Expandable segments are mapped (segment_map), so for them it
/// says nothing; the segment timeline, which counts maps too, is right.
#[test]
fn the_trace_peak_reserved_is_torchs_except_for_expandable_segments() {
    for (name, s, w) in fixtures() {
        let d = dev0(&s);
        if w.get("wrapped").is_some() {
            continue;
        }
        let want = stat(&w["stats"], "reserved_bytes.all.peak");
        if d.stats.expandable_segments > 0 {
            assert_ne!(d.timeline.peak_reserved, want, "{name}: expected the known gap for expandable segments");
        } else {
            assert_eq!(d.timeline.peak_reserved, want, "{name}: peak reserved");
        }
    }
}

#[test]
fn the_state_at_an_event_is_the_snapshot_torch_took_then() {
    let (mut checked, mut pending) = (0, 0);
    for (name, s, w) in fixtures() {
        let d = dev0(&s);
        let segs: Vec<usize> = (0..d.segments.len()).collect();
        let ev = &d.timeline.events;
        let h = history::build(d, ev, &segs);
        assert_eq!(h.inconsistent, 0, "{name}: events that do not reconcile");
        let blocks = timeline::build(d, ev, &segs, Mode::Blocks);
        let reserved = timeline::build(d, ev, &segs, Mode::Segments);
        for c in w["checkpoints"].as_array().unwrap() {
            let k = c["k"].as_i64().unwrap();
            // The snapshot torch took then held k events, and the next one in
            // the final trace is the "snapshot" event it left.
            let t = k - 1;
            assert_eq!(s.act_name(d.events[k as usize].action), "snapshot", "{name}: event {k}");
            let l = history::layout_at(d, &h, t);
            let st = &c["stats"];
            assert_eq!(l.stats.reserved, stat(st, "reserved_bytes.all.current"), "{name} at {t}: reserved");
            assert_eq!(l.stats.allocated, stat(st, "requested_bytes.all.current"), "{name} at {t}: requested");
            assert_eq!(l.stats.live_blocks, stat(st, "active.all.current"), "{name} at {t}: live blocks");
            assert_eq!(blocks.totals[t as usize], stat(st, "requested_bytes.all.current"), "{name} at {t}: timeline of tensors");
            assert_eq!(reserved.totals[t as usize], stat(st, "reserved_bytes.all.current"), "{name} at {t}: timeline of segments");

            // Segments: torch lists an expandable segment's mapped ranges as it
            // holds them; merged the same way, they must be the same ranges.
            let want: BTreeSet<(i64, i64, bool)> = c["segments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x[0].as_i64().unwrap(), x[1].as_i64().unwrap(), x[3].as_bool().unwrap()))
                .collect();
            let got: BTreeSet<(i64, i64, bool)> = l.segments.iter().map(|g| (g.address, g.total_size, g.is_expandable)).collect();
            assert_eq!(got, want, "{name} at {t}: segments");
            for (g, x) in l.segments.iter().zip(c["segments"].as_array().unwrap()) {
                let pool = (x[2][0].as_i64().unwrap(), x[2][1].as_i64().unwrap());
                assert_eq!((g.pool.0, g.pool.1), pool, "{name} at {t}: pool of segment {:#x}", g.address);
            }

            // Live blocks: address, requested size and state exactly; the
            // footprint exactly where the snapshot gave it, and otherwise
            // estimated from the request, which must not be below it.
            let want: Vec<(i64, i64, i64, String)> = c["blocks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x[0].as_i64().unwrap(), x[1].as_i64().unwrap(), x[2].as_i64().unwrap(), x[3].as_str().unwrap().to_owned()))
                .collect();
            let mut got = vec![];
            for g in &l.segments {
                for b in g.blocks.iter().filter(|b| b.active) {
                    let state = if b.state == State::PendingFree { "active_pending_free" } else { "active_allocated" };
                    got.push((b.address, b.size, b.requested, state.to_owned(), b.size_exact));
                }
            }
            got.sort();
            pending += want.iter().filter(|x| x.3 == "active_pending_free").count();
            assert_eq!(got.len(), want.len(), "{name} at {t}: live blocks");
            for (g, x) in got.iter().zip(&want) {
                assert_eq!((g.0, g.2, &g.3), (x.0, x.2, &x.3), "{name} at {t}: block");
                if g.4 {
                    assert_eq!(g.1, x.1, "{name} at {t}: size of block {:#x}", g.0);
                } else {
                    assert!(g.1 >= g.2, "{name} at {t}: an estimated footprint below the request");
                }
            }
            checked += 1;
        }
    }
    assert!(checked >= 15, "only {checked} checkpoints");
    assert!(pending > 0, "no checkpoint had a block waiting on another stream: the pending state is unchecked");
}

#[test]
fn who_holds_what_is_the_line_that_made_it() {
    let mut checked = 0;
    for (name, s, w) in fixtures() {
        let d = dev0(&s);
        for (key, v) in w["lines"].as_object().unwrap() {
            let g = d.blame.iter().find(|g| &g.key == key).unwrap_or_else(|| panic!("{name}: no row for {key}"));
            assert_eq!(g.requested, v[0].as_i64().unwrap(), "{name}: bytes from {key}");
            assert_eq!(g.count, v[1].as_i64().unwrap(), "{name}: tensors from {key}");
            checked += 1;
        }
    }
    assert!(checked >= 6, "only {checked} lines");
}

#[test]
fn pools_are_what_torch_made_them() {
    let mut checked = 0;
    for (name, s, w) in fixtures() {
        let d = dev0(&s);
        for (key, kind) in w["pools"].as_object().unwrap() {
            let p = d.pools.iter().find(|p| p.key.to_string() == *key).unwrap_or_else(|| panic!("{name}: no pool {key}"));
            let want = match kind.as_str().unwrap() {
                "graph" => PoolKind::Graph,
                "mempool" => PoolKind::MemPool,
                k => panic!("{k}"),
            };
            assert_eq!(p.kind, want, "{name}: pool {key} ({})", p.evidence);
            checked += 1;
        }
        for (key, bytes) in w["pool_reserved"].as_object().unwrap() {
            let p = d.pools.iter().find(|p| p.key.to_string() == *key).unwrap();
            assert_eq!(p.stats.reserved, bytes.as_i64().unwrap(), "{name}: reserved in pool {key}");
        }
    }
    assert!(checked >= 4, "only {checked} pools");
}

#[test]
fn a_wrapped_trace_is_said_to_be_one() {
    let (_, s, _) = fixtures().into_iter().find(|f| f.0 == "wrapped").unwrap();
    let d = dev0(&s);
    assert!(d.timeline.truncated, "the ring buffer wrapped");
    // What was alive before it began is rebuilt, so the end of the stack is still the snapshot.
    let segs: Vec<usize> = (0..d.segments.len()).collect();
    let m = timeline::build(d, &d.timeline.events, &segs, Mode::Blocks);
    assert_eq!(m.totals[m.n - 1], d.stats.requested);
}
