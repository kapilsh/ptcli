//! The model, line by line, for checking against memory viz
//! (`scripts/mem_dump.mjs` prints the same from the web viewer's own code, and
//! `scripts/mem_parity.py` compares the two). Every line is one JSON value.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::mem::analysis::View;
use crate::mem::frames;
use crate::mem::history::{self, Tile};
use crate::mem::snapshot::{Device, Snapshot, State, Stats, Timeline};
use crate::mem::structure::{self, NodeKind};
use crate::mem::timeline::{self, Mode, Model, Src};

pub fn dump(s: &Snapshot) -> Vec<String> {
    let mut out = vec![];
    let mut line = |v: Value| out.push(v.to_string());
    line(json!({"devices": s.devices.iter().map(|d| d.id).collect::<Vec<_>>(), "has_any_trace": s.has_any_trace}));
    for d in &s.devices {
        let mut views = vec![View { d, pool: None }];
        views.extend(d.pools.iter().map(|p| View { d, pool: Some(p) }));
        for v in views {
            let id = json!([d.id, v.pool.map(|p| p.key.to_string())]);
            line(json!({"view": id, "stats": stats(v.stats())}));
            line(json!({"view": id, "timeline": tl(v.timeline())}));
            line(json!({"view": id, "blame": v.blame().iter().map(|g| json!({
                "key": g.key, "label": g.label, "bytes": g.bytes, "requested": g.requested, "count": g.count, "largest": g.largest,
                "metadata": g.metadata.iter().map(|(m, n)| json!([s.s(*m), n])).collect::<Vec<_>>(),
                "stack": frames::display(&s.stack(g.stack)).iter().map(|f| frames::label(Some(f))).collect::<Vec<_>>(),
            })).collect::<Vec<_>>()}));
            if let Some(p) = v.pool {
                line(json!({"view": id, "pool": {
                    "kind": p.kind.name(), "label": p.label, "kind_label": p.kind_label, "name": p.name, "origin": p.origin,
                    "evidence": p.evidence, "metadata": p.metadata.iter().map(|(t, n)| json!([t, n])).collect::<Vec<_>>(),
                    "exact_trace": p.exact_trace, "attribution_note": p.attribution_note,
                }}));
            }
            let segs = v.segs();
            for &k in &segs {
                let g = &d.segments[k];
                line(json!({"view": id, "segment": [
                    g.address, g.total_size, g.allocated_size, g.active_size, g.requested_size, g.stream, g.stream_name, g.kind,
                    g.pool.to_string(), g.is_expandable, g.unaccounted, g.alloc_index, s.s(g.meta), g.alloc_event,
                    g.blocks.iter().map(|b| json!([b.address, b.size, b.requested, state(s, b.state), s.s(b.meta),
                        b.annotations.iter().map(|(t, st)| json!([s.s(*t), frames::label(s.blame_frame(*st))])).collect::<Vec<_>>(),
                        b.alloc_event])).collect::<Vec<_>>(),
                ]}));
            }
            let tlv = v.timeline();
            if tlv.has_trace {
                let ev = &tlv.events;
                let mb = timeline::build(d, ev, &segs, Mode::Blocks);
                let ms = timeline::build(d, ev, &segs, Mode::Segments);
                for m in [&mb, &ms] {
                    line(json!({"view": id, "model": model(d, m)}));
                }
                let n = mb.n as f64;
                let y = (mb.peak.max(ms.peak).max(1)) as f64 * 1.05;
                let z0 = (n * 0.3).floor();
                for (x0, x1, w, h) in [(0.0, n, 97, 31), (z0, z0 + (n * 0.1).max(16.0), 61, 23)] {
                    let r = timeline::rasterize(&mb, x0, x1, w, h, y, Some(&ms.totals));
                    line(json!({"view": id, "raster": [x0, x1, w, h, r.ids, r.sample, r.stack_top, r.overlay_max]}));
                }
                for q in queries(s, d, &mb, v) {
                    let r = timeline::search(s, d, &mb, &q);
                    line(json!({"view": id, "search": [q, r.map(|r| json!([r.count, r.bytes, r.order]))]}));
                }
                for slot in [0, mb.count.saturating_sub(1), mb.count / 2] {
                    if slot < mb.count {
                        let b = timeline::describe(d, ev, &mb, slot);
                        let fs = s.stack(b.stack);
                        line(
                            json!({"view": id, "describe": [slot, b.size, b.address, b.stream, b.start, b.end, b.alive, b.start_us, b.end_us,
                            b.from, s.s(b.meta), fs.len(), frames::label(frames::blame(&fs)), b.prov.region(s), b.prov.tag(s),
                            s.fwd[b.prov.forward as usize].len(), b.segment.map(|k| d.segments[k].address)]}),
                        );
                    }
                }
                let h = history::build(d, ev, &segs);
                line(json!({"view": id, "history": [h.inconsistent, h.blocks.count, h.pieces.count]}));
                for t in steps(h.n) {
                    let l = history::layout_at(d, &h, t);
                    let st = &l.stats;
                    line(
                        json!({"view": id, "layout": [t, [st.reserved, st.allocated, st.free_bytes, st.largest_free, st.free_blocks, st.live_blocks, st.segments], l.orphans,
                        l.segments.iter().map(|g| json!([g.address, g.total_size, g.allocated_size, g.active_size, g.requested_size, g.stream, g.kind,
                            g.pool.to_string(), g.is_expandable, s.s(g.meta), g.made_at, g.alloc_event, frames::label(s.blame_frame(g.stack)),
                            g.blocks.iter().map(|b| tile(s, b)).collect::<Vec<_>>()])).collect::<Vec<_>>()]}),
                    );
                }
            }
            let g = structure::build(s, d, v.pool);
            line(json!({"view": id, "structure": {
                "nodes": g.nodes.iter().map(|n| json!([n.id, n.col, kind(n.kind), if n.kind == NodeKind::Segment { None } else { Some(&n.label) }, n.sub, n.live, n.free, n.value, n.segments.len()])).collect::<Vec<_>>(),
                "links": g.links.iter().map(|l| json!([format!("{}>{}", l.source, l.target), l.live, l.free])).collect::<Vec<_>>(),
            }}));
        }
    }
    out
}

fn stats(s: &Stats) -> Value {
    json!({
        "reserved": s.reserved, "allocated": s.allocated, "active": s.active, "requested": s.requested,
        "internal_waste": s.internal_waste, "external_free": s.external_free, "free_bytes": s.free_bytes,
        "largest_free_block": s.largest_free_block, "free_blocks": s.free_blocks, "active_blocks": s.active_blocks,
        "segment_count": s.segment_count, "small_segments": s.small_segments, "large_segments": s.large_segments,
        "expandable_segments": s.expandable_segments, "fragmentation": s.fragmentation, "utilisation": s.utilisation,
        "free_sizes": s.free_sizes,
    })
}

fn tl(t: &Timeline) -> Value {
    json!({
        "has_trace": t.has_trace, "n": t.events.len(),
        "ooms": t.ooms.iter().map(|o| json!([o.index, o.size, o.device_free, o.time_us])).collect::<Vec<_>>(),
        "truncated": t.truncated,
        "peak_allocated": if t.has_trace { json!(t.peak_allocated) } else { Value::Null },
        "peak_reserved": if t.has_trace { json!(t.peak_reserved) } else { Value::Null },
        "duration_us": if t.has_trace { json!(t.duration_us) } else { Value::Null },
        "counts": t.counts.iter().map(|(k, n)| json!([k, n])).collect::<Vec<_>>(),
    })
}

fn state(s: &Snapshot, st: State) -> String {
    match st {
        State::Allocated => "active_allocated".into(),
        State::PendingFree => "active_pending_free".into(),
        State::Inactive => "inactive".into(),
        State::Other(x) => s.s(x).into(),
    }
}

fn kind(k: NodeKind) -> &'static str {
    match k {
        NodeKind::Device => "device",
        NodeKind::Pool => "pool",
        NodeKind::FreeList => "freelist",
        NodeKind::Segment => "segment",
        NodeKind::SegRest => "segrest",
        NodeKind::Source => "source",
        NodeKind::Free => "free",
    }
}

fn model(d: &Device, m: &Model) -> Value {
    json!({
        "mode": if m.mode == Mode::Blocks { "blocks" } else { "segments" },
        "count": m.count, "base": m.base, "peak": m.peak, "totals": m.totals,
        "slots": (0..m.count).map(|k| json!([m.start[k], m.end[k], m.size[k], match m.src[k] {
            Src::Event(e) => json!(["event", e]),
            Src::Block(sg, b) => json!(["block", d.segments[sg as usize].address, b]),
            Src::Segment(sg) => json!(["segment", d.segments[sg as usize].address]),
        }])).collect::<Vec<_>>(),
    })
}

fn tile(s: &Snapshot, b: &Tile) -> Value {
    if !b.active {
        return json!([b.address, b.size, null, 0, "inactive", null, null, null, "", null]);
    }
    json!([b.address, b.size, b.size_exact, b.requested, state(s, b.state), b.start, b.end, b.frames_from_free, s.s(b.meta), b.alloc_event])
}

/// Events to look at the allocator's state after: before the first, about fifty
/// along the way, and the snapshot.
pub fn steps(n: usize) -> Vec<i64> {
    let mut t: Vec<i64> = vec![-1];
    let step = (n / 50).max(1);
    let mut i = 0;
    while i < n {
        t.push(i as i64);
        i += step;
    }
    t.push(n as i64 - 1);
    t
}

/// Search queries that exercise both kinds: an address, one inside a block, a
/// file, a function and metadata.
fn queries(s: &Snapshot, d: &Device, m: &Model, v: View) -> Vec<String> {
    let mut q = vec!["py".to_string(), "backward".into(), "pool".into()];
    if m.count > 0 {
        let mid = m.count / 2;
        if let Some(a) = m.address(d, mid) {
            q.push(format!("0x{a:x}"));
            q.push(format!("0x{:x}", a + m.size[mid] / 2));
            q.push(format!("{:x}", a)[..8.min(format!("{a:x}").len())].to_owned());
        }
    }
    if let Some(g) = v.blame().first()
        && let Some(f) = g.frame
    {
        let f = &s.frames[f as usize];
        if let Some(n) = f.name.as_deref().filter(|x| !x.is_empty()) {
            q.push(n.to_uppercase());
        }
        if let Some(file) = f.filename.as_deref().filter(|x| !x.is_empty()) {
            q.push(file.rsplit('/').next().unwrap_or(file).to_owned());
        }
    }
    let mut seen = HashMap::new();
    q.retain(|x| seen.insert(x.clone(), ()).is_none());
    q
}
