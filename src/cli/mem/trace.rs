//! timeline, history, events, search, show: the snapshot read over its trace.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Value, json};
use torchcli::mem::Snapshot;
use torchcli::mem::analysis::{self, View};
use torchcli::mem::format::{addr, bytes, count, duration, parse_bytes};
use torchcli::mem::history::{self, History, Layout, Tile};
use torchcli::mem::snapshot::{Act, Event, Segment, State};
use torchcli::mem::timeline::{self, Model, Prov, Src};

use super::report::{dev_event, models, segment_rows, stack_text};
use super::{Out, Scope, act_label, arg, ev_id, header, parse_event, scope_args, view_json};
use crate::cli::ui::{BLUE, CYAN, Cell, DIM, GREEN, MAGENTA, RED, Table, YELLOW, left, right};

/// A view's timeline position for a device event, if the event is in it.
fn pos_of(v: View, dev: u32) -> Option<usize> {
    v.timeline().events.binary_search(&dev).ok()
}

/// `--at`: an event (#N or N, a device event), or peak, oom, end. Returns a
/// position in the view's timeline, and how to say what it is.
fn resolve_at(v: View, spec: Option<&str>, m: &(Model, Model), default: &str) -> Result<(usize, String)> {
    let tl = v.timeline();
    let n = tl.events.len();
    let spec = spec.unwrap_or(default).trim().to_lowercase();
    match spec.as_str() {
        "peak" => {
            let p = m.0.peak_at().unwrap_or(n - 1);
            Ok((p, format!("the peak of live tensors, {}", ev_id(dev_event(v, p)))))
        }
        "oom" => match tl.ooms.last() {
            Some(o) => Ok((o.index, format!("the last OOM, {}", ev_id(o.event)))),
            None => bail!("there is no OOM in this trace"),
        },
        "end" | "snapshot" => Ok((n - 1, "the snapshot".into())),
        s => {
            let Some(e) = parse_event(s) else { bail!("--at wants an event (#123), peak, oom or end, not '{s}'") };
            if e < 0 || e as usize >= v.d.events.len() {
                bail!(
                    "there is no event #{e}: the trace has {} (#0 to #{})",
                    count(v.d.events.len() as i64),
                    v.d.events.len().saturating_sub(1)
                );
            }
            match pos_of(v, e as u32) {
                Some(p) => Ok((p, ev_id(e as u32))),
                None => {
                    // Not in this pool: the last of the pool's events before it.
                    let p = tl.events.partition_point(|&x| x < e as u32);
                    if p == 0 {
                        bail!("#{e} comes before this pool's first event ({})", ev_id(tl.events[0]));
                    }
                    Ok((p - 1, format!("{} (the pool's last event before #{e})", ev_id(tl.events[p - 1]))))
                }
            }
        }
    }
}

// ---- timeline ---------------------------------------------------------------------------

pub fn timeline(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, at: Option<&str>, top: usize) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let tl = v.timeline();
    let Some(m) = models(v) else {
        if out.json {
            return out.print_json(&json!({"view": view_json(v), "trace": null}));
        }
        println!("{}", header(out, path, s, Some(v)));
        println!(
            "\n{}",
            ui.wrap(
                "This snapshot has no trace, so there is only its end state (torchcli mem segments, torchcli mem allocations). To see memory over time, record history before the run:",
                0
            )
        );
        println!(
            "\n  torch.cuda.memory._record_memory_history(max_entries=100_000)\n  ...\n  torch.cuda.memory._dump_snapshot(\"snap.pickle\")"
        );
        return Ok(());
    };
    let (b, g) = &m;
    let n = b.n;
    let (t, what) = resolve_at(v, at, &m, "peak")?;
    // What was alive then, by source.
    let live = b.live_at(t as i64);
    let mut by: Vec<(String, String, i64, i64, u32)> = vec![];
    let mut at_key: HashMap<String, usize> = HashMap::new();
    for &slot in &live {
        let st = b.stack(v.d, slot);
        let key = s.source_key(st);
        let k = *at_key.entry(key.clone()).or_insert_with(|| {
            by.push((key, s.source_label(st), 0, 0, st));
            by.len() - 1
        });
        by[k].2 += b.size[slot];
        by[k].3 += 1;
    }
    by.sort_by(|x, y| y.2.cmp(&x.2));
    let live_total: i64 = by.iter().map(|x| x.2).sum();
    let before_trace = live.iter().filter(|&&sl| b.start[sl] < 0).map(|&sl| b.size[sl]).sum::<i64>();

    // The series, in a few stretches, for reading without a picture.
    let buckets = 24.min(n);
    let stretch: Vec<(usize, usize, i64, i64)> = (0..buckets)
        .map(|k| {
            let (lo, hi) = (k * n / buckets, ((k + 1) * n / buckets).max(k * n / buckets + 1));
            (lo, hi, timeline::range_max(&b.totals, lo as i64, hi as i64), timeline::range_max(&g.totals, lo as i64, hi as i64))
        })
        .collect();
    let t0 = tl.events.iter().find_map(|&k| v.d.events[k as usize].time_us);
    let since = |pos: usize| -> Option<f64> {
        let e = &v.d.events[tl.events[pos] as usize];
        Some((e.time_us? - t0?) as f64)
    };

    if out.json {
        return out.print_json(&json!({
            "view": view_json(v), "events": n, "duration_us": tl.duration_us, "truncated": tl.truncated,
            "peak_live_requested": b.peak, "peak_live_event": b.peak_at().map(|p| dev_event(v, p)),
            "peak_reserved": g.peak, "peak_reserved_event": g.peak_at().map(|p| dev_event(v, p)),
            "ooms": tl.ooms.iter().map(|o| json!({"event": o.event, "size": o.size, "device_free": o.device_free, "source": s.source_label(o.stack)})).collect::<Vec<_>>(),
            "series": stretch.iter().map(|(lo, hi, a, r)| json!({"from_event": dev_event(v, *lo), "to_event": dev_event(v, hi - 1), "live_max": a, "reserved_max": r})).collect::<Vec<_>>(),
            "at": {"event": dev_event(v, t), "what": what, "live": b.totals[t], "reserved": g.totals[t], "made_before_trace": before_trace,
                "by_source": by.iter().take(top).map(|x| json!({"source": x.1, "key": x.0, "bytes": x.2, "allocations": x.3})).collect::<Vec<_>>()},
        }));
    }

    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    let note = format!(
        "{} events{}",
        count(n as i64),
        if tl.duration_us > 0 { format!(" over {}", duration(tl.duration_us as f64)) } else { String::new() }
    );
    writeln!(o, "{}", ui.heading("Memory over the trace", &note))?;
    if let Some(p) = v.pool {
        let how = if p.exact_trace {
            "by the pool id each trace event carries"
        } else {
            "placed by address in a segment that still exists at the snapshot, after it was made"
        };
        writeln!(
            o,
            "{}",
            ui.dim(
                &ui.wrap(
                    &format!("Only the events that landed in this pool, {how}. {}", p.attribution_note.clone().unwrap_or_default()),
                    2
                )
            )
        )?;
    }
    if ui.tty {
        let w = ui.width.min(130).saturating_sub(14).max(20);
        let h = 8usize;
        let y = (g.peak.max(b.peak).max(1)) as f64;
        let cols = |m: &Model| -> Vec<f64> {
            (0..w).map(|c| timeline::range_max(&m.totals, (c * n / w) as i64, ((c + 1) * n / w).max(c * n / w + 1) as i64) as f64).collect()
        };
        let (cb, cg) = (cols(b), cols(g));
        for row in (0..h).rev() {
            let mut line = String::new();
            for c in 0..w {
                let (lo, hi) = (row as f64 / h as f64 * y, (row + 1) as f64 / h as f64 * y);
                let f = |x: f64| ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
                let a = f(cb[c]);
                let r_in = cg[c] >= lo && cg[c] < hi;
                if a > 0.0 {
                    const L: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
                    line.push_str(&ui.paint(GREEN, &L[(a * 8.0).round() as usize].to_string()));
                } else if r_in {
                    line.push_str(&ui.paint(BLUE, "─"));
                } else {
                    line.push(' ');
                }
            }
            let label = if row == h - 1 { format!("{:>9}", torchcli::mem::format::bytes(y as i64)) } else { " ".repeat(9) };
            writeln!(o, "  {} {}", ui.dim(&label), line)?;
        }
        let mut axis = vec![' '; w];
        for oo in &tl.ooms {
            let c = (oo.index * w / n).min(w - 1);
            axis[c] = '▲';
        }
        let tc = (t * w / n).min(w - 1);
        axis[tc] = '↑';
        let axis: String = axis.into_iter().collect();
        writeln!(o, "  {} {}", " ".repeat(9), ui.paint(RED, &axis))?;
        writeln!(o, "  {} {}", " ".repeat(9), ui.dim(&format!("█ live tensors  ─ reserved  ▲ OOM  ↑ {what}")))?;
    } else {
        let mut tb = Table::new(vec![left("events"), right("live, at most"), right("reserved, at most")]);
        for (lo, hi, a, r) in &stretch {
            tb.row(vec![
                format!("{}..{}", ev_id(dev_event(v, *lo)), ev_id(dev_event(v, hi - 1))).into(),
                bytes(*a).into(),
                bytes(*r).into(),
            ]);
        }
        o.push_str(&tb.render(ui, 2));
    }
    let where_ = |mm: &Model| {
        mm.peak_at().map_or(String::new(), |p| {
            format!(" at {}{}", ev_id(dev_event(v, p)), since(p).map_or(String::new(), |us| format!(", {} in", duration(us))))
        })
    };
    writeln!(o, "  peak live tensors {}{}", ui.bold(&bytes(b.peak)), ui.dim(&where_(b)))?;
    writeln!(o, "  peak reserved     {}{}", ui.bold(&bytes(g.peak)), ui.dim(&where_(g)))?;
    writeln!(
        o,
        "  {}",
        ui.dim("Live tensors are what they asked for (the trace records requested sizes); reserved is every segment held.")
    )?;
    if tl.truncated {
        writeln!(
            o,
            "{}",
            ui.paint(
                YELLOW,
                &ui.wrap(
                    "The trace is a ring buffer and it wrapped, so it begins mid-run. What was made before it began is rebuilt from the frees it saw and the blocks alive at the snapshot, and sits at the bottom of the stack.",
                    2
                )
            )
        )?;
    }
    if !tl.ooms.is_empty() {
        writeln!(o)?;
        writeln!(o, "{}", ui.heading("Out of memory", &format!("{} in the trace", tl.ooms.len())))?;
        let mut tb = Table::new(vec![left("event"), right("asked for"), right("device free"), left("from")]);
        for oo in &tl.ooms {
            tb.row(vec![
                Cell(ev_id(oo.event), RED),
                bytes(oo.size).into(),
                Cell(oo.device_free.map_or("—".into(), bytes), DIM),
                s.source_label(oo.stack).into(),
            ]);
        }
        o.push_str(&tb.render(ui, 2));
        writeln!(o, "  {}", ui.dim(&format!("→ torchcli mem history {}{} --at oom", arg(path), scope_args(v, s))))?;
    }
    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.heading(
            &format!("Alive after {what}"),
            &format!("{} in {} allocations, {} reserved", bytes(b.totals[t]), count(live.len() as i64), bytes(g.totals[t]))
        )
    )?;
    let mut tb = Table::new(vec![right("bytes"), right("share"), right("allocations"), left("source")]);
    for x in by.iter().take(top) {
        tb.row(vec![
            bytes(x.2).into(),
            Cell(torchcli::mem::format::pct(if live_total > 0 { x.2 as f64 / live_total as f64 } else { 0.0 }), DIM),
            Cell(count(x.3), DIM),
            x.1.clone().into(),
        ]);
    }
    o.push_str(&tb.render(ui, 2));
    if by.len() > top {
        writeln!(o, "  {}", ui.dim(&format!("… {} more sources (--top {})", count((by.len() - top) as i64), by.len())))?;
    }
    if before_trace > 0 {
        writeln!(o, "  {}", ui.dim(&format!("{} of it was made before the trace began", bytes(before_trace))))?;
    }
    writeln!(o, "  {}", ui.dim(&format!("→ torchcli mem history {}{} --at {}", arg(path), scope_args(v, s), dev_event(v, t))))?;
    print!("{o}");
    Ok(())
}

// ---- history ---------------------------------------------------------------------------

/// The trace's layout as Segments, so the segment rows print it as they print the snapshot.
fn as_segments(v: View, l: &Layout) -> Vec<Segment> {
    let names: HashMap<i64, String> = v.d.segments.iter().map(|g| (g.stream, g.stream_name.clone())).collect();
    l.segments
        .iter()
        .map(|g| Segment {
            device: v.d.id,
            address: g.address,
            total_size: g.total_size,
            allocated_size: g.allocated_size,
            active_size: g.active_size,
            requested_size: g.requested_size,
            stream: g.stream,
            stream_name: names.get(&g.stream).cloned().unwrap_or_else(|| format!("stream {}", addr(g.stream))),
            kind: g.kind.clone(),
            pool: g.pool,
            is_expandable: g.is_expandable,
            stack: g.stack,
            forward: 0,
            blocks: g
                .blocks
                .iter()
                .map(|b| torchcli::mem::snapshot::Block {
                    index: b.index,
                    address: b.address,
                    offset: b.offset,
                    size: b.size,
                    requested: b.requested,
                    state: b.state,
                    active: b.active,
                    stack: b.stack,
                    forward: b.forward,
                    meta: b.meta,
                    annotations: b.annotations.clone(),
                    alloc_event: b.alloc_event,
                })
                .collect(),
            unaccounted: 0,
            alloc_index: -1,
            meta: g.meta,
            alloc_event: g.alloc_event,
        })
        .collect()
}

/// What an event is, in a few lines.
fn event_card(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, k: u32, l: Option<&Layout>) -> String {
    let e = &v.d.events[k as usize];
    let mut o = String::new();
    let t0 = v.timeline().events.iter().find_map(|&x| v.d.events[x as usize].time_us);
    let mut bits = vec![ui.bold(&ev_id(k)), ui.paint(if e.action == Act::Oom { RED } else { CYAN }, &act_label(s, e.action))];
    if let Some(sz) = e.size {
        bits.push(ui.bold(&bytes(sz)));
    }
    if e.action != Act::Oom
        && let Some(a) = e.addr
    {
        bits.push(addr(a));
    }
    if let Some(st) = e.stream.filter(|&x| x != 0) {
        bits.push(v.d.segments.iter().find(|g| g.stream == st).map_or(format!("stream {}", addr(st)), |g| g.stream_name.clone()));
    }
    if let (Some(t), Some(t0)) = (e.time_us, t0) {
        bits.push(ui.dim(&format!("at {}", duration((t - t0) as f64))));
    }
    if e.meta != 0 {
        bits.push(ui.paint(CYAN, &format!("[{}]", crate::cli::ui::clip(ui, s.s(e.meta), 60))));
    }
    let _ = writeln!(o, "  {}", bits.join(" · "));
    if e.action == Act::Oom
        && let Some(l) = l
    {
        let _ = writeln!(o, "{}", ui.wrap(&analysis::oom_reason(e.size0(), e.device_free, &l.stats), 2));
    }
    if e.stack != 0 {
        let _ = writeln!(o, "  at {}", ui.bold(&s.source_label(e.stack)));
    }
    o.push_str(&prov_text(ui, s, &timeline::provenance_event(v.d, k), e.stack));
    o
}

fn prov_text(ui: &crate::cli::ui::Ui, s: &Snapshot, p: &Prov, stack: u32) -> String {
    let mut o = String::new();
    let region = p.region(s);
    if !region.is_empty() {
        let _ = writeln!(o, "  compiled region {}", ui.paint(MAGENTA, region));
    }
    let fx = torchcli::mem::frames::fx_label(torchcli::mem::frames::fx_frame(&s.stack(stack)));
    if !fx.is_empty() {
        let _ = writeln!(o, "  FX {}", ui.paint(MAGENTA, &fx));
    }
    let tag = p.tag(s);
    if !tag.is_empty() {
        let _ = writeln!(o, "  allocator tag {}", ui.dim(tag));
    }
    o
}

fn forward_text(ui: &crate::cli::ui::Ui, s: &Snapshot, fwd: u32) -> String {
    let lines = &s.fwd[fwd as usize];
    if lines.is_empty() {
        return String::new();
    }
    let mut o = String::new();
    let _ = writeln!(o, "  {}", ui.dim("forward-pass stack, where this tensor was created:"));
    for l in lines.concat().trim_end().lines() {
        let _ = writeln!(o, "    {l}");
    }
    o
}

fn layout_json(s: &Snapshot, l: &Layout) -> Value {
    json!({
        "reserved": l.stats.reserved, "live_requested": l.stats.allocated, "free": l.stats.free_bytes,
        "largest_free_block": l.stats.largest_free, "free_blocks": l.stats.free_blocks, "live_blocks": l.stats.live_blocks,
        "segments": l.segments.iter().map(|g| json!({
            "address": addr(g.address), "size": g.total_size, "type": g.kind, "pool": g.pool.to_string(), "expandable": g.is_expandable,
            "live": g.active_size, "requested": g.requested_size, "made_at": g.made_at,
            "blocks": g.blocks.iter().filter(|b| b.active).map(|b| tile_json(s, b)).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

fn tile_json(s: &Snapshot, b: &Tile) -> Value {
    json!({
        "address": addr(b.address), "size": b.size, "size_exact": b.size_exact, "requested": b.requested,
        "state": if b.state == State::PendingFree { "pending_free" } else { "allocated" },
        "source": s.source_label(b.stack), "metadata": s.s(b.meta),
    })
}

fn event_json(s: &Snapshot, v: View, k: u32) -> Value {
    let e = &v.d.events[k as usize];
    let p = timeline::provenance_event(v.d, k);
    json!({
        "event": k, "action": s.act_name(e.action), "size": e.size, "address": e.addr.map(addr), "stream": e.stream,
        "time_us": e.time_us, "pool": e.pool.map(|p| p.to_string()), "device_free": e.device_free,
        "metadata": s.s(e.meta), "source": if e.stack != 0 { json!(s.source_label(e.stack)) } else { Value::Null },
        "compiled_region": p.region(s), "allocator_tag": p.tag(s),
    })
}

pub fn history(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, at: Option<&str>, show_blocks: bool, limit: usize) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let Some(m) = models(v) else {
        bail!(
            "{}",
            if v.pool.is_some() {
                "no recorded event landed in this pool, so there is no history: only its end state (torchcli mem segments)"
            } else {
                "this snapshot has no trace, so there is only its end state (torchcli mem segments). Record history before the run to step through how the allocator got there."
            }
        )
    };
    let tl = v.timeline();
    let default = if tl.ooms.is_empty() { "end" } else { "oom" };
    let (t, what) = resolve_at(v, at, &m, default)?;
    let segs = v.segs();
    let h: History = history::build(v.d, &tl.events, &segs);
    let l = history::layout_at(v.d, &h, t as i64);
    let k = dev_event(v, t);
    let e = &v.d.events[k as usize];
    let mark = if matches!(e.action, Act::Oom | Act::Snapshot) { None } else { e.addr };

    if out.json {
        let mut ev = event_json(s, v, k);
        if e.action == Act::Oom {
            ev["why"] = json!(analysis::oom_reason(e.size0(), e.device_free, &l.stats));
        }
        return out.print_json(&json!({
            "view": view_json(v), "at": k, "what": what, "event": ev, "state": layout_json(s, &l),
            "unreconciled_events": h.inconsistent,
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.heading(&format!("The allocator right after {what}"), &format!("event {} of {}", t + 1, count(tl.events.len() as i64)))
    )?;
    o.push_str(&event_card(ui, s, v, k, Some(&l)));
    let st = &l.stats;
    writeln!(
        o,
        "  {} reserved · {} live tensors · {} free in {} piece{}, largest {} · {} segment{} · {} live block{}",
        ui.bold(&bytes(st.reserved)),
        ui.bold(&bytes(st.allocated)),
        bytes(st.free_bytes),
        count(st.free_blocks),
        if st.free_blocks == 1 { "" } else { "s" },
        ui.bold(&bytes(st.largest_free)),
        count(st.segments),
        if st.segments == 1 { "" } else { "s" },
        count(st.live_blocks),
        if st.live_blocks == 1 { "" } else { "s" },
    )?;
    if h.inconsistent > 0 {
        writeln!(
            o,
            "{}",
            ui.paint(
                YELLOW,
                &ui.wrap(
                    &format!(
                        "{} event{} could not be reconciled with the snapshot (an alloc or free the trace lost), so some states are approximate.",
                        count(h.inconsistent as i64),
                        if h.inconsistent == 1 { "" } else { "s" }
                    ),
                    2
                )
            )
        )?;
    }
    writeln!(o)?;
    writeln!(o, "{}", ui.heading("Segments then", &format!("{} reserved", bytes(st.reserved))))?;
    let segs = as_segments(v, &l);
    if segs.is_empty() {
        writeln!(o, "  {}", ui.dim("Nothing reserved at this point."))?;
    }
    // The segment the event touched first, then the rest by address.
    let mut order: Vec<&Segment> = segs.iter().collect();
    if let Some(mk) = mark {
        order.sort_by_key(|g| !(mk >= g.address && mk < g.address + g.total_size));
    }
    let shown: Vec<&Segment> = order.iter().take(limit).copied().collect();
    o.push_str(&segment_rows(ui, s, v, &shown, show_blocks, mark));
    if segs.len() > limit {
        writeln!(o, "  {}", ui.dim(&format!("… {} more (--limit {})", count((segs.len() - limit) as i64), segs.len())))?;
    }
    let notes: usize = l.segments.iter().flat_map(|g| &g.blocks).filter(|b| b.active && !b.size_exact).count();
    if notes > 0 {
        writeln!(
            o,
            "  {}",
            ui.dim(&format!(
                "{notes} block footprints are estimated: the trace records only what was asked for, and the snapshot never saw them."
            ))
        )?;
    }
    print!("{o}");
    Ok(())
}

// ---- events ----------------------------------------------------------------------------

pub struct EventQuery {
    pub action: Vec<String>,
    pub grep: Option<String>,
    pub min: Option<String>,
    pub range: Option<String>,
    pub largest: bool,
    pub limit: usize,
}

const ACTIONS: &[&str] = &[
    "alloc",
    "free_requested",
    "free_completed",
    "segment_alloc",
    "segment_free",
    "segment_map",
    "segment_unmap",
    "oom",
    "snapshot",
    "annotate",
];

pub fn events(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, q: &EventQuery) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let tl = v.timeline();
    if !tl.has_trace {
        bail!("this snapshot has no trace: record with torch.cuda.memory._record_memory_history() for one");
    }
    for a in &q.action {
        let known = ACTIONS.contains(&a.as_str()) || tl.counts.iter().any(|c| &c.0 == a);
        if !known {
            bail!("no action '{a}': the trace has {}", tl.counts.iter().map(|c| c.0.clone()).collect::<Vec<_>>().join(", "));
        }
    }
    let min = match &q.min {
        Some(m) => Some(parse_bytes(m).ok_or_else(|| anyhow::anyhow!("cannot read the size '{m}'"))?),
        None => None,
    };
    let (from, to) = match &q.range {
        Some(r) => {
            let Some((a, b)) = r.split_once("..") else { bail!("--range wants FROM..TO, e.g. 100..200") };
            (parse_event(a).unwrap_or(0), parse_event(b).unwrap_or(i64::MAX))
        }
        None => (0, i64::MAX),
    };
    let needle = q.grep.as_deref().map(|g| g.trim().to_lowercase()).filter(|g| !g.is_empty());
    let hexish = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_hexdigit());
    let at_addr = needle.as_deref().and_then(|n| {
        let is = (n.starts_with("0x") && hexish(&n[2..])) || (n.len() >= 8 && hexish(n));
        if is { i64::from_str_radix(n.trim_start_matches("0x"), 16).ok() } else { None }
    });
    let mut stack_hit: HashMap<u32, bool> = HashMap::new();
    let mut hits: Vec<u32> = vec![];
    for &k in &tl.events {
        let e = &v.d.events[k as usize];
        if (k as i64) < from || (k as i64) > to {
            continue;
        }
        if !q.action.is_empty() && !q.action.contains(&s.act_name(e.action)) {
            continue;
        }
        if min.is_some_and(|m| e.size0() < m) {
            continue;
        }
        if let Some(n) = &needle {
            let ok = match at_addr {
                Some(a) => {
                    e.addr.is_some_and(|x| a >= x && a < x + e.size0().max(1))
                        || e.addr.is_some_and(|x| format!("{x:x}").contains(n.trim_start_matches("0x")))
                }
                None => {
                    *stack_hit.entry(e.stack).or_insert_with(|| {
                        s.stack(e.stack).iter().any(|f| {
                            let o = |x: &Option<String>| x.clone().unwrap_or_default();
                            format!(
                                "{}:{} {} {} {}",
                                o(&f.filename),
                                f.line.map_or(String::new(), torchcli::mem::value::js_num),
                                o(&f.name),
                                o(&f.fx_node_name),
                                o(&f.fx_node_target)
                            )
                            .to_lowercase()
                            .contains(n.as_str())
                        })
                    }) || s.s(e.meta).to_lowercase().contains(n.as_str())
                }
            };
            if !ok {
                continue;
            }
        }
        hits.push(k);
    }
    let total = hits.len();
    if q.largest {
        hits.sort_by(|a, b| v.d.events[*b as usize].size0().cmp(&v.d.events[*a as usize].size0()).then(a.cmp(b)));
    }
    hits.truncate(q.limit);
    if out.json {
        return out.print_json(
            &json!({"view": view_json(v), "matching": total, "events": hits.iter().map(|&k| event_json(s, v, k)).collect::<Vec<_>>()}),
        );
    }
    let t0 = tl.events.iter().find_map(|&x| v.d.events[x as usize].time_us);
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    writeln!(o, "{}", ui.heading("Events", &format!("{} of {} match", count(total as i64), count(tl.events.len() as i64))))?;
    let mut t = Table::new(vec![left("event"), right("time"), left("action"), right("size"), left("address"), left("from")]);
    for &k in &hits {
        let e: &Event = &v.d.events[k as usize];
        let code = match e.action {
            Act::Alloc => GREEN,
            Act::FreeRequested | Act::FreeCompleted => DIM,
            Act::Oom => RED,
            Act::SegmentAlloc | Act::SegmentFree | Act::SegmentMap | Act::SegmentUnmap => BLUE,
            _ => "",
        };
        let mut src = if e.stack != 0 { s.source_label(e.stack) } else { String::new() };
        if e.meta != 0 {
            src = format!("{src}  [{}]", crate::cli::ui::clip(ui, s.s(e.meta), 36));
        }
        t.row(vec![
            Cell(ev_id(k), DIM),
            Cell(
                match (e.time_us, t0) {
                    (Some(a), Some(b)) => duration((a - b) as f64),
                    _ => String::new(),
                },
                DIM,
            ),
            Cell(act_label(s, e.action), code),
            e.size.map_or(String::new(), bytes).into(),
            Cell(if e.action == Act::Oom { String::new() } else { e.addr.map_or(String::new(), addr) }, DIM),
            src.into(),
        ]);
    }
    o.push_str(&t.render(ui, 2));
    if total > hits.len() {
        writeln!(o, "  {}", ui.dim(&format!("… {} more (--limit {total})", count((total - hits.len()) as i64))))?;
    }
    if !hits.is_empty() {
        writeln!(o, "  {}", ui.dim(&format!("→ torchcli mem show {}{} {}", arg(path), scope_args(v, s), hits[0])))?;
    }
    print!("{o}");
    Ok(())
}

// ---- search ----------------------------------------------------------------------------

fn band_row(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, m: &Model, slot: usize) -> Vec<Cell> {
    let tl = v.timeline();
    let b = timeline::describe(v.d, &tl.events, m, slot);
    let made = if b.start < 0 { "before".to_owned() } else { ev_id(tl.events[b.start as usize]) };
    let freed = if b.alive { "alive".to_owned() } else { ev_id(tl.events[b.end as usize]) };
    let mut src = s.source_label(b.stack);
    if b.meta != 0 {
        src = format!("{src}  [{}]", crate::cli::ui::clip(ui, s.s(b.meta), 36));
    }
    vec![
        Cell(made, DIM),
        Cell(freed, if b.alive { GREEN } else { DIM }),
        bytes(b.size).into(),
        Cell(b.address.map_or(String::new(), addr), DIM),
        src.into(),
    ]
}

fn band_json(s: &Snapshot, v: View, m: &Model, slot: usize) -> Value {
    let tl = v.timeline();
    let b = timeline::describe(v.d, &tl.events, m, slot);
    json!({
        "size": b.size, "address": b.address.map(addr),
        "made_at": if b.start < 0 { Value::Null } else { json!(tl.events[b.start as usize]) },
        "freed_at": if b.alive { Value::Null } else { json!(tl.events[b.end as usize]) },
        "alive_at_snapshot": b.alive, "made": b.from,
        "source": s.source_label(b.stack), "metadata": s.s(b.meta),
        "compiled_region": b.prov.region(s), "allocator_tag": b.prov.tag(s),
    })
}

pub fn search(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, query: &str, limit: usize) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let Some((b, _)) = models(v) else {
        bail!("this snapshot has no trace to search: try torchcli mem allocations --grep for what is alive at the snapshot")
    };
    let Some(r) = timeline::search(s, v.d, &b, query) else { bail!("an empty query") };
    if out.json {
        return out.print_json(&json!({
            "view": view_json(v), "query": query, "matching": r.count, "bytes": r.bytes,
            "allocations": r.order.iter().take(limit).map(|&k| band_json(s, v, &b, k)).collect::<Vec<_>>(),
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.heading(
            &format!("Allocations matching '{query}'"),
            &format!("{} of {}, {} in all", count(r.count as i64), count(b.count as i64), bytes(r.bytes))
        )
    )?;
    if r.count == 0 {
        writeln!(
            o,
            "  {}",
            ui.dim("None. An address finds the allocation that held it; text is looked for in every frame and in user_metadata.")
        )?;
    } else {
        let mut t = Table::new(vec![left("made"), left("freed"), right("size"), left("address"), left("from")]);
        for &k in r.order.iter().take(limit) {
            t.row(band_row(ui, s, v, &b, k));
        }
        o.push_str(&t.render(ui, 2));
        if r.count > limit {
            writeln!(o, "  {}", ui.dim(&format!("… {} more (--limit {})", count((r.count - limit) as i64), r.count)))?;
        }
        writeln!(o, "  {}", ui.dim("made `before`: the trace began after it; freed `alive`: still alive at the snapshot."))?;
    }
    print!("{o}");
    Ok(())
}

// ---- show --------------------------------------------------------------------------------

pub fn show(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, what: &[String]) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let mut js = vec![];
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    let built = models(v);
    let hist = built.as_ref().map(|_| history::build(v.d, &v.timeline().events, &v.segs()));
    for w in what {
        let w = w.trim();
        let is_addr = w.to_lowercase().starts_with("0x");
        if is_addr {
            let a = i64::from_str_radix(&w[2..], 16).map_err(|_| anyhow::anyhow!("cannot read the address '{w}'"))?;
            let (j, text) = show_addr(ui, s, v, a, built.as_ref(), hist.as_ref());
            js.push(j);
            o.push_str(&text);
        } else {
            let Some(k) = parse_event(w) else { bail!("'{w}' is neither an address (0x...) nor an event (#123)") };
            if k < 0 || k as usize >= v.d.events.len() {
                bail!("there is no event #{k}: the trace has {}", count(v.d.events.len() as i64));
            }
            let (j, text) = show_event(ui, s, v, k as u32, built.as_ref(), hist.as_ref());
            js.push(j);
            o.push_str(&text);
        }
    }
    if out.json {
        return out.print_json(&json!({"view": view_json(v), "shown": js}));
    }
    print!("{o}");
    Ok(())
}

fn show_event(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, k: u32, m: Option<&(Model, Model)>, h: Option<&History>) -> (Value, String) {
    let mut o = String::new();
    let e = &v.d.events[k as usize];
    let pos = pos_of(v, k);
    let l = match (h, pos) {
        (Some(h), Some(p)) => Some(history::layout_at(v.d, h, p as i64)),
        _ => None,
    };
    let _ = writeln!(o);
    let _ = writeln!(o, "{}", ui.heading(&format!("Event {}", ev_id(k)), &s.act_name(e.action)));
    o.push_str(&event_card(ui, s, v, k, l.as_ref()));
    // The allocation an alloc or free belongs to: when it was made and freed.
    let mut life = Value::Null;
    if let (Some((b, _)), Some(p)) = (m, pos)
        && matches!(e.action, Act::Alloc | Act::FreeRequested | Act::FreeCompleted)
    {
        let slot = (0..b.count).find(|&sl| {
            b.address(v.d, sl) == e.addr
                && (b.start[sl] as i64) <= p as i64
                && (b.end[sl] as i64) >= p as i64
                && (b.start[sl] >= 0 || b.src[sl] == Src::Event(k))
        });
        if let Some(sl) = slot {
            let tl = v.timeline();
            let made = if b.start[sl] < 0 {
                "made before the trace began".to_owned()
            } else {
                format!("made at {}", ev_id(tl.events[b.start[sl] as usize]))
            };
            let freed = if b.end[sl] as usize >= b.n {
                "still alive at the snapshot".to_owned()
            } else {
                format!("freed at {}", ev_id(tl.events[b.end[sl] as usize]))
            };
            let _ = writeln!(o, "  {} · {}", made, freed);
            life = band_json(s, v, b, sl);
        }
    }
    if let Some(l) = &l {
        let st = &l.stats;
        let _ = writeln!(
            o,
            "  {}",
            ui.dim(&format!(
                "then: {} reserved, {} live tensors, {} free in {} pieces, largest {}",
                bytes(st.reserved),
                bytes(st.allocated),
                bytes(st.free_bytes),
                count(st.free_blocks),
                bytes(st.largest_free)
            ))
        );
    }
    if e.stack != 0 {
        let _ = writeln!(o, "  {}", ui.dim("stack, innermost first:"));
        o.push_str(&stack_text(ui, s, e.stack, 4, 40));
    }
    if let Some(f) = e.forward {
        o.push_str(&forward_text(ui, s, f));
    }
    let mut j = event_json(s, v, k);
    if let Some(l) = &l {
        j["state_after"] = json!({"reserved": l.stats.reserved, "live_requested": l.stats.allocated, "free": l.stats.free_bytes, "largest_free_block": l.stats.largest_free});
        if e.action == Act::Oom {
            j["why"] = json!(analysis::oom_reason(e.size0(), e.device_free, &l.stats));
        }
    }
    j["allocation"] = life;
    j["stack"] = stack_json(s, e.stack);
    (j, o)
}

fn stack_json(s: &Snapshot, st: u32) -> Value {
    json!(
        torchcli::mem::frames::display(&s.stack(st))
            .iter()
            .map(|f| json!({"file": f.filename, "line": f.line, "name": f.name}))
            .collect::<Vec<_>>()
    )
}

fn show_addr(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, a: i64, m: Option<&(Model, Model)>, h: Option<&History>) -> (Value, String) {
    let mut o = String::new();
    let _ = writeln!(o);
    let _ = writeln!(o, "{}", ui.heading(&format!("Address {}", addr(a)), ""));
    let mut j = json!({"address": addr(a)});
    // At the snapshot.
    let segs = v.segs();
    let seg = segs.iter().map(|&k| (k, &v.d.segments[k])).find(|(_, g)| a >= g.address && a < g.address + g.total_size);
    match seg {
        None => {
            let _ = writeln!(o, "  {}", ui.dim("Not in any segment at the snapshot."));
            j["segment"] = Value::Null;
        }
        Some((si, g)) => {
            let pool = v.d.pools.iter().find(|p| p.key == g.pool).map(|p| format!(" in {} {}", p.label, p.key.tuple())).unwrap_or_default();
            let _ = writeln!(
                o,
                "  in segment {} · {} {}{}{} · {} live, {} free",
                addr(g.address),
                bytes(g.total_size),
                g.kind,
                if g.is_expandable { " expandable" } else { "" },
                pool,
                bytes(g.active_size),
                bytes(g.free())
            );
            j["segment"] = json!({"address": addr(g.address), "size": g.total_size, "type": g.kind, "pool": g.pool.to_string()});
            if let Some((bi, blk)) = g.blocks.iter().enumerate().find(|(_, b)| a >= b.address && a < b.address + b.size) {
                let state = match blk.state {
                    State::Allocated => "allocated",
                    State::PendingFree => "pending free",
                    State::Inactive => "free",
                    State::Other(x) => s.s(x),
                };
                let _ = writeln!(
                    o,
                    "  {} block {} at {} · offset {} in the segment",
                    ui.bold(&bytes(blk.size)),
                    ui.paint(if blk.active { GREEN } else { DIM }, state),
                    addr(blk.address),
                    bytes(blk.offset)
                );
                let mut bj = json!({"address": addr(blk.address), "size": blk.size, "state": state, "offset": blk.offset});
                if blk.active {
                    let waste = blk.size - blk.requested;
                    let _ = writeln!(
                        o,
                        "  the tensor asked for {}{}",
                        ui.bold(&bytes(blk.requested)),
                        if waste > 0 {
                            format!(" · {} lost to rounding ({})", bytes(waste), torchcli::mem::format::pct(waste as f64 / blk.size as f64))
                        } else {
                            String::new()
                        }
                    );
                    let _ = writeln!(o, "  allocated at {}", ui.bold(&s.source_label(blk.stack)));
                    if blk.meta != 0 {
                        let _ = writeln!(o, "  user_metadata {}", ui.paint(CYAN, s.s(blk.meta)));
                    }
                    for (t, st) in &blk.annotations {
                        let _ = writeln!(o, "  annotated {} {}", ui.paint(CYAN, s.s(*t)), ui.dim(&format!("by {}", s.source_label(*st))));
                    }
                    let p = timeline::provenance_block(v.d, si, bi);
                    o.push_str(&prov_text(ui, s, &p, blk.stack));
                    // Its lifetime, from the history.
                    if let Some(h) = h {
                        let tl = v.timeline();
                        if let Some(id) =
                            (0..h.blocks.count).find(|&i| h.blocks.addr[i] == Some(blk.address) && h.blocks.end[i] as usize >= h.n)
                        {
                            let st = h.blocks.start[id];
                            let made = if st < 0 {
                                "made before the trace began".to_owned()
                            } else {
                                format!("made at {}", ev_id(tl.events[st as usize]))
                            };
                            let _ = writeln!(o, "  {made} · still alive at the snapshot");
                            bj["made_at"] = if st < 0 { Value::Null } else { json!(tl.events[st as usize]) };
                        }
                    }
                    let _ = writeln!(o, "  {}", ui.dim("stack, innermost first:"));
                    o.push_str(&stack_text(ui, s, blk.stack, 4, 30));
                    o.push_str(&forward_text(ui, s, p.forward));
                    bj["requested"] = json!(blk.requested);
                    bj["source"] = json!(s.source_label(blk.stack));
                    bj["metadata"] = json!(s.s(blk.meta));
                    bj["stack"] = stack_json(s, blk.stack);
                }
                j["block"] = bj;
            }
        }
    }
    // Over the trace: every allocation that held this address.
    if let Some((b, _)) = m {
        let held: Vec<usize> = (0..b.count).filter(|&k| b.address(v.d, k).is_some_and(|x| a >= x && a < x + b.size[k].max(1))).collect();
        let mut held = held;
        held.sort_by(|&x, &y| b.start[x].cmp(&b.start[y]).then(x.cmp(&y)));
        let _ = writeln!(
            o,
            "  {}",
            ui.dim(&match held.len() {
                0 => "no allocation in the trace held it".to_owned(),
                n => format!("over the trace, {} allocation{} held it:", count(n as i64), if n == 1 { "" } else { "s" }),
            })
        );
        if !held.is_empty() {
            let mut t = Table::new(vec![left("made"), left("freed"), right("size"), left("address"), left("from")]);
            for &k in held.iter().take(20) {
                t.row(band_row(ui, s, v, b, k));
            }
            o.push_str(&t.render(ui, 4));
            if held.len() > 20 {
                let _ = writeln!(o, "    {}", ui.dim(&format!("… {} more (torchcli mem search FILE {})", held.len() - 20, addr(a))));
            }
        }
        j["allocations"] = json!(held.iter().take(100).map(|&k| band_json(s, v, b, k)).collect::<Vec<_>>());
    }
    (j, o)
}
