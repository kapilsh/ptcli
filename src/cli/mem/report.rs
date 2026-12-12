//! summary, allocations, segments, pools, structure, info: the snapshot's end
//! state, read several ways.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use serde_json::{Value, json};
use torchcli::mem::Snapshot;
use torchcli::mem::analysis::{self, Finding, Tone, View};
use torchcli::mem::format::{addr, bytes, count, duration, pct};
use torchcli::mem::frames;
use torchcli::mem::snapshot::{Group, PoolKind, Segment, State};
use torchcli::mem::structure::{self, NodeKind};
use torchcli::mem::timeline::{self, Mode, Model};

use super::{Out, Scope, SegSort, arg, ev_id, header, scope_args, view_json};
use crate::cli::ui::{BLUE, CYAN, Cell, DIM, GREEN, MAGENTA, RED, Table, YELLOW, left, pairs, right, spark};

pub fn tone_code(t: Tone) -> &'static str {
    match t {
        Tone::Bad => RED,
        Tone::Warn => YELLOW,
        Tone::Note => BLUE,
        Tone::Good => GREEN,
    }
}

/// The command that shows more about a finding. An event is its bare number here: a
/// shell takes `#123` for a comment.
pub fn next(f: &Finding, path: &Path, s: &Snapshot, v: View) -> String {
    let file = arg(path);
    let sc = scope_args(v, s);
    match f.rule {
        "oom" => format!("torchcli mem history {file}{sc} --at {}", f.event.map_or("oom".into(), |e| e.to_string())),
        "fragmentation" | "idle-reserved" => format!("torchcli mem segments {file}{sc} --fragmented --sort free"),
        "rounding-waste" => format!("torchcli mem allocations {file}{sc}"),
        "small-pool" => format!("torchcli mem segments {file}{sc} --sort size"),
        "private-pools" => format!("torchcli mem pools {file}{sc}"),
        _ => format!("torchcli mem timeline {file}{sc}"),
    }
}

pub fn finding_json(f: &Finding, path: &Path, s: &Snapshot, v: View) -> Value {
    json!({"rule": f.rule, "tone": f.tone.name(), "title": f.title, "detail": f.body, "event": f.event, "next": next(f, path, s, v)})
}

/// The two stacks over the trace: live tensors, and the segments holding them.
pub fn models(v: View) -> Option<(Model, Model)> {
    let tl = v.timeline();
    if !tl.has_trace {
        return None;
    }
    let segs = v.segs();
    Some((timeline::build(v.d, &tl.events, &segs, Mode::Blocks), timeline::build(v.d, &tl.events, &segs, Mode::Segments)))
}

/// A device event index from a position in the view's timeline.
pub fn dev_event(v: View, pos: usize) -> u32 {
    v.timeline().events[pos]
}

fn group_json(s: &Snapshot, g: &Group, total: i64) -> Value {
    let stack: Vec<Value> = frames::display(&s.stack(g.stack))
        .iter()
        .map(|f| json!({"file": f.filename, "line": f.line, "name": f.name, "kind": frames::kind(f).label()}))
        .collect();
    json!({
        "source": g.label, "key": g.key, "bytes": g.bytes, "requested": g.requested, "share": if total > 0 { g.bytes as f64 / total as f64 } else { 0.0 },
        "blocks": g.count, "largest": g.largest, "waste": g.bytes - g.requested,
        "metadata": g.metadata.iter().map(|(m, n)| json!({"text": s.s(*m), "bytes": n})).collect::<Vec<_>>(),
        "stack": stack,
    })
}

fn pool_tag(v: View, seg: &Segment) -> Option<String> {
    if v.pool.is_some() {
        return None;
    }
    v.d.pools.iter().find(|p| p.key == seg.pool && p.kind != PoolKind::Default).map(|p| format!("{} {}", p.label, p.key.tuple()))
}

// ---- summary ------------------------------------------------------------------------

pub fn summary(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, top: usize) -> Result<()> {
    let views: Vec<View> = if scope.device.is_none() && scope.pool.is_none() {
        s.devices.iter().map(|d| View { d, pool: None }).collect()
    } else {
        vec![scope.view(s)?]
    };
    if out.json {
        let vs: Vec<Value> = views.iter().map(|&v| summary_json(path, s, v, top)).collect();
        return out.print_json(&json!({
            "file": path.display().to_string(), "format": s.format.label(), "bytes": s.bytes,
            "devices": s.devices.iter().map(|d| d.id).collect::<Vec<_>>(),
            "views": vs,
            "allocator_settings": s.allocator_settings.as_ref().map(|a| a.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>()),
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, if views.len() == 1 { Some(views[0]) } else { None }))?;
    for v in &views {
        summary_view(&mut o, out, path, s, *v, top)?;
    }
    if let Some(a) = &s.allocator_settings {
        let ui = &out.ui;
        writeln!(o, "\n{}", ui.heading("Allocator settings", ""))?;
        let rows: Vec<(&str, String)> = a.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        o.push_str(&pairs(ui, &rows, 2));
    }
    print!("{o}");
    Ok(())
}

fn summary_json(path: &Path, s: &Snapshot, v: View, top: usize) -> Value {
    let st = v.stats();
    let tl = v.timeline();
    let ms = models(v);
    let total = st.active;
    json!({
        "view": view_json(v),
        "at_snapshot": {
            "reserved": st.reserved, "segments": st.segment_count, "allocated": st.active, "live_blocks": st.active_blocks,
            "utilisation": st.utilisation, "free_reserved": st.external_free, "free_blocks": st.free_blocks,
            "fragmentation": st.fragmentation, "largest_free_block": st.largest_free_block,
            "rounding_waste": st.internal_waste, "requested": st.requested,
            "allocated_not_pending": st.allocated,
        },
        "trace": if tl.has_trace {
            let (b, g) = ms.as_ref().unwrap();
            json!({
                "events": tl.events.len(), "duration_us": tl.duration_us, "truncated": tl.truncated,
                "peak_live_requested": b.peak, "peak_live_event": b.peak_at().map(|p| dev_event(v, p)),
                "peak_reserved": g.peak, "peak_reserved_event": g.peak_at().map(|p| dev_event(v, p)),
                "ooms": tl.ooms.iter().map(|o| json!({"event": o.event, "size": o.size, "device_free": o.device_free})).collect::<Vec<_>>(),
                "counts": tl.counts.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
            })
        } else { Value::Null },
        "pools": if v.pool.is_none() { v.d.pools.iter().map(pool_json).collect::<Vec<_>>() } else { vec![] },
        "sources": v.blame().iter().take(top).map(|g| group_json(s, g, total)).collect::<Vec<_>>(),
        "findings": analysis::findings(v).iter().map(|f| finding_json(f, path, s, v)).collect::<Vec<_>>(),
    })
}

pub fn summary_view(o: &mut String, out: &Out, path: &Path, s: &Snapshot, v: View, top: usize) -> Result<()> {
    let ui = &out.ui;
    let st = v.stats();
    let tl = v.timeline();
    let label = match v.pool {
        Some(p) => format!("cuda:{} · {} {}", v.d.id, p.label, p.key.tuple()),
        None => format!("cuda:{}", v.d.id),
    };
    writeln!(o)?;
    writeln!(o, "{}", ui.heading(&format!("{label} at the snapshot"), ""))?;
    if let Some(p) = v.pool {
        writeln!(o, "{}", ui.wrap(&format!("Every number here is this pool's alone. {} Evidence: {}.", p.origin, p.evidence), 2))?;
    }
    let ft = analysis::frag_tone(st).map_or("", tone_code);
    let ut = analysis::util_tone(st).map_or("", tone_code);
    let mut t = Table::new(vec![left(""), right(""), left("")]);
    t.row(vec!["reserved".into(), bytes(st.reserved).into(), format!("{} segments from cudaMalloc", count(st.segment_count)).into()]);
    t.row(vec!["allocated".into(), Cell(bytes(st.active), GREEN), format!("{} live blocks", count(st.active_blocks)).into()]);
    t.row(vec!["utilisation".into(), Cell(pct(st.utilisation), ut), "allocated ÷ reserved".into()]);
    t.row(vec![
        "free but reserved".into(),
        Cell(bytes(st.external_free), if st.external_free > st.active { YELLOW } else { "" }),
        format!("{} free blocks inside segments", count(st.free_blocks)).into(),
    ]);
    let across = if !v.d.pools.is_empty() && v.pool.is_none() { ", across pools that cannot lend to each other" } else { "" };
    t.row(vec![
        "fragmentation".into(),
        Cell(pct(st.fragmentation), ft),
        format!("largest free block is {}{across}", bytes(st.largest_free_block)).into(),
    ]);
    t.row(vec![
        "rounding waste".into(),
        Cell(bytes(st.internal_waste), if st.internal_waste as f64 > 0.1 * st.active as f64 { YELLOW } else { "" }),
        format!("requested {} of {}", bytes(st.requested), bytes(st.active)).into(),
    ]);
    // The header row of a table with no headings is empty: skip it.
    let body = t.render(ui, 2);
    o.push_str(body.split_once('\n').map_or("", |x| x.1));
    if ui.tty && st.reserved > 0 {
        let w = 60usize;
        let cells = |x: i64| ((x as f64 / st.reserved as f64) * w as f64).round() as usize;
        let (a, r) = (cells(st.requested), cells(st.internal_waste));
        let f = w.saturating_sub(a + r);
        writeln!(
            o,
            "  {}{}{}  {}",
            ui.paint(GREEN, &"█".repeat(a)),
            ui.paint(YELLOW, &"█".repeat(r)),
            ui.paint(DIM, &"·".repeat(f)),
            ui.dim("live tensors · rounding · free inside segments")
        )?;
    }

    if tl.has_trace {
        let (b, g) = models(v).unwrap();
        writeln!(o)?;
        let note = format!(
            "{} events{}",
            count(tl.events.len() as i64),
            if tl.duration_us > 0 { format!(" over {}", duration(tl.duration_us as f64)) } else { String::new() }
        );
        writeln!(o, "{}", ui.heading("Over the trace", &note))?;
        if ui.tty {
            let w = (ui.width.min(120)).saturating_sub(16).max(20);
            let col = |m: &Model| -> Vec<f64> {
                (0..w)
                    .map(|c| timeline::range_max(&m.totals, (c * m.n / w) as i64, (((c + 1) * m.n / w).max(c * m.n / w + 1)) as i64) as f64)
                    .collect()
            };
            let max = g.peak.max(b.peak) as f64;
            writeln!(o, "  {}  {}", ui.paint(GREEN, &spark(&col(&b), max)), ui.dim("live tensors"))?;
            writeln!(o, "  {}  {}", ui.paint(BLUE, &spark(&col(&g), max)), ui.dim("reserved"))?;
        }
        let at = |m: &Model| m.peak_at().map_or(String::new(), |p| format!(" at {}", ev_id(dev_event(v, p))));
        writeln!(
            o,
            "  peak live tensors {}{}   peak reserved {}{}",
            ui.bold(&bytes(b.peak)),
            ui.dim(&at(&b)),
            ui.bold(&bytes(g.peak)),
            ui.dim(&at(&g))
        )?;
        for oo in tl.ooms.iter().rev().take(3).rev() {
            writeln!(
                o,
                "  {} {} asked for {}{}",
                ui.paint(RED, "OOM"),
                ev_id(oo.event),
                bytes(oo.size),
                oo.device_free.map_or(String::new(), |f| format!(", {} free on the device", bytes(f)))
            )?;
        }
        if tl.truncated {
            writeln!(
                o,
                "{}",
                ui.wrap(
                    "The trace ran past its max_entries, so it begins mid-run. What was alive before it began is rebuilt from the frees it saw and the blocks alive at the snapshot; pass a larger max_entries to _record_memory_history for the whole run.",
                    2
                )
            )?;
        }
    } else {
        writeln!(o)?;
        writeln!(o, "{}", ui.heading("Over the trace", "no trace"))?;
        writeln!(
            o,
            "{}",
            ui.wrap(
                "This snapshot has no trace: only its end state. To see memory over time, record history before the run: torch.cuda.memory._record_memory_history(max_entries=100_000).",
                2
            )
        )?;
    }

    if v.pool.is_none() && !v.d.pools.is_empty() {
        writeln!(o)?;
        writeln!(o, "{}", ui.heading("Memory pools", &format!("{} pools; free blocks serve only their own pool", v.d.pools.len())))?;
        o.push_str(&pool_table(ui, v));
    }

    let blame = v.blame();
    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.heading("Who holds it", &format!("live at the snapshot, by the line that allocated it; {} sources", count(blame.len() as i64)))
    )?;
    if blame.is_empty() {
        writeln!(o, "  {}", ui.dim("no live blocks"))?;
    } else {
        o.push_str(&source_table(ui, s, blame, st.active, top));
        if blame.len() > top {
            writeln!(
                o,
                "  {}",
                ui.dim(&format!("… {} more: torchcli mem allocations {}{}", blame.len() - top, arg(path), scope_args(v, s)))
            )?;
        }
    }

    writeln!(o)?;
    writeln!(o, "{}", ui.heading("Findings", ""))?;
    for f in analysis::findings(v) {
        let mark = match f.tone {
            Tone::Bad | Tone::Warn => "▲",
            Tone::Note => "●",
            Tone::Good => "✓",
        };
        writeln!(o, "  {} {}", ui.paint(tone_code(f.tone), mark), ui.bold(&f.title))?;
        writeln!(o, "{}", ui.dim(&ui.wrap(&f.body, 4)))?;
        writeln!(o, "    {} {}", ui.dim("→"), ui.paint(CYAN, &next(&f, path, s, v)))?;
    }
    Ok(())
}

pub fn source_table(ui: &crate::cli::ui::Ui, s: &Snapshot, rows: &[Group], total: i64, top: usize) -> String {
    let mut t = Table::new(vec![right("bytes"), right("share"), right("blocks"), right("largest"), right("waste"), left("source")]);
    for g in rows.iter().take(top) {
        let share = if total > 0 { g.bytes as f64 / total as f64 } else { 0.0 };
        let mut src = g.label.clone();
        if !g.metadata.is_empty() {
            let mut m = g.metadata.clone();
            m.sort_by(|a, b| b.1.cmp(&a.1));
            let tags: Vec<String> = m.iter().take(3).map(|(x, _)| crate::cli::ui::clip(ui, s.s(*x), 36)).collect();
            src = format!("{src}  [{}{}]", tags.join(", "), if m.len() > 3 { format!(", +{}", m.len() - 3) } else { String::new() });
        }
        let waste = g.bytes - g.requested;
        t.row(vec![
            Cell(bytes(g.bytes), ""),
            Cell(pct(share), DIM),
            Cell(count(g.count), DIM),
            Cell(bytes(g.largest), DIM),
            Cell(if waste > 0 { bytes(waste) } else { "—".into() }, DIM),
            Cell(src, ""),
        ]);
    }
    t.render(ui, 2)
}

// ---- allocations ---------------------------------------------------------------------

pub fn allocations(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, grep: Option<&str>, stack: bool, top: usize) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let all = v.blame();
    let rows: Vec<Group> = match grep.map(|g| g.trim().to_lowercase()).filter(|g| !g.is_empty()) {
        None => all.to_vec(),
        Some(q) => all
            .iter()
            .filter(|g| {
                g.label.to_lowercase().contains(&q)
                    || g.metadata.iter().any(|(m, _)| s.s(*m).to_lowercase().contains(&q))
                    || frames::display(&s.stack(g.stack)).iter().any(|f| {
                        format!("{} {}", f.filename.as_deref().unwrap_or("undefined"), f.name.as_deref().unwrap_or("undefined"))
                            .to_lowercase()
                            .contains(&q)
                    })
            })
            .cloned()
            .collect(),
    };
    let total = v.stats().active;
    let shown: i64 = rows.iter().map(|g| g.bytes).sum();
    if out.json {
        return out.print_json(&json!({
            "view": view_json(v), "sources": all.len(), "matching": rows.len(), "bytes": shown, "allocated": total,
            "rows": rows.iter().take(top).map(|g| group_json(s, g, total)).collect::<Vec<_>>(),
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    let note = format!(
        "{} of {} sources · {}{}",
        count(rows.len() as i64),
        count(all.len() as i64),
        bytes(shown),
        if shown != total { format!(" of {}", bytes(total)) } else { String::new() }
    );
    writeln!(o, "{}", ui.heading("Live at the snapshot, by source", &note))?;
    if all.is_empty() {
        writeln!(o, "  {}", ui.dim("No live blocks in this snapshot, so there is nothing to attribute."))?;
    } else if rows.is_empty() {
        writeln!(o, "  {}", ui.dim("No source matches."))?;
    } else if !stack {
        o.push_str(&source_table(ui, s, &rows, total, top));
    } else {
        for g in rows.iter().take(top) {
            o.push_str(&source_table(ui, s, std::slice::from_ref(g), total, 1).split_once('\n').map_or(String::new(), |x| x.1.to_owned()));
            o.push_str(&stack_text(ui, s, g.stack, 6, 40));
            writeln!(o)?;
        }
    }
    if rows.len() > top {
        writeln!(o, "  {}", ui.dim(&format!("… {} more (--top {})", rows.len() - top, rows.len())))?;
    }
    if !stack && !rows.is_empty() {
        writeln!(o, "  {}", ui.dim("A source is the innermost frame of your own code; --stack shows the rest."))?;
    }
    print!("{o}");
    Ok(())
}

/// A stack, innermost first: your code bright, packages dim, the runtime dimmer.
pub fn stack_text(ui: &crate::cli::ui::Ui, s: &Snapshot, stack: u32, indent: usize, limit: usize) -> String {
    let all = s.stack(stack);
    let fs = frames::display(&all);
    let pad = " ".repeat(indent);
    let mut o = String::new();
    if fs.is_empty() {
        let _ = writeln!(o, "{pad}{}", ui.dim("no stack recorded"));
        return o;
    }
    for (i, f) in fs.iter().take(limit).enumerate() {
        let code = match frames::kind(f) {
            frames::Kind::User => "",
            frames::Kind::Library => DIM,
            frames::Kind::Runtime => DIM,
        };
        let _ = writeln!(o, "{pad}{} {}", ui.dim(&format!("{i:>2}")), ui.paint(code, &frames::line(f)));
        let fx = frames::fx_label(Some(f));
        if !fx.is_empty() {
            let _ = writeln!(o, "{pad}     {}", ui.paint(MAGENTA, &format!("↳ FX {fx}")));
        }
        if let Some(orig) = f.fx_original_trace.as_deref().filter(|x| !x.is_empty()) {
            for l in orig.trim_end().lines() {
                let _ = writeln!(o, "{pad}       {}", ui.dim(l));
            }
        }
    }
    if fs.len() > limit {
        let _ = writeln!(o, "{pad}{}", ui.dim(&format!("… {} more frames", fs.len() - limit)));
    }
    if fs.len() < all.len() {
        let _ = writeln!(o, "{pad}{}", ui.dim(&format!("({} C++ and interpreter frames not shown)", all.len() - fs.len())));
    }
    o
}

// ---- segments -------------------------------------------------------------------------

/// A segment drawn to scale across `w` cells: live, pending free, free.
fn seg_map(ui: &crate::cli::ui::Ui, seg_total: i64, blocks: &[(i64, i64, State)], w: usize) -> String {
    if seg_total <= 0 || w == 0 {
        return String::new();
    }
    let mut out = String::new();
    let cell = seg_total as f64 / w as f64;
    let mut k = 0;
    for c in 0..w {
        let (lo, hi) = (c as f64 * cell, (c + 1) as f64 * cell);
        let (mut live, mut pend) = (0f64, 0f64);
        while k < blocks.len() && ((blocks[k].0 + blocks[k].1) as f64) <= lo {
            k += 1;
        }
        let mut j = k;
        while j < blocks.len() && (blocks[j].0 as f64) < hi {
            let (a, b) = (blocks[j].0 as f64, (blocks[j].0 + blocks[j].1) as f64);
            let ov = b.min(hi) - a.max(lo);
            if ov > 0.0 {
                match blocks[j].2 {
                    State::Allocated => live += ov,
                    State::PendingFree => pend += ov,
                    _ => {}
                }
            }
            j += 1;
        }
        let (ch, code) = if live + pend == 0.0 {
            ("·", DIM)
        } else if pend > live {
            ("▒", YELLOW)
        } else if live + pend >= cell * 0.5 {
            ("█", GREEN)
        } else {
            ("▌", GREEN)
        };
        out.push_str(&ui.paint(code, ch));
    }
    out
}

pub fn segment_rows(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, segs: &[&Segment], show_blocks: bool, mark: Option<i64>) -> String {
    let mut o = String::new();
    let w = ui.width.min(140).saturating_sub(4).clamp(20, 100);
    for g in segs {
        let fragments = g.fragments();
        let mut bits = vec![
            ui.paint(if mark.is_some_and(|m| m >= g.address && m < g.address + g.total_size) { YELLOW } else { "" }, &addr(g.address)),
            ui.bold(&bytes(g.total_size)),
            g.kind.clone(),
        ];
        if g.is_expandable {
            bits.push("expandable".into());
        }
        if let Some(t) = pool_tag(v, g) {
            bits.push(ui.paint(MAGENTA, &t));
        }
        if g.stream != 0 {
            bits.push(g.stream_name.clone());
        }
        if g.meta != 0 {
            bits.push(format!("[{}]", crate::cli::ui::clip(ui, s.s(g.meta), 40)));
        }
        bits.push(format!("{} live", bytes(g.active_size)));
        bits.push(format!("{} free{}", bytes(g.free()), if fragments > 1 { format!(" in {fragments} pieces") } else { String::new() }));
        bits.push(ui.dim(&format!("{} used", pct(if g.total_size > 0 { g.active_size as f64 / g.total_size as f64 } else { 0.0 }))));
        writeln!(o, "  {}", bits.join(" · ")).unwrap();
        if ui.tty {
            let bl: Vec<(i64, i64, State)> = g.blocks.iter().map(|b| (b.offset, b.size, b.state)).collect();
            writeln!(o, "  {}", seg_map(ui, g.total_size, &bl, w)).unwrap();
        }
        if g.unaccounted > 0 {
            writeln!(o, "    {}", ui.dim(&format!("{} not described by the block list", bytes(g.unaccounted)))).unwrap();
        }
        if show_blocks {
            let mut t = Table::new(vec![right("offset"), right("size"), left("state"), right("asked"), left("source")]);
            for b in &g.blocks {
                let (st, code) = match b.state {
                    State::Allocated => ("live", GREEN),
                    State::PendingFree => ("pending free", YELLOW),
                    State::Inactive => ("free", DIM),
                    State::Other(x) => (s.s(x), DIM),
                };
                let mut src = if b.active { s.source_label(b.stack) } else { String::new() };
                if b.meta != 0 {
                    src = format!("{src}  [{}]", crate::cli::ui::clip(ui, s.s(b.meta), 36));
                }
                let mark_it = mark.is_some_and(|m| m >= b.address && m < b.address + b.size);
                t.row(vec![
                    Cell(format!("+{}", bytes(b.offset)), DIM),
                    Cell(bytes(b.size), if mark_it { YELLOW } else { "" }),
                    Cell(st.into(), code),
                    Cell(if b.active { bytes(b.requested) } else { String::new() }, DIM),
                    Cell(src, ""),
                ]);
            }
            o.push_str(&t.render(ui, 4));
        }
    }
    o
}

pub fn segments(
    out: &Out,
    path: &Path,
    s: &Snapshot,
    scope: &Scope,
    sort: SegSort,
    fragmented: bool,
    blocks: bool,
    limit: usize,
) -> Result<()> {
    let v = scope.view(s)?;
    let ui = &out.ui;
    let st = v.stats();
    let mut segs: Vec<&Segment> = v.segs().into_iter().map(|k| &v.d.segments[k]).collect();
    if fragmented {
        segs.retain(|g| g.blocks.iter().any(|b| !b.active) && g.active_size > 0);
    }
    match sort {
        SegSort::Address => segs.sort_by_key(|g| g.address),
        SegSort::Size => segs.sort_by(|a, b| b.total_size.cmp(&a.total_size)),
        SegSort::Free => segs.sort_by(|a, b| b.free().cmp(&a.free())),
        SegSort::Fragments => segs.sort_by(|a, b| b.fragments().cmp(&a.fragments())),
        SegSort::Pool => segs.sort_by(|a, b| a.pool.cmp(&b.pool).then(a.address.cmp(&b.address))),
    }
    let hist = analysis::free_histogram(&st.free_sizes);
    if out.json {
        return out.print_json(&json!({
            "view": view_json(v), "segments": segs.len(),
            "rows": segs.iter().take(limit).map(|g| seg_json(s, v, g)).collect::<Vec<_>>(),
            "free_block_sizes": hist.iter().map(|(lo, hi, n, b)| json!({"from": lo, "to": hi, "count": n, "bytes": b})).collect::<Vec<_>>(),
            "largest_free_block": st.largest_free_block,
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    let note = format!(
        "{}{} of {} · {} reserved, {} live",
        count(segs.len() as i64),
        if fragmented { " partly used" } else { "" },
        count(st.segment_count),
        bytes(st.reserved),
        bytes(st.active)
    );
    writeln!(o, "{}", ui.heading("Segments", &note))?;
    if ui.tty {
        writeln!(o, "  {}", ui.dim("each drawn to its own scale: █ live  ▒ pending free  · free"))?;
    }
    if segs.is_empty() {
        writeln!(o, "  {}", ui.dim(if fragmented { "No segment is partly used." } else { "No segments." }))?;
    }
    let shown: Vec<&Segment> = segs.iter().take(limit).copied().collect();
    o.push_str(&segment_rows(ui, s, v, &shown, blocks, None));
    if segs.len() > limit {
        writeln!(o, "  {}", ui.dim(&format!("… {} more (--limit {})", count((segs.len() - limit) as i64), segs.len())))?;
    }

    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.heading("Free block sizes", &format!("{} free blocks; largest {}", count(st.free_blocks), bytes(st.largest_free_block)))
    )?;
    if hist.is_empty() {
        writeln!(o, "  {}", ui.dim("No free blocks of 1 KiB or more: every reserved byte is in use."))?;
    } else {
        let max_n = hist.iter().map(|h| h.2).max().unwrap_or(1);
        let mut t = Table::new(vec![left("block size"), right("count"), right("total"), left("")]);
        for (lo, hi, n, b) in &hist {
            // A bucket that reaches past the largest free block holds it.
            let code = if *hi > st.largest_free_block { CYAN } else { DIM };
            t.row(vec![
                format!("{} – {}", bytes(*lo), bytes(*hi)).into(),
                count(*n).into(),
                bytes(*b).into(),
                Cell(ui.bar(*n as f64 / max_n as f64, 30, code), ""),
            ]);
        }
        o.push_str(&t.render(ui, 2));
        writeln!(
            o,
            "{}",
            ui.dim(&ui.wrap(
                &format!(
                    "An allocation succeeds only if one free block is big enough on its own{}.",
                    if v.pool.is_none() && !v.d.pools.is_empty() {
                        ", in its own pool: this mixes every pool (--pool to see one)"
                    } else {
                        ""
                    }
                ),
                2
            ))
        )?;
    }
    print!("{o}");
    Ok(())
}

fn seg_json(s: &Snapshot, v: View, g: &Segment) -> Value {
    json!({
        "address": addr(g.address), "size": g.total_size, "type": g.kind, "expandable": g.is_expandable,
        "pool": g.pool.to_string(), "pool_label": v.d.pools.iter().find(|p| p.key == g.pool).map(|p| p.label.clone()),
        "stream": g.stream_name, "live": g.active_size, "free": g.free(), "free_pieces": g.fragments(),
        "used": if g.total_size > 0 { g.active_size as f64 / g.total_size as f64 } else { 0.0 },
        "metadata": s.s(g.meta), "unaccounted": g.unaccounted,
        "source": s.source_label(g.stack),
        "blocks": g.blocks.iter().map(|b| json!({
            "address": addr(b.address), "offset": b.offset, "size": b.size,
            "state": match b.state { State::Allocated => "allocated", State::PendingFree => "pending_free", State::Inactive => "free", State::Other(x) => s.s(x) },
            "requested": if b.active { json!(b.requested) } else { Value::Null },
            "source": if b.active { json!(s.source_label(b.stack)) } else { Value::Null },
            "metadata": s.s(b.meta),
        })).collect::<Vec<_>>(),
    })
}

// ---- pools -------------------------------------------------------------------------------

fn pool_json(p: &torchcli::mem::snapshot::Pool) -> Value {
    json!({
        "pool": p.key.to_string(), "kind": p.kind.name(), "label": p.label, "name": p.name,
        "origin": p.origin, "evidence": p.evidence,
        "reserved": p.stats.reserved, "live": p.stats.active, "free": p.stats.external_free,
        "largest_free_block": p.stats.largest_free_block, "segments": p.stats.segment_count,
        "metadata": p.metadata.iter().map(|(t, n)| json!({"text": t, "events": n})).collect::<Vec<_>>(),
        "trace": {"events": p.timeline.events.len(), "by_pool_id": p.exact_trace, "note": p.attribution_note},
    })
}

fn pool_table(ui: &crate::cli::ui::Ui, v: View) -> String {
    let mut t = Table::new(vec![right("reserved"), right("live"), right("free"), right("largest free"), right("segments"), left("pool")]);
    for p in &v.d.pools {
        let st = &p.stats;
        let code = match p.kind {
            PoolKind::Default => "",
            PoolKind::Graph => MAGENTA,
            PoolKind::MemPool => CYAN,
            PoolKind::Symmetric => BLUE,
        };
        t.row(vec![
            bytes(st.reserved).into(),
            bytes(st.active).into(),
            Cell(bytes(st.external_free), DIM),
            Cell(if st.free_blocks > 0 { bytes(st.largest_free_block) } else { "—".into() }, DIM),
            Cell(count(st.segment_count), DIM),
            Cell(format!("{} {}", p.label, p.key.tuple()), code),
        ]);
    }
    t.render(ui, 2)
}

pub fn pools(out: &Out, path: &Path, s: &Snapshot, scope: &Scope) -> Result<()> {
    let (d, only) = scope.pick(s)?;
    let v = View { d, pool: None };
    let list: Vec<&torchcli::mem::snapshot::Pool> = match only {
        Some(p) => vec![p],
        None => d.pools.iter().collect(),
    };
    if out.json {
        return out.print_json(&json!({"device": d.id, "pools": list.iter().map(|p| pool_json(p)).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    if d.pools.is_empty() {
        writeln!(o, "{}", ui.heading("Memory pools", ""))?;
        writeln!(o, "  Only the default pool (0, 0): no CUDA graph, MemPool or other private pool holds memory on cuda:{}.", d.id)?;
        print!("{o}");
        return Ok(());
    }
    writeln!(o, "{}", ui.heading("Memory pools", &format!("cuda:{}", d.id)))?;
    o.push_str(&pool_table(ui, v));
    writeln!(o)?;
    writeln!(
        o,
        "{}",
        ui.wrap(
            "Private pools are walled off: a free block inside one serves only allocations into that same pool, and torch.cuda.empty_cache() leaves it alone while the pool's owner (the graph, the MemPool) is alive.",
            2
        )
    )?;
    for p in list {
        writeln!(o)?;
        writeln!(o, "  {} {}", ui.bold(&p.label), ui.dim(&p.key.tuple()))?;
        writeln!(o, "{}", ui.wrap(&p.origin, 4))?;
        writeln!(o, "{}", ui.dim(&ui.wrap(&format!("Evidence: {}.", p.evidence), 4)))?;
        if !p.metadata.is_empty() {
            for (t, n) in p.metadata.iter().take(6) {
                writeln!(
                    o,
                    "    {} {}",
                    ui.paint(CYAN, &crate::cli::ui::clip(ui, t, 60)),
                    ui.dim(&format!("on {} allocation event{}", count(*n as i64), if *n == 1 { "" } else { "s" }))
                )?;
            }
            if p.metadata.len() > 6 {
                writeln!(o, "    {}", ui.dim(&format!("+{} more", p.metadata.len() - 6)))?;
            }
        }
        let tl = &p.timeline;
        let how = if p.exact_trace { "by the pool id each event carries" } else { "placed by address in a segment alive at the snapshot" };
        writeln!(o, "    {}", ui.dim(&format!("{} trace events in this pool, {how}", count(tl.events.len() as i64))))?;
        if let Some(n) = &p.attribution_note {
            writeln!(o, "{}", ui.dim(&ui.wrap(n, 4)))?;
        }
    }
    print!("{o}");
    Ok(())
}

// ---- structure -------------------------------------------------------------------------

pub fn structure(out: &Out, path: &Path, s: &Snapshot, scope: &Scope, per_list: usize) -> Result<()> {
    let v = scope.view(s)?;
    let g = structure::build(s, v.d, v.pool);
    if out.json {
        return out.print_json(&json!({
            "view": view_json(v),
            "nodes": g.nodes.iter().map(|n| json!({
                "id": n.id, "column": structure_col(n.col), "kind": format!("{:?}", n.kind).to_lowercase(), "label": node_label(&out.ui, s, v, n),
                "pool": n.pool.map(|p| p.to_string()), "live": n.live, "free": n.free, "bytes": n.value, "segments": n.segments.len(),
            })).collect::<Vec<_>>(),
            "links": g.links.iter().map(|l| json!({"from": l.source, "to": l.target, "live": l.live, "free": l.free})).collect::<Vec<_>>(),
        }));
    }
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, Some(v)))?;
    writeln!(o)?;
    o.push_str(&structure_text(&out.ui, s, v, &g, per_list));
    print!("{o}");
    Ok(())
}

/// The structure as text: the tree, then who holds what.
pub fn structure_text(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, g: &structure::Structure, per_list: usize) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "{}", ui.heading("Structure", "device → pool → free list (pool, size class, stream) → segment → held by"));
    let amounts = |live: i64, free: i64| format!("{} live · {} free", bytes(live), bytes(free));
    let dev = g.node("dev").unwrap();
    let _ = writeln!(o, "  {}  {}  {}", ui.bold(&dev.label), bytes(dev.value), ui.dim(&amounts(dev.live, dev.free)));
    for pl in g.out("dev") {
        let p = g.node(&pl.target).unwrap();
        let _ = writeln!(
            o,
            "    {}  {}  {}",
            ui.paint(MAGENTA, &format!("{} {}", p.label, p.sub.clone().unwrap_or_default())),
            bytes(p.value),
            ui.dim(&amounts(p.live, p.free))
        );
        for fl in g.out(&p.id) {
            let f = g.node(&fl.target).unwrap();
            let nseg = f.segments.len();
            let _ = writeln!(
                o,
                "      {}  {}  {}",
                ui.paint(CYAN, &f.label),
                bytes(f.value),
                ui.dim(&format!("{} · {} segment{}", amounts(f.live, f.free), count(nseg as i64), if nseg == 1 { "" } else { "s" }))
            );
            let mut segs: Vec<&structure::Node> = g.out(&f.id).iter().map(|l| g.node(&l.target).unwrap()).collect();
            segs.sort_by(|a, b| b.value.cmp(&a.value));
            for sn in segs.iter().take(per_list) {
                let held: Vec<String> = g
                    .out(&sn.id)
                    .iter()
                    .filter(|l| l.target != "free")
                    .map(|l| {
                        let t = g.node(&l.target).unwrap();
                        format!("{} {}", t.label, bytes(l.live))
                    })
                    .collect();
                let held = if held.is_empty() {
                    "nothing live".to_owned()
                } else if held.len() > 3 {
                    format!("{}, +{} more", held[..3].join(", "), held.len() - 3)
                } else {
                    held.join(", ")
                };
                let _ = writeln!(
                    o,
                    "        {}  {}  {}  {}",
                    node_label(ui, s, v, sn),
                    bytes(sn.value),
                    ui.dim(&amounts(sn.live, sn.free)),
                    held
                );
            }
            if segs.len() > per_list {
                let rest: i64 = segs[per_list..].iter().map(|x| x.value).sum();
                let _ = writeln!(
                    o,
                    "        {}",
                    ui.dim(&format!("… {} more, {} (--segments {})", segs.len() - per_list, bytes(rest), segs.len()))
                );
            }
        }
    }
    let _ = writeln!(o);
    let _ = writeln!(o, "{}", ui.heading("Held by", "every live byte by source, and what is cached"));
    let mut srcs: Vec<&structure::Node> = g.nodes.iter().filter(|n| matches!(n.kind, NodeKind::Source | NodeKind::Free)).collect();
    srcs.sort_by(|a, b| (a.kind == NodeKind::Free).cmp(&(b.kind == NodeKind::Free)).then(b.value.cmp(&a.value)));
    let mut t = Table::new(vec![right("bytes"), right("segments"), left("")]);
    for n in srcs {
        t.row(vec![
            bytes(n.value).into(),
            Cell(count(n.segments.len() as i64), DIM),
            Cell(n.label.clone(), if n.kind == NodeKind::Free { DIM } else { "" }),
        ]);
    }
    o.push_str(&t.render(ui, 2));
    let _ = writeln!(
        o,
        "{}",
        ui.dim(&ui.wrap(
            "A free block is reused only by a request in the same pool, of the same size class (small: up to 1 MiB) and on the same stream: free memory in another free list cannot serve it.",
            2
        ))
    );
    o
}

fn structure_col(c: usize) -> &'static str {
    structure_cols()[c]
}
fn structure_cols() -> [&'static str; 5] {
    ["device", "pool", "free list", "segment", "held by"]
}

fn node_label(ui: &crate::cli::ui::Ui, s: &Snapshot, v: View, n: &structure::Node) -> String {
    match n.kind {
        NodeKind::Segment => {
            let g = &v.d.segments[n.segments[0]];
            let mut l = format!("{} {}", addr(g.address), if g.is_expandable { "expandable" } else { "" });
            if g.meta != 0 {
                l.push_str(&format!(" [{}]", crate::cli::ui::clip(ui, s.s(g.meta), 30)));
            }
            l.trim_end().to_owned()
        }
        _ => n.label.clone(),
    }
}

// ---- info -----------------------------------------------------------------------------------

pub fn info(out: &Out, path: &Path, s: &Snapshot) -> Result<()> {
    let t = &s.tally;
    if out.json {
        return out.print_json(&json!({
            "file": path.display().to_string(), "format": s.format.label(), "bytes": s.bytes,
            "records": {"segments": t.segments, "blocks": t.blocks, "events": t.events, "frames": t.frames, "distinct_stacks": t.stacks},
            "keys": {
                "top": t.top.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "segment": t.segment_keys.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "block": t.block_keys.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "event": t.event_keys.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "frame": t.frame_keys.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
            },
            "devices": s.devices.iter().map(|d| json!({
                "device": d.id, "segments": d.segments.len(), "blocks": d.segments.iter().map(|g| g.blocks.len()).sum::<usize>(),
                "events": d.events.len(), "duration_us": d.timeline.duration_us, "truncated": d.timeline.truncated,
                "actions": d.timeline.counts.iter().map(|(k, n)| (k.clone(), json!(n))).collect::<serde_json::Map<_, _>>(),
                "pool_ids_on_events": d.events.iter().any(|e| e.pool.is_some()),
                "user_metadata": d.has_metadata,
                "compile_context": d.events.iter().any(|e| e.compile_context.is_some_and(|c| s.s(c) != "N/A")),
                "pools": d.pools.len(),
            })).collect::<Vec<_>>(),
            "allocator_settings": s.allocator_settings.as_ref().map(|a| a.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>()),
        }));
    }
    let ui = &out.ui;
    let mut o = String::new();
    writeln!(o, "{}", header(out, path, s, None))?;
    writeln!(o)?;
    writeln!(o, "{}", ui.heading("Devices", ""))?;
    for d in &s.devices {
        let blocks: usize = d.segments.iter().map(|g| g.blocks.len()).sum();
        let mut rows = vec![
            ("segments", format!("{} ({} blocks)", count(d.segments.len() as i64), count(blocks as i64))),
            (
                "trace",
                if d.events.is_empty() {
                    "none: record with torch.cuda.memory._record_memory_history() for one".into()
                } else {
                    format!(
                        "{} events over {}{}",
                        count(d.events.len() as i64),
                        duration(d.timeline.duration_us as f64),
                        if d.timeline.truncated { ", wrapped (starts mid-run)" } else { "" }
                    )
                },
            ),
        ];
        if !d.events.is_empty() {
            rows.push((
                "actions",
                d.timeline.counts.iter().map(|(k, n)| format!("{k} {}", count(*n as i64))).collect::<Vec<_>>().join(", "),
            ));
            let has = |b: bool| if b { "yes" } else { "no" };
            rows.push(("pool ids on events", has(d.events.iter().any(|e| e.pool.is_some())).into()));
            rows.push(("user_metadata", has(d.has_metadata).into()));
            rows.push(("compile context", has(d.events.iter().any(|e| e.compile_context.is_some_and(|c| s.s(c) != "N/A"))).into()));
        }
        rows.push((
            "pools",
            if d.pools.is_empty() {
                "default only".into()
            } else {
                d.pools.iter().map(|p| format!("{} {}", p.key.tuple(), p.label)).collect::<Vec<_>>().join("; ")
            },
        ));
        writeln!(o, "  {}", ui.bold(&format!("cuda:{}", d.id)))?;
        let r: Vec<(&str, String)> = rows.into_iter().collect();
        o.push_str(&pairs(ui, &r, 4));
    }
    writeln!(o)?;
    writeln!(o, "{}", ui.heading("Records", "every one read; the keys each kind carried"))?;
    let keys = |v: &[(String, u64)]| v.iter().map(|(k, n)| format!("{k} {}", count(*n as i64))).collect::<Vec<_>>().join(", ");
    let rows = vec![
        ("file", keys(&t.top)),
        ("segments", format!("{}: {}", count(t.segments as i64), keys(&t.segment_keys))),
        ("blocks", format!("{}: {}", count(t.blocks as i64), keys(&t.block_keys))),
        ("events", format!("{}: {}", count(t.events as i64), keys(&t.event_keys))),
        ("frames", format!("{} distinct, in {} distinct stacks: {}", count(t.frames as i64), count(t.stacks as i64), keys(&t.frame_keys))),
    ];
    if ui.tty {
        for (k, v) in &rows {
            writeln!(o, "  {}", ui.dim(k))?;
            writeln!(o, "{}", ui.wrap(v, 4))?;
        }
    } else {
        o.push_str(&pairs(ui, &rows.iter().map(|(k, v)| (*k, v.clone())).collect::<Vec<_>>(), 2));
    }
    if let Some(a) = &s.allocator_settings {
        writeln!(o)?;
        writeln!(o, "{}", ui.heading("Allocator settings", ""))?;
        let rows: Vec<(&str, String)> = a.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        o.push_str(&pairs(ui, &rows, 2));
    }
    print!("{o}");
    Ok(())
}
