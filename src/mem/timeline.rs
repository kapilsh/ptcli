//! Every allocation over the trace, stacked: the "active memory timeline" of
//! torch's memory_viz, which memory viz draws for a million events.
//!
//! Each allocation is a band as tall as its size. A new one lands on top; when
//! one is freed, everything above slides down to close the gap. So at any event
//! the stack is the live set in the order it was made, and its top is the
//! memory in use. Because a band only ever slides down, never past another,
//! every allocation gets a fixed slot, and the height under a band is the sum
//! of the live slots below it: a Fenwick tree keeps that sum, and drawing a
//! column costs a lookup per band tall enough to cover a pixel.
//!
//! A port of memory viz's `src/lib/allocTimeline.js`.

use std::collections::HashMap;

use crate::mem::frames::Frame;
use crate::mem::snapshot::{Act, Device, Snapshot};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Tensors: alloc to free_completed. The top of the stack is the memory
    /// live tensors asked for.
    Blocks,
    /// Segments: segment_alloc (or map) to segment_free (or unmap). The top of
    /// the stack is reserved memory.
    Segments,
}

/// What a band stands for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Src {
    /// A trace event (an index into the device's events): the alloc that made
    /// it, or, for one made before the trace began, the free that ended it.
    Event(u32),
    /// A block alive at the snapshot that the trace never saw made.
    Block(u32, u32),
    /// The part of a segment no map in the trace explains.
    Segment(u32),
}

pub struct Model {
    pub mode: Mode,
    /// Events in the timeline.
    pub n: usize,
    pub count: usize,
    /// Per slot: the event that made it (-1: before the trace), the one that
    /// ended it (n: still alive), its size, what it is.
    pub start: Vec<i32>,
    pub end: Vec<i32>,
    pub size: Vec<i64>,
    pub src: Vec<Src>,
    /// The band added and removed at each event, or -1.
    pub add_at: Vec<i32>,
    pub remove_at: Vec<i32>,
    /// The stack's height after each event.
    pub totals: Vec<i64>,
    pub base: i64,
    pub peak: i64,
}

/// Replay a timeline (events: indices into the device's events) over some of
/// the device's segments (sorted by address) into stackable bands.
///
/// A trace that wrapped begins mid-run, so some of what it shows was made
/// before it: a free with no alloc, or a block alive at the snapshot it never
/// saw made. Both become bands alive from the start, at the bottom of the stack
/// (alive throughout lowest, then by when they are freed, latest first), so
/// they never make anything above them slide.
pub fn build(d: &Device, events: &[u32], segs: &[usize], mode: Mode) -> Model {
    let n = events.len();
    let (mut start, mut end, mut size, mut src): (Vec<i32>, Vec<i32>, Vec<i64>, Vec<Src>) = (vec![], vec![], vec![], vec![]);
    let mut live: HashMap<Option<i64>, usize> = HashMap::new();
    let (is_add, is_remove): (fn(Act) -> bool, fn(Act) -> bool) = match mode {
        Mode::Blocks => (|a| a == Act::Alloc, |a| a == Act::FreeCompleted),
        Mode::Segments => (|a| matches!(a, Act::SegmentAlloc | Act::SegmentMap), |a| matches!(a, Act::SegmentFree | Act::SegmentUnmap)),
    };
    for (i, &k) in events.iter().enumerate() {
        let e = &d.events[k as usize];
        if is_add(e.action) {
            // Two allocs at one address with no free between: the trace lost the free.
            if let Some(&prev) = live.get(&e.addr) {
                end[prev] = i as i32;
            }
            start.push(i as i32);
            end.push(n as i32);
            size.push(e.size0());
            src.push(Src::Event(k));
            live.insert(e.addr, start.len() - 1);
        } else if is_remove(e.action) {
            if let Some(id) = live.remove(&e.addr) {
                end[id] = i as i32;
            } else {
                start.push(-1);
                end.push(i as i32);
                size.push(e.size0());
                src.push(Src::Event(k));
            }
        }
    }

    // What the snapshot holds that the trace never saw made.
    match mode {
        Mode::Blocks => {
            for &s in segs {
                for (bi, b) in d.segments[s].blocks.iter().enumerate() {
                    if b.active && !live.contains_key(&Some(b.address)) {
                        start.push(-1);
                        end.push(n as i32);
                        size.push(b.requested);
                        src.push(Src::Block(s as u32, bi as u32));
                    }
                }
            }
        }
        Mode::Segments => {
            // Expandable segments are mapped piecewise: only the part of a
            // segment no live map explains predates the trace.
            let view: Vec<&crate::mem::snapshot::Segment> = segs.iter().map(|&s| &d.segments[s]).collect();
            let mut covered = vec![0i64; segs.len()];
            for (a, &id) in &live {
                if let Some(addr) = a
                    && let Some(k) = find(&view, *addr)
                {
                    covered[k] += size[id];
                }
            }
            for (k, &s) in segs.iter().enumerate() {
                let rest = d.segments[s].total_size - covered[k];
                if rest > 0 {
                    start.push(-1);
                    end.push(n as i32);
                    size.push(rest);
                    src.push(Src::Segment(s as u32));
                }
            }
        }
    }

    // Slot order: alive throughout first, then pre-trace bands by when they
    // are freed (latest first), then the trace's own in the order made.
    let count = start.len();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&x, &y| {
        let (px, py) = (start[x] < 0, start[y] < 0);
        if px != py {
            return if px { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater };
        }
        if px {
            return end[y].cmp(&end[x]).then(x.cmp(&y));
        }
        start[x].cmp(&start[y])
    });

    let mut m = Model {
        mode,
        n,
        count,
        start: vec![0; count],
        end: vec![0; count],
        size: vec![0; count],
        src: Vec::with_capacity(count),
        add_at: vec![-1; n],
        remove_at: vec![-1; n],
        totals: vec![0; n],
        base: 0,
        peak: 0,
    };
    for (slot, &id) in order.iter().enumerate() {
        m.start[slot] = start[id];
        m.end[slot] = end[id];
        m.size[slot] = size[id];
        m.src.push(src[id]);
        if start[id] >= 0 {
            m.add_at[start[id] as usize] = slot as i32;
        }
        if (end[id] as usize) < n {
            m.remove_at[end[id] as usize] = slot as i32;
        }
        if start[id] < 0 {
            m.base += size[id];
        }
    }
    let mut total = m.base;
    let mut peak = total;
    for i in 0..n {
        if m.remove_at[i] >= 0 {
            total -= m.size[m.remove_at[i] as usize];
        }
        if m.add_at[i] >= 0 {
            total += m.size[m.add_at[i] as usize];
        }
        m.totals[i] = total;
        peak = peak.max(total);
    }
    m.peak = peak;
    m
}

fn find(segs: &[&crate::mem::snapshot::Segment], addr: i64) -> Option<usize> {
    let (mut lo, mut hi) = (0i64, segs.len() as i64 - 1);
    while lo <= hi {
        let mid = (lo + hi) >> 1;
        let s = segs[mid as usize];
        if addr < s.address {
            hi = mid - 1;
        } else if addr >= s.address + s.total_size {
            lo = mid + 1;
        } else {
            return Some(mid as usize);
        }
    }
    None
}

impl Model {
    /// The bands alive right after event `t`, bottom of the stack first.
    pub fn live_at(&self, t: i64) -> Vec<usize> {
        (0..self.count).filter(|&s| self.start[s] as i64 <= t && self.end[s] as i64 > t && self.size[s] > 0).collect()
    }

    /// Where the stack peaked: the first event at its highest.
    pub fn peak_at(&self) -> Option<usize> {
        (0..self.n).find(|&i| self.totals[i] == self.peak)
    }

    pub fn stack(&self, d: &Device, slot: usize) -> u32 {
        match self.src[slot] {
            Src::Event(k) => d.events[k as usize].stack,
            Src::Block(s, b) => d.segments[s as usize].blocks[b as usize].stack,
            Src::Segment(s) => d.segments[s as usize].stack,
        }
    }

    pub fn address(&self, d: &Device, slot: usize) -> Option<i64> {
        match self.src[slot] {
            Src::Event(k) => d.events[k as usize].addr,
            Src::Block(s, b) => Some(d.segments[s as usize].blocks[b as usize].address),
            Src::Segment(s) => Some(d.segments[s as usize].address),
        }
    }

    /// The user_metadata of a band: its event's, else its block's or segment's.
    pub fn meta(&self, d: &Device, slot: usize) -> u32 {
        match self.src[slot] {
            Src::Event(k) => d.events[k as usize].meta,
            Src::Block(s, b) => {
                let m = d.segments[s as usize].blocks[b as usize].meta;
                if m != 0 { m } else { d.segments[s as usize].meta }
            }
            Src::Segment(s) => d.segments[s as usize].meta,
        }
    }
}

/// Everything there is to say about one band.
pub struct Band {
    pub slot: usize,
    pub size: i64,
    pub address: Option<i64>,
    pub stream: Option<i64>,
    /// Positions in the timeline; -1 before the trace, n still alive.
    pub start: i32,
    pub end: i32,
    pub alive: bool,
    pub start_us: Option<i64>,
    pub end_us: Option<i64>,
    pub stack: u32,
    pub meta: u32,
    /// "trace" (made in it), "free" (made before it, seen freed), "snapshot" (alive at the end, never seen made)
    pub from: &'static str,
    pub segment: Option<usize>,
    pub prov: Prov,
}

pub fn describe(d: &Device, events: &[u32], m: &Model, slot: usize) -> Band {
    let ev = |i: i32| if i >= 0 && (i as usize) < m.n { Some(&d.events[events[i as usize] as usize]) } else { None };
    let (start, end) = (m.start[slot], m.end[slot]);
    let src = m.src[slot];
    Band {
        slot,
        size: m.size[slot],
        address: m.address(d, slot),
        stream: match src {
            Src::Event(k) => d.events[k as usize].stream,
            Src::Block(s, _) | Src::Segment(s) => Some(d.segments[s as usize].stream),
        },
        start,
        end,
        alive: end as usize >= m.n,
        start_us: ev(start).and_then(|e| e.time_us),
        end_us: ev(end).and_then(|e| e.time_us),
        stack: m.stack(d, slot),
        meta: m.meta(d, slot),
        from: match src {
            Src::Block(..) | Src::Segment(_) => "snapshot",
            _ if start < 0 => "free",
            _ => "trace",
        },
        segment: match src {
            Src::Block(s, _) | Src::Segment(s) => Some(s as usize),
            _ => None,
        },
        prov: match src {
            Src::Event(k) => provenance_event(d, k),
            Src::Block(s, b) => provenance_block(d, s as usize, b as usize),
            Src::Segment(s) => provenance_segment(d, s as usize),
        },
    }
}

/// Where an allocation came from beyond its stack: the torch.compile region
/// (`compile_context`, "N/A" outside one), the allocator's own tag, and, for a
/// backward-pass allocation, the forward stack its tensor was made at.
#[derive(Clone, Debug, Default)]
pub struct Prov {
    pub compile_context: Option<u32>,
    pub internal: Option<u32>,
    pub forward: u32,
}

fn cc(d: &Device, k: u32) -> (Option<u32>, Option<u32>, Option<u32>) {
    let e = &d.events[k as usize];
    (e.compile_context, e.internal, e.forward)
}

pub fn provenance_event(d: &Device, k: u32) -> Prov {
    let (c, i, f) = cc(d, k);
    Prov { compile_context: c, internal: i, forward: f.unwrap_or(0) }
}

pub fn provenance_block(d: &Device, s: usize, b: usize) -> Prov {
    let blk = &d.segments[s].blocks[b];
    let (c, i, f) = blk.alloc_event.map_or((None, None, None), |k| cc(d, k));
    Prov { compile_context: c, internal: i, forward: if blk.forward != 0 { blk.forward } else { f.unwrap_or(0) } }
}

pub fn provenance_segment(d: &Device, s: usize) -> Prov {
    let seg = &d.segments[s];
    let (c, i, f) = seg.alloc_event.map_or((None, None, None), |k| cc(d, k));
    Prov { compile_context: c, internal: i, forward: if seg.forward != 0 { seg.forward } else { f.unwrap_or(0) } }
}

impl Prov {
    /// The compiled region, or "" outside one.
    pub fn region<'a>(&self, s: &'a Snapshot) -> &'a str {
        match self.compile_context {
            Some(c) if s.s(c) != "N/A" => s.s(c),
            _ => "",
        }
    }
    pub fn tag<'a>(&self, s: &'a Snapshot) -> &'a str {
        self.internal.map_or("", |i| s.s(i))
    }
}

// ---- search ------------------------------------------------------------------

pub struct Search {
    pub hits: Vec<bool>,
    pub count: usize,
    pub bytes: i64,
    /// The hits by when they were made.
    pub order: Vec<usize>,
}

/// The bands a query picks out, as memory viz's search box does. A query
/// shaped like an address (`0x…`, or eight or more hex digits) finds a band
/// whose address contains it or whose bytes it falls inside, so an address
/// copied from an error finds what held it. Anything else is looked for,
/// case ignored, in every frame of the band's stack (file:line, function, FX
/// node) and in its user_metadata.
pub fn search(s: &Snapshot, d: &Device, m: &Model, query: &str) -> Option<Search> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return None;
    }
    let mut hits = vec![false; m.count];
    let hexish = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_hexdigit());
    let is_addr = (q.starts_with("0x") && hexish(&q[2..])) || (q.len() >= 8 && hexish(&q));
    if is_addr {
        let hex = q.trim_start_matches("0x");
        let at = u64::from_str_radix(hex, 16).map(|v| v as f64).unwrap_or(f64::INFINITY);
        for slot in 0..m.count {
            let Some(a) = m.address(d, slot) else { continue };
            let (af, sf) = (a as f64, m.size[slot] as f64);
            if (at >= af && at < af + sf) || format!("{a:x}").contains(hex) {
                hits[slot] = true;
            }
        }
    } else {
        let mut frame_hit: HashMap<*const Frame, bool> = HashMap::new();
        let mut stack_hit: HashMap<u32, bool> = HashMap::new();
        let mut meta_hit: HashMap<u32, bool> = HashMap::new();
        for slot in 0..m.count {
            let st = m.stack(d, slot);
            let hit = *stack_hit.entry(st).or_insert_with(|| {
                s.stack(st).iter().any(|f| {
                    *frame_hit.entry(*f as *const Frame).or_insert_with(|| {
                        let o = |x: &Option<String>| x.clone().unwrap_or_default();
                        let line = f.line.map_or(String::new(), crate::mem::value::js_num);
                        format!("{}:{} {} {} {}", o(&f.filename), line, o(&f.name), o(&f.fx_node_name), o(&f.fx_node_target))
                            .to_lowercase()
                            .contains(&q)
                    })
                })
            });
            if hit {
                hits[slot] = true;
                continue;
            }
            let meta = m.meta(d, slot);
            if meta != 0 && *meta_hit.entry(meta).or_insert_with(|| s.s(meta).to_lowercase().contains(&q)) {
                hits[slot] = true;
            }
        }
    }
    let mut order: Vec<usize> = (0..m.count).filter(|&k| hits[k]).collect();
    let bytes = order.iter().map(|&k| m.size[k]).sum();
    order.sort_by(|&a, &b| m.start[a].cmp(&m.start[b]).then(a.cmp(&b)));
    Some(Search { count: order.len(), hits, bytes, order })
}

// ---- drawing -----------------------------------------------------------------

/// Prefix sums over slots: live sizes in, "what is at height v" out.
struct Fenwick {
    n: usize,
    t: Vec<f64>,
    top: usize,
}

impl Fenwick {
    fn new(n: usize) -> Fenwick {
        let mut top = 1;
        while top * 2 <= n {
            top *= 2;
        }
        Fenwick { n, t: vec![0.0; n + 1], top }
    }
    fn load(&mut self, vals: &[f64]) {
        self.t[0] = 0.0;
        self.t[1..].copy_from_slice(vals);
        for i in 1..=self.n {
            let j = i + (i & i.wrapping_neg());
            if j <= self.n {
                self.t[j] += self.t[i];
            }
        }
    }
    fn below(&self, slot: usize) -> f64 {
        let mut s = 0.0;
        let mut i = slot;
        while i > 0 {
            s += self.t[i];
            i -= i & i.wrapping_neg();
        }
        s
    }
}

pub struct Raster {
    pub width: usize,
    pub height: usize,
    /// Slot + 1 per pixel, row 0 at the top; 0 for empty.
    pub ids: Vec<i32>,
    /// The event each column was drawn at, or -1.
    pub sample: Vec<i32>,
    pub stack_top: Vec<f64>,
    pub overlay_max: Vec<f64>,
}

/// Rasterise a stretch of the stack (events [x0, x1)) into `width` columns
/// and `height` rows, `y_max` bytes at the top. Each column is drawn at the
/// event in its range where the stack is tallest, so zooming out never hides a
/// peak. Bands that did not move since the last column are copied, not looked up.
pub fn rasterize(m: &Model, x0: f64, x1: f64, width: usize, height: usize, y_max: f64, overlay: Option<&[i64]>) -> Raster {
    let (w, h) = (width, height);
    let mut out =
        Raster { width: w, height: h, ids: vec![0; w * h], sample: vec![-1; w], stack_top: vec![0.0; w], overlay_max: vec![0.0; w] };
    let n = m.n;
    if n == 0 || m.count == 0 || w == 0 || h == 0 {
        return out;
    }
    let span = (x1 - x0) / w as f64;
    let first = (x0.floor().min(n as f64 - 1.0)).max(0.0) as usize;
    let vals: Vec<f64> = (0..m.count)
        .map(|s| if (m.start[s] as i64) < first as i64 && m.end[s] as i64 >= first as i64 { m.size[s] as f64 } else { 0.0 })
        .collect();
    let mut tree = Fenwick::new(m.count);
    tree.load(&vals);
    let (tn, ttop) = (tree.n, tree.top);
    let mut pend = vec![0f64; m.count];
    let mut seen = vec![false; m.count];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    let mut total = if first > 0 { m.totals[first - 1] as f64 } else { m.base as f64 };
    let mut next = first;
    let mut dirty = 0f64;
    let rows_per_byte = h as f64 / y_max;

    for c in 0..w {
        let lo = x0 + c as f64 * span;
        if lo >= n as f64 {
            break;
        }
        let mut a = lo.floor();
        let mut b = (lo + span).ceil();
        if a < 0.0 {
            a = 0.0;
        }
        if b > n as f64 {
            b = n as f64;
        }
        if b <= a {
            b = a + 1.0;
        }
        let (a, b) = (a as usize, b as usize);
        let mut at = a;
        let mut best = m.totals[a];
        let mut ov = overlay.map_or(0, |o| o[a]);
        for i in a + 1..b {
            if m.totals[i] > best {
                best = m.totals[i];
                at = i;
            }
            if let Some(o) = overlay
                && o[i] > ov
            {
                ov = o[i];
            }
        }
        if at < next {
            at = next - 1;
        }
        touched.clear();
        while next <= at {
            let r = m.remove_at[next];
            if r >= 0 {
                let r = r as usize;
                if !seen[r] {
                    seen[r] = true;
                    touched.push(r);
                }
                pend[r] -= m.size[r] as f64;
                total -= m.size[r] as f64;
            }
            let ad = m.add_at[next];
            if ad >= 0 {
                let ad = ad as usize;
                if !seen[ad] {
                    seen[ad] = true;
                    touched.push(ad);
                }
                pend[ad] += m.size[ad] as f64;
                total += m.size[ad] as f64;
            }
            next += 1;
        }
        let mut low = usize::MAX;
        for &sl in &touched {
            let dd = pend[sl];
            if dd != 0.0 {
                low = low.min(sl);
                let mut i = sl + 1;
                while i <= tn {
                    tree.t[i] += dd;
                    i += i & i.wrapping_neg();
                }
                pend[sl] = 0.0;
            }
            seen[sl] = false;
        }
        if low != usize::MAX {
            let l = tree.below(low);
            if l < dirty {
                dirty = l;
            }
        }
        out.sample[c] = at as i32;
        out.stack_top[c] = total;
        out.overlay_max[c] = ov as f64;

        let mut r = 0usize;
        if c > 0 {
            let keep = if dirty == f64::INFINITY { h as f64 } else { (dirty * rows_per_byte - 0.5).ceil() };
            let keep = keep.min(h as f64);
            while (r as f64) < keep {
                let p = (h - 1 - r) * w + c;
                out.ids[p] = out.ids[p - 1];
                r += 1;
            }
        }
        dirty = f64::INFINITY;

        while r < h {
            let v = (r as f64 + 0.5) / rows_per_byte;
            if v >= total {
                break;
            }
            let (mut pos, mut rem) = (0usize, v);
            let mut step = ttop;
            while step > 0 {
                let np = pos + step;
                if np <= tn && tree.t[np] <= rem {
                    pos = np;
                    rem -= tree.t[np];
                }
                step >>= 1;
            }
            if pos >= m.count {
                break;
            }
            let top = v - rem + m.size[pos] as f64;
            let mut r_end = (top * rows_per_byte - 0.5).ceil();
            if r_end <= r as f64 {
                r_end = r as f64 + 1.0;
            }
            if r_end > h as f64 {
                r_end = h as f64;
            }
            let r_end = r_end as usize;
            for k in r..r_end {
                out.ids[(h - 1 - k) * w + c] = pos as i32 + 1;
            }
            r = r_end;
        }
    }
    out
}

/// The highest of `series` over events [a, b).
pub fn range_max(series: &[i64], a: i64, b: i64) -> i64 {
    let lo = a.max(0) as usize;
    let hi = (b.max(0) as usize).min(series.len());
    series.get(lo..hi).map_or(0, |s| s.iter().copied().max().unwrap_or(0).max(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::snapshot::{Event, PoolKey};

    pub fn ev(action: Act, addr: i64, size: i64) -> Event {
        Event {
            action,
            addr: Some(addr),
            size: Some(size),
            stream: Some(0),
            time_us: None,
            stack: 0,
            meta: 0,
            compile_context: None,
            internal: None,
            forward: None,
            pool: None::<PoolKey>,
            device_free: None,
        }
    }

    pub fn device(events: Vec<Event>) -> Device {
        Device {
            id: 0,
            events,
            segments: vec![],
            stats: Default::default(),
            timeline: Default::default(),
            blame: vec![],
            pools: vec![],
            has_metadata: false,
        }
    }

    /// The stack after event i the slow way: what the rasteriser must agree with.
    fn stack_at(m: &Model, i: usize) -> Vec<(usize, i64, i64)> {
        let mut out = vec![];
        let mut off = 0;
        for s in 0..m.count {
            if m.start[s] as i64 <= i as i64 && m.end[s] as i64 > i as i64 && m.size[s] > 0 {
                out.push((s, off, off + m.size[s]));
                off += m.size[s];
            }
        }
        out
    }

    fn check(m: &Model, x0: f64, x1: f64, w: usize, h: usize, y_max: f64) {
        let r = rasterize(m, x0, x1, w, h, y_max, None);
        for c in 0..w {
            let i = r.sample[c];
            if i < 0 {
                continue;
            }
            let stack = stack_at(m, i as usize);
            for row in 0..h {
                let v = (row as f64 + 0.5) * y_max / h as f64;
                let hit = stack.iter().find(|b| v >= b.1 as f64 && v < b.2 as f64);
                assert_eq!(r.ids[(h - 1 - row) * w + c], hit.map_or(0, |b| b.0 as i32 + 1), "column {c} (event {i}) row {row}");
            }
        }
    }

    #[test]
    fn frees_out_of_order_close_the_gap() {
        use Act::*;
        let d = device(vec![
            ev(Alloc, 1, 100),
            ev(Alloc, 2, 50),
            ev(Alloc, 3, 25),
            ev(FreeRequested, 1, 100),
            ev(FreeCompleted, 1, 100),
            ev(Alloc, 1, 10),
            ev(FreeCompleted, 3, 25),
        ]);
        let all: Vec<u32> = (0..7).collect();
        let m = build(&d, &all, &[], Mode::Blocks);
        assert_eq!(m.totals, vec![100, 150, 175, 175, 75, 85, 60]);
        assert_eq!(m.peak, 175);
        for (x0, x1, w) in [(0.0, 7.0, 7), (0.0, 7.0, 40), (0.0, 7.0, 3), (2.5, 5.5, 11)] {
            check(&m, x0, x1, w, 64, 200.0);
        }
    }

    #[test]
    fn zoomed_out_over_churn() {
        let mut seed: u64 = 7;
        let mut rnd = || {
            seed = (seed * 1103515245 + 12345) % (1 << 31);
            seed as f64 / (1u64 << 31) as f64
        };
        let mut events = vec![];
        let mut live: Vec<(i64, i64)> = vec![];
        let mut addr = 1;
        for _ in 0..600 {
            if !live.is_empty() && rnd() < 0.45 {
                let k = if rnd() < 0.8 { live.len() - 1 } else { (rnd() * live.len() as f64) as usize };
                let (a, size) = live.remove(k);
                events.push(ev(Act::FreeCompleted, a, size));
            } else {
                let size = 1 + (rnd() * 64.0) as i64;
                live.push((addr, size));
                events.push(ev(Act::Alloc, addr, size));
                addr += 1;
            }
        }
        let d = device(events);
        let all: Vec<u32> = (0..d.events.len() as u32).collect();
        let m = build(&d, &all, &[], Mode::Blocks);
        for (x0, x1, w) in [(0.0, 600.0, 7), (0.0, 600.0, 23), (50.0, 590.0, 17), (0.0, 600.0, 600), (100.0, 130.0, 61)] {
            check(&m, x0, x1, w, 96, m.peak as f64 * 1.1);
        }
    }
}
