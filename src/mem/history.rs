//! The allocator's state at any event of the trace: every segment and block as
//! they stood, as torch memory_viz's "Allocator State History" shows it.
//!
//! The snapshot is the one moment known exactly. Undoing the trace from it,
//! once, back to the start, records each block's and each mapped range's
//! lifetime; the state at event t is then the records alive at t. Walking back
//! from the snapshot rather than forward from the first event is what makes a
//! ring-buffer trace that starts mid-run come out right: what was alive before
//! it began falls out as records nothing ended.
//!
//! A port of memory viz's `src/lib/history.js`.

use std::collections::HashMap;

use crate::mem::snapshot::{Act, Device, PoolKey, State};

/// A request is rounded up to 512 bytes. A block the snapshot never saw has
/// only its requested size in the trace, so that is taken as its footprint,
/// capped by whatever comes next.
const ROUND: i64 = 512;

#[derive(Clone, Copy, Default, Debug)]
pub struct BSrc {
    /// The snapshot's block: (segment, block) in the device.
    pub block: Option<(u32, u32)>,
    /// Device event indices.
    pub alloc: Option<u32>,
    pub free: Option<u32>,
}

#[derive(Default)]
pub struct Blocks {
    pub count: usize,
    pub addr: Vec<Option<i64>>,
    pub req: Vec<i64>,
    /// The exact footprint when the snapshot gave it, else -1.
    pub size: Vec<i64>,
    pub start: Vec<i32>,
    pub end: Vec<i32>,
    pub pend: Vec<i32>,
    pub src: Vec<BSrc>,
    /// Annotations: (text, stack).
    pub notes: Vec<Vec<(u32, u32)>>,
    pub inconsistent: usize,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct PSrc {
    pub segment: Option<u32>,
    pub map: Option<u32>,
    pub free: Option<u32>,
}

#[derive(Default)]
pub struct Pieces {
    pub count: usize,
    pub addr: Vec<i64>,
    pub size: Vec<i64>,
    pub start: Vec<i32>,
    pub end: Vec<i32>,
    pub stream: Vec<i64>,
    pub pool: Vec<PoolKey>,
    pub exp: Vec<bool>,
    pub src: Vec<PSrc>,
    pub inconsistent: usize,
}

pub struct History {
    pub n: usize,
    /// The timeline's events, as device event indices.
    pub events: Vec<u32>,
    pub blocks: Blocks,
    pub pieces: Pieces,
    /// Events that could not be reconciled with the snapshot (a lost alloc or free).
    pub inconsistent: usize,
}

/// `events`: the timeline (device event indices); `segs`: its segments, by address.
pub fn build(d: &Device, events: &[u32], segs: &[usize]) -> History {
    let n = events.len();
    let blocks = record_blocks(d, events, segs, n);
    let pieces = record_pieces(d, events, segs, n);
    let inconsistent = blocks.inconsistent + pieces.inconsistent;
    History { n, events: events.to_vec(), blocks, pieces, inconsistent }
}

fn record_blocks(d: &Device, events: &[u32], segs: &[usize], n: usize) -> Blocks {
    let mut b = Blocks::default();
    let mut live: HashMap<Option<i64>, usize> = HashMap::new();
    let rec = |b: &mut Blocks, a: Option<i64>, r: i64, sz: i64, e: i32, p: i32, s: BSrc| {
        b.addr.push(a);
        b.req.push(r);
        b.size.push(sz);
        b.start.push(-1);
        b.end.push(e);
        b.pend.push(p);
        b.src.push(s);
        b.notes.push(vec![]);
        b.addr.len() - 1
    };
    for &s in segs {
        for (bi, blk) in d.segments[s].blocks.iter().enumerate() {
            if !blk.active {
                continue;
            }
            // A block still waiting on another stream has been pending since its
            // free_requested, or since before the trace if that is not seen.
            let pend = if blk.state == State::PendingFree { -1 } else { n as i32 };
            let id = rec(
                &mut b,
                Some(blk.address),
                blk.requested,
                blk.size,
                n as i32,
                pend,
                BSrc { block: Some((s as u32, bi as u32)), ..Default::default() },
            );
            live.insert(Some(blk.address), id);
        }
    }
    for i in (0..n).rev() {
        let k = events[i];
        let e = &d.events[k as usize];
        if !matches!(e.action, Act::Alloc | Act::FreeRequested | Act::FreeCompleted | Act::Annotate) {
            continue;
        }
        let id = live.get(&e.addr).copied();
        match e.action {
            Act::FreeCompleted => {
                // Alive here after a free with no alloc between: the trace lost that alloc.
                if let Some(id) = id {
                    b.start[id] = i as i32;
                    b.inconsistent += 1;
                }
                let r = rec(&mut b, e.addr, e.size0(), -1, i as i32, i as i32, BSrc { free: Some(k), ..Default::default() });
                live.insert(e.addr, r);
            }
            Act::FreeRequested => {
                if let Some(id) = id
                    && (b.pend[id] == -1 || b.pend[id] == b.end[id])
                {
                    b.pend[id] = i as i32;
                }
            }
            Act::Alloc => match id {
                Some(id) => {
                    b.start[id] = i as i32;
                    b.src[id].alloc = Some(k);
                    live.remove(&e.addr);
                }
                // Made, but neither freed later nor alive at the snapshot.
                None => b.inconsistent += 1,
            },
            Act::Annotate => {
                if let Some(id) = id {
                    b.notes[id].insert(0, (e.meta, e.stack));
                }
            }
            _ => {}
        }
    }
    b.count = b.addr.len();
    b
}

/// Segments as ranges of mapped memory. An expandable segment grows and
/// shrinks a range at a time, and an unmap can take a slice out of the middle,
/// so the records are pieces: undoing a map cuts whatever covers it, and the
/// parts outside become pieces of their own.
fn record_pieces(d: &Device, events: &[u32], segs: &[usize], n: usize) -> Pieces {
    let mut p = Pieces::default();
    let piece = |p: &mut Pieces, a: i64, sz: i64, e: i32, stream: i64, pool: PoolKey, exp: bool, s: PSrc| {
        p.addr.push(a);
        p.size.push(sz);
        p.start.push(-1);
        p.end.push(e);
        p.stream.push(stream);
        p.pool.push(pool);
        p.exp.push(exp);
        p.src.push(s);
        p.addr.len() - 1
    };
    // Alive pieces, by address. Segments number in the hundreds.
    let mut alive: Vec<usize> = vec![];
    let lower_bound = |p: &Pieces, alive: &[usize], a: i64| alive.partition_point(|&x| p.addr[x] + p.size[x] <= a);

    for &s in segs {
        let seg = &d.segments[s];
        let id = piece(
            &mut p,
            seg.address,
            seg.total_size,
            n as i32,
            seg.stream,
            seg.pool,
            seg.is_expandable,
            PSrc { segment: Some(s as u32), ..Default::default() },
        );
        alive.push(id);
    }

    for i in (0..n).rev() {
        let k = events[i];
        let e = &d.events[k as usize];
        let a = e.addr.unwrap_or(0);
        let b = a + e.size0();
        if matches!(e.action, Act::SegmentAlloc | Act::SegmentMap) {
            // Before event i, [a, b) was not mapped: what covers it began here.
            let at = lower_bound(&p, &alive, a);
            let mut hit = false;
            let mut keep = vec![];
            while at < alive.len() && p.addr[alive[at]] < b {
                let id = alive[at];
                let (pa, pb) = (p.addr[id], p.addr[id] + p.size[id]);
                p.start[id] = i as i32;
                hit = true;
                let (st, pl, ex, sr) = (p.stream[id], p.pool[id], p.exp[id], p.src[id]);
                if pa < a {
                    keep.push(piece(&mut p, pa, a - pa, i as i32, st, pl, ex, sr));
                }
                if pb > b {
                    keep.push(piece(&mut p, b, pb - b, i as i32, st, pl, ex, sr));
                }
                p.src[id].map = Some(k);
                alive.remove(at);
            }
            if !keep.is_empty() {
                alive.splice(at..at, keep);
            }
            if !hit {
                p.inconsistent += 1;
            }
        } else if matches!(e.action, Act::SegmentFree | Act::SegmentUnmap) {
            // Before event i, [a, b) was mapped.
            let at = lower_bound(&p, &alive, a);
            let next = alive.get(at).copied();
            if let Some(nx) = next
                && p.addr[nx] < b
            {
                p.inconsistent += 1;
                continue;
            }
            let prev = if at > 0 { Some(alive[at - 1]) } else { None };
            // A slice unmapped from an expandable segment belongs to it: its pool
            // from the event when torch stamped one, else from its neighbour.
            let nb = match (prev, next) {
                (Some(pv), _) if p.addr[pv] + p.size[pv] == a => Some(pv),
                (_, Some(nx)) if p.addr[nx] == b => Some(nx),
                _ => None,
            };
            let pool = e.pool.unwrap_or_else(|| nb.map_or(crate::mem::snapshot::DEFAULT_POOL, |x| p.pool[x]));
            let exp = e.action == Act::SegmentUnmap || nb.is_some_and(|x| p.exp[x]);
            let id = piece(&mut p, a, b - a, i as i32, e.stream.unwrap_or(0), pool, exp, PSrc { free: Some(k), ..Default::default() });
            alive.insert(at, id);
        }
    }
    p.count = p.addr.len();
    p
}

/// One block (or the free space between blocks) at some event.
#[derive(Clone, Debug)]
pub struct Tile {
    pub index: usize,
    pub address: i64,
    pub offset: i64,
    pub size: i64,
    /// False when the footprint is estimated from the requested size.
    pub size_exact: bool,
    pub requested: i64,
    pub state: State,
    pub active: bool,
    pub stack: u32,
    pub forward: u32,
    pub meta: u32,
    pub annotations: Vec<(u32, u32)>,
    pub alloc_event: Option<u32>,
    /// Lifetime, as positions in the timeline (-1 before it, n alive at the end).
    pub start: i32,
    pub end: i32,
    /// The stack is the one recorded on its free: the trace lost its alloc.
    pub frames_from_free: bool,
}

#[derive(Clone, Debug)]
pub struct LSegment {
    pub address: i64,
    pub total_size: i64,
    pub allocated_size: i64,
    pub active_size: i64,
    pub requested_size: i64,
    pub stream: i64,
    pub kind: String,
    pub pool: PoolKey,
    pub is_expandable: bool,
    pub stack: u32,
    pub meta: u32,
    /// The device event that mapped it, if known.
    pub alloc_event: Option<u32>,
    pub blocks: Vec<Tile>,
    pub made_at: i32,
}

#[derive(Clone, Debug, Default)]
pub struct LStats {
    pub reserved: i64,
    /// What live tensors asked for (the timeline's "allocated").
    pub allocated: i64,
    pub free_bytes: i64,
    pub largest_free: i64,
    pub free_blocks: i64,
    pub live_blocks: i64,
    pub segments: i64,
}

pub struct Layout {
    pub t: i64,
    pub segments: Vec<LSegment>,
    pub stats: LStats,
    /// Live blocks outside every segment: should be none.
    pub orphans: usize,
}

/// The segment map right after event t (t = n - 1 is the snapshot), each
/// segment's blocks tiling it: live blocks and the free space between.
pub fn layout_at(d: &Device, h: &History, t: i64) -> Layout {
    let p = &h.pieces;
    let mut ids: Vec<usize> = (0..p.count).filter(|&i| p.start[i] as i64 <= t && t < p.end[i] as i64).collect();
    ids.sort_by_key(|&i| p.addr[i]);

    // The pieces of one expandable segment, back together.
    struct G {
        address: i64,
        total: i64,
        stream: i64,
        pool: PoolKey,
        exp: bool,
        pieces: Vec<usize>,
    }
    let mut segs: Vec<G> = vec![];
    for id in ids {
        if let Some(last) = segs.last_mut()
            && p.exp[id]
            && last.exp
            && last.address + last.total == p.addr[id]
            && last.stream == p.stream[id]
            && last.pool == p.pool[id]
        {
            last.total += p.size[id];
            last.pieces.push(id);
            continue;
        }
        segs.push(G { address: p.addr[id], total: p.size[id], stream: p.stream[id], pool: p.pool[id], exp: p.exp[id], pieces: vec![id] });
    }

    let b = &h.blocks;
    let mut live: Vec<usize> = (0..b.count).filter(|&i| b.start[i] as i64 <= t && t < b.end[i] as i64).collect();
    live.sort_by(|&x, &y| b.addr[x].unwrap_or(0).cmp(&b.addr[y].unwrap_or(0)));
    let baddr = |i: usize| b.addr[i].unwrap_or(0);

    let mut k = 0;
    let mut orphans = 0;
    let mut st = LStats::default();
    let mut out = vec![];
    for g in &segs {
        let (lo, hi) = (g.address, g.address + g.total);
        while k < live.len() && baddr(live[k]) < lo {
            k += 1;
            orphans += 1;
        }
        let src = seg_source(d, h, &g.pieces);
        let mut tiles: Vec<Tile> = vec![];
        let mut cursor = lo;
        let free = |tiles: &mut Vec<Tile>, st: &mut LStats, a: i64, b2: i64| {
            if b2 <= a {
                return;
            }
            tiles.push(Tile {
                index: tiles.len(),
                address: a,
                offset: a - lo,
                size: b2 - a,
                size_exact: true,
                requested: 0,
                state: State::Inactive,
                active: false,
                stack: 0,
                forward: 0,
                meta: 0,
                annotations: vec![],
                alloc_event: None,
                start: -1,
                end: -1,
                frames_from_free: false,
            });
            st.free_bytes += b2 - a;
            st.free_blocks += 1;
            st.largest_free = st.largest_free.max(b2 - a);
        };
        let (mut active, mut requested, mut allocated_size) = (0i64, 0i64, 0i64);
        while k < live.len() && baddr(live[k]) < hi {
            let id = live[k];
            k += 1;
            let a = baddr(id);
            let next_a = if k < live.len() { baddr(live[k]).min(hi) } else { hi };
            let exact = b.size[id] >= 0;
            let sz = if exact { b.size[id] } else { b.req[id].max((next_a - a).min(round_up(b.req[id]))) };
            free(&mut tiles, &mut st, cursor, a);
            let pending = b.pend[id] as i64 <= t;
            tiles.push(block_tile(d, h, id, tiles.len(), lo, sz, exact, pending));
            active += sz;
            requested += b.req[id];
            if !pending {
                allocated_size += sz;
            }
            st.live_blocks += 1;
            cursor = cursor.max(a + sz);
        }
        free(&mut tiles, &mut st, cursor, hi);
        st.reserved += g.total;
        st.allocated += requested;
        out.push(LSegment {
            address: lo,
            total_size: g.total,
            allocated_size,
            active_size: active,
            requested_size: requested,
            stream: g.stream,
            kind: match src.segment {
                Some(s) => d.segments[s as usize].kind.clone(),
                None => if !g.exp && g.total <= 2 * 1024 * 1024 { "small" } else { "large" }.into(),
            },
            pool: g.pool,
            is_expandable: g.exp,
            stack: src.stack,
            meta: src.meta,
            alloc_event: src.event,
            blocks: tiles,
            made_at: g.pieces.iter().map(|&x| p.start[x]).min().unwrap_or(-1),
        });
    }
    orphans += live.len() - k;
    st.segments = out.len() as i64;
    Layout { t, segments: out, stats: st, orphans }
}

fn round_up(x: i64) -> i64 {
    if x <= 0 { ROUND } else { (x + ROUND - 1) / ROUND * ROUND }
}

struct SegSrc {
    segment: Option<u32>,
    stack: u32,
    meta: u32,
    event: Option<u32>,
}

/// A segment's stack, metadata and making event, from the first of its pieces that has any.
fn seg_source(d: &Device, h: &History, pieces: &[usize]) -> SegSrc {
    for &pi in pieces {
        let s = h.pieces.src[pi];
        let ev = s.map.or(s.free).or_else(|| s.segment.and_then(|x| d.segments[x as usize].alloc_event));
        let seg_stack = s.segment.map_or(0, |x| d.segments[x as usize].stack);
        let stack = if seg_stack != 0 { seg_stack } else { ev.map_or(0, |e| d.events[e as usize].stack) };
        if stack != 0 || ev.is_some() || s.segment.is_some() {
            let seg_meta = s.segment.map_or(0, |x| d.segments[x as usize].meta);
            return SegSrc {
                segment: s.segment,
                stack,
                meta: if seg_meta != 0 { seg_meta } else { ev.map_or(0, |e| d.events[e as usize].meta) },
                event: ev,
            };
        }
    }
    SegSrc { segment: None, stack: 0, meta: 0, event: None }
}

fn block_tile(d: &Device, h: &History, id: usize, index: usize, seg_addr: i64, size: i64, exact: bool, pending: bool) -> Tile {
    let b = &h.blocks;
    let s = b.src[id];
    let blk = s.block.map(|(x, y)| &d.segments[x as usize].blocks[y as usize]);
    let ev = s.alloc.or(s.free);
    // The alloc's stack is where the tensor was made; a block whose alloc the
    // trace lost has only the stack its free was recorded with.
    let stack = match blk {
        Some(x) => x.stack,
        None => ev.map_or(0, |e| d.events[e as usize].stack),
    };
    let meta = match blk {
        Some(x) if x.meta != 0 => x.meta,
        _ => ev.map_or(0, |e| d.events[e as usize].meta),
    };
    Tile {
        index,
        address: b.addr[id].unwrap_or(0),
        offset: b.addr[id].unwrap_or(0) - seg_addr,
        size,
        size_exact: exact,
        requested: b.req[id],
        state: if pending { State::PendingFree } else { State::Allocated },
        active: true,
        stack,
        forward: blk.map_or(0, |x| x.forward),
        meta,
        annotations: b.notes[id].clone(),
        alloc_event: s.alloc.or(blk.and_then(|x| x.alloc_event)),
        start: b.start[id],
        end: b.end[id],
        frames_from_free: blk.is_none() && s.alloc.is_none(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::snapshot::{Block, DEFAULT_POOL, Event, Segment};

    fn ev(action: Act, addr: i64, size: i64) -> Event {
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
            pool: None,
            device_free: None,
        }
    }
    fn blk(address: i64, size: i64, state: State) -> Block {
        Block {
            index: 0,
            address,
            offset: 0,
            size,
            requested: size,
            state,
            active: state != State::Inactive,
            stack: 0,
            forward: 0,
            meta: 0,
            annotations: vec![],
            alloc_event: None,
        }
    }
    fn seg(address: i64, total: i64, blocks: Vec<Block>, exp: bool) -> Segment {
        Segment {
            device: 0,
            address,
            total_size: total,
            allocated_size: 0,
            active_size: 0,
            requested_size: 0,
            stream: 0,
            stream_name: String::new(),
            kind: "large".into(),
            pool: DEFAULT_POOL,
            is_expandable: exp,
            stack: 0,
            forward: 0,
            blocks,
            unaccounted: 0,
            alloc_index: -1,
            meta: 0,
            alloc_event: None,
        }
    }
    fn device(events: Vec<Event>, segments: Vec<Segment>) -> Device {
        Device {
            id: 0,
            events,
            segments,
            stats: Default::default(),
            timeline: Default::default(),
            blame: vec![],
            pools: vec![],
            has_metadata: false,
        }
    }
    fn live(l: &Layout) -> Vec<i64> {
        l.segments.iter().flat_map(|s| s.blocks.iter().filter(|b| b.active).map(|b| b.address)).collect()
    }
    fn hist(d: &Device) -> History {
        let all: Vec<u32> = (0..d.events.len() as u32).collect();
        let segs: Vec<usize> = (0..d.segments.len()).collect();
        build(d, &all, &segs)
    }

    #[test]
    fn stepping_back_undoes_allocs_and_frees() {
        use Act::*;
        let d = device(
            vec![
                ev(SegmentAlloc, 0, 4096),
                ev(Alloc, 0, 1024),
                ev(Alloc, 1024, 1024),
                ev(FreeRequested, 0, 1024),
                ev(FreeCompleted, 0, 1024),
                ev(Alloc, 2048, 512),
                ev(FreeRequested, 1024, 1024),
            ],
            vec![seg(
                0,
                4096,
                vec![
                    blk(0, 1024, State::Inactive),
                    blk(1024, 1024, State::PendingFree),
                    blk(2048, 512, State::Allocated),
                    blk(2560, 1536, State::Inactive),
                ],
                false,
            )],
        );
        let h = hist(&d);
        assert_eq!(h.inconsistent, 0);
        assert_eq!(layout_at(&d, &h, 0).segments.iter().map(|s| s.blocks.len()).collect::<Vec<_>>(), vec![1]);
        assert_eq!(live(&layout_at(&d, &h, 2)), vec![0, 1024]);
        assert_eq!(live(&layout_at(&d, &h, 4)), vec![1024]);
        let end = layout_at(&d, &h, 6);
        assert_eq!(live(&end), vec![1024, 2048]);
        assert_eq!(end.segments[0].blocks.iter().find(|b| b.address == 1024).unwrap().state, State::PendingFree);
        assert_eq!(layout_at(&d, &h, 5).segments[0].blocks.iter().find(|b| b.address == 1024).unwrap().state, State::Allocated);
        assert_eq!(end.stats.reserved, 4096);
        assert_eq!(end.stats.largest_free, 1536);
    }

    #[test]
    fn an_expandable_segment_unmapped_in_the_middle_splits_and_merges_back() {
        use Act::*;
        const MB: i64 = 1 << 20;
        let d = device(
            vec![ev(SegmentMap, 0, 6 * MB), ev(SegmentUnmap, 2 * MB, 2 * MB), ev(SegmentMap, 2 * MB, MB)],
            vec![seg(0, 3 * MB, vec![], true), seg(4 * MB, 2 * MB, vec![], true)],
        );
        let h = hist(&d);
        assert_eq!(h.inconsistent, 0);
        let sizes = |t| layout_at(&d, &h, t).segments.iter().map(|s| (s.address / MB, s.total_size / MB)).collect::<Vec<_>>();
        assert_eq!(sizes(0), vec![(0, 6)]);
        assert_eq!(sizes(1), vec![(0, 2), (4, 2)]);
        assert_eq!(sizes(2), vec![(0, 3), (4, 2)]);
    }

    #[test]
    fn a_wrapped_trace_rebuilds_what_was_alive_before_it() {
        use Act::*;
        let d = device(
            vec![ev(FreeCompleted, 512, 512), ev(Alloc, 1024, 100)],
            vec![seg(
                0,
                4096,
                vec![blk(0, 512, State::Allocated), blk(512, 512, State::Inactive), blk(1024, 512, State::Allocated)],
                false,
            )],
        );
        let h = hist(&d);
        assert_eq!(h.inconsistent, 0);
        assert_eq!(live(&layout_at(&d, &h, -1)), vec![0, 512]);
        assert_eq!(live(&layout_at(&d, &h, 0)), vec![0]);
        assert_eq!(live(&layout_at(&d, &h, 1)), vec![0, 1024]);
    }
}
