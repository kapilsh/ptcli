//! A decoded snapshot, read into the numbers the commands print.
//!
//! The shape torch writes (`torch.cuda.memory._snapshot()`):
//!
//! ```text
//! segments[]       device, address, total_size, stream, segment_type 'large'|'small',
//!                  segment_pool_id, is_expandable, frames[], blocks[]
//! blocks[]         address, size, requested_size,
//!                  state 'active_allocated'|'active_pending_free'|'inactive', frames[]
//! device_traces[]  per device, a list of
//!                  {action, addr, size, stream, time_us, compile_context, frames[]}
//!                  and, in newer torch, pool_id and user_metadata
//! ```
//!
//! Two distinctions drive everything: *reserved* is what the caching allocator
//! holds from cudaMalloc (what the card has to fit), *allocated* is what live
//! tensors hold inside it. The gap is memory paid for and not used: reusable if
//! a free block is big enough for the next request, stranded if not. And with
//! private pools, free only means something within one pool.
//!
//! A port of memory viz's `src/lib/snapshot.js`: every number here is the
//! number the web viewer shows for the same file (`scripts/mem_parity.py`).

use std::collections::HashMap;

use anyhow::{Result, bail};

use crate::mem::decode::Format;
use crate::mem::frames::{self, Frame};
use crate::mem::fx::FxMap;
use crate::mem::value::{Arena, Val};

pub const DEFAULT_POOL: PoolKey = PoolKey(0, 0);

/// A pool id, `(a, b)`. Snapshots from before pools existed are all `(0, 0)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct PoolKey(pub i64, pub i64);

impl std::fmt::Display for PoolKey {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{},{}", self.0, self.1)
    }
}

impl PoolKey {
    /// `(1, 0)`, as people write it.
    pub fn tuple(&self) -> String {
        format!("({}, {})", self.0, self.1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Act {
    Alloc,
    FreeRequested,
    FreeCompleted,
    SegmentAlloc,
    SegmentFree,
    SegmentMap,
    SegmentUnmap,
    Oom,
    Snapshot,
    Annotate,
    /// Any other action: the string's id in `Snapshot::strs`, 0 if there was none.
    Other(u32),
}

const ACTS: [(&str, Act); 10] = [
    ("alloc", Act::Alloc),
    ("free_requested", Act::FreeRequested),
    ("free_completed", Act::FreeCompleted),
    ("segment_alloc", Act::SegmentAlloc),
    ("segment_free", Act::SegmentFree),
    ("segment_map", Act::SegmentMap),
    ("segment_unmap", Act::SegmentUnmap),
    ("oom", Act::Oom),
    ("snapshot", Act::Snapshot),
    ("annotate", Act::Annotate),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Allocated,
    PendingFree,
    Inactive,
    /// A state this reader does not know: counted as free, as memory viz does.
    Other(u32),
}

/// One trace event. Strings are ids into `Snapshot::strs` (0 is ""), stacks
/// into `Snapshot::stacks`, forward stacks into `Snapshot::fwd`.
#[derive(Clone, Debug)]
pub struct Event {
    pub action: Act,
    pub addr: Option<i64>,
    pub size: Option<i64>,
    pub stream: Option<i64>,
    pub time_us: Option<i64>,
    pub stack: u32,
    pub meta: u32,
    pub compile_context: Option<u32>,
    pub internal: Option<u32>,
    pub forward: Option<u32>,
    /// Some when torch stamped the event with a pool id (newer torch).
    pub pool: Option<PoolKey>,
    pub device_free: Option<i64>,
}

impl Event {
    pub fn size0(&self) -> i64 {
        self.size.unwrap_or(0)
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub index: usize,
    pub address: i64,
    pub offset: i64,
    pub size: i64,
    pub requested: i64,
    pub state: State,
    pub active: bool,
    pub stack: u32,
    pub forward: u32,
    pub meta: u32,
    /// `_annotate_tensor` notes: (text, stack).
    pub annotations: Vec<(u32, u32)>,
    /// The trace event that made it, as an index into the device's events.
    pub alloc_event: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub device: i64,
    pub address: i64,
    pub total_size: i64,
    pub allocated_size: i64,
    pub active_size: i64,
    pub requested_size: i64,
    pub stream: i64,
    pub stream_name: String,
    /// "large" or "small", as written.
    pub kind: String,
    pub pool: PoolKey,
    pub is_expandable: bool,
    pub stack: u32,
    pub forward: u32,
    pub blocks: Vec<Block>,
    /// Bytes the block list does not describe.
    pub unaccounted: i64,
    /// The device event index of this segment's segment_alloc, or -1 if it
    /// predates the trace. Set only when there are pools to split.
    pub alloc_index: i64,
    pub meta: u32,
    pub alloc_event: Option<u32>,
}

impl Segment {
    pub fn free(&self) -> i64 {
        self.total_size - self.active_size
    }
    pub fn fragments(&self) -> usize {
        self.blocks.iter().filter(|b| !b.active).count()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub reserved: i64,
    pub allocated: i64,
    pub active: i64,
    pub requested: i64,
    pub internal_waste: i64,
    pub external_free: i64,
    pub free_bytes: i64,
    pub largest_free_block: i64,
    pub free_blocks: i64,
    pub active_blocks: i64,
    pub segment_count: i64,
    pub small_segments: i64,
    pub large_segments: i64,
    pub expandable_segments: i64,
    pub fragmentation: f64,
    pub utilisation: f64,
    pub free_sizes: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct Oom {
    /// Position in the timeline's events.
    pub index: usize,
    pub size: i64,
    pub device_free: Option<i64>,
    pub time_us: Option<i64>,
    pub stack: u32,
    pub event: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Timeline {
    pub has_trace: bool,
    /// Indices into the device's events: all of them, or one pool's.
    pub events: Vec<u32>,
    pub ooms: Vec<Oom>,
    pub truncated: bool,
    pub peak_allocated: i64,
    pub peak_reserved: i64,
    pub duration_us: i64,
    /// Events by action, in the order each action first appears.
    pub counts: Vec<(String, u64)>,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub key: String,
    pub frame: Option<u32>,
    pub label: String,
    pub bytes: i64,
    pub requested: i64,
    pub count: i64,
    /// The stack of the first block in the group.
    pub stack: u32,
    pub largest: i64,
    /// user_metadata -> bytes, in the order first seen.
    pub metadata: Vec<(u32, i64)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PoolKind {
    Default,
    Graph,
    Symmetric,
    MemPool,
}

impl PoolKind {
    pub fn name(self) -> &'static str {
        match self {
            PoolKind::Default => "default",
            PoolKind::Graph => "graph",
            PoolKind::Symmetric => "symmetric",
            PoolKind::MemPool => "mempool",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pool {
    pub key: PoolKey,
    pub kind: PoolKind,
    /// "Default pool", "CUDA graph pool", ..., or "NAME · CUDA graph pool" when named.
    pub label: String,
    pub kind_label: String,
    pub name: Option<String>,
    pub origin: String,
    pub evidence: String,
    /// Every distinct user_metadata seen in the pool, most common first.
    pub metadata: Vec<(String, u64)>,
    /// Indices into the device's segments.
    pub segs: Vec<usize>,
    pub stats: Stats,
    pub blame: Vec<Group>,
    pub timeline: Timeline,
    pub exact_trace: bool,
    pub attribution_note: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Device {
    pub id: i64,
    pub events: Vec<Event>,
    pub segments: Vec<Segment>,
    pub stats: Stats,
    pub timeline: Timeline,
    pub blame: Vec<Group>,
    pub pools: Vec<Pool>,
    pub has_metadata: bool,
}

/// What was in the file: every record counted, and every key seen, so that
/// nothing the reader passes over goes unnoticed (`torchcli mem info`).
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub top: Vec<(String, u64)>,
    pub segment_keys: Vec<(String, u64)>,
    pub block_keys: Vec<(String, u64)>,
    pub event_keys: Vec<(String, u64)>,
    pub frame_keys: Vec<(String, u64)>,
    pub segments: u64,
    pub blocks: u64,
    pub events: u64,
    pub frames: u64,
    pub stacks: u64,
}

pub struct Snapshot {
    pub format: Format,
    pub bytes: u64,
    pub frames: Vec<Frame>,
    pub stacks: Vec<Vec<u32>>,
    pub strs: Vec<String>,
    pub fwd: Vec<Vec<String>>,
    pub devices: Vec<Device>,
    /// `allocator_settings`, as (name, value written out).
    pub allocator_settings: Option<Vec<(String, String)>>,
    pub has_any_trace: bool,
    pub tally: Tally,
}

impl Snapshot {
    pub fn s(&self, id: u32) -> &str {
        &self.strs[id as usize]
    }
    pub fn stack(&self, id: u32) -> Vec<&Frame> {
        self.stacks[id as usize].iter().map(|&f| &self.frames[f as usize]).collect()
    }
    pub fn blame_frame(&self, stack: u32) -> Option<&Frame> {
        frames::blame(&self.stack(stack))
    }
    /// The grouping key of a stack: its blamed frame.
    pub fn source_key(&self, stack: u32) -> String {
        frames::key(self.blame_frame(stack))
    }
    pub fn source_label(&self, stack: u32) -> String {
        frames::label(self.blame_frame(stack))
    }
    pub fn act_name(&self, a: Act) -> String {
        act_name(a, &self.strs)
    }
}

// ---- reading ---------------------------------------------------------------

struct Reader<'a> {
    a: &'a Arena,
    frames: Vec<Frame>,
    frame_of: FxMap<Val, u32>,
    stacks: Vec<Vec<u32>>,
    stack_of: FxMap<Vec<u32>, u32>,
    /// A list's storage -> its stack: a million events share a few hundred.
    stack_of_list: FxMap<u32, u32>,
    strs: Vec<String>,
    str_of: FxMap<String, u32>,
    /// An arena string -> its id here.
    str_of_val: FxMap<Val, u32>,
    fwd: Vec<Vec<String>>,
    fwd_of: FxMap<Vec<String>, u32>,
    fwd_of_list: FxMap<u32, u32>,
    field_of: FxMap<Val, Field>,
    act_of: FxMap<Val, Act>,
    tally: Tally,
    /// Keys seen, by kind (segment, block, event, frame), counted by the key's value.
    keys: [Vec<(Val, u64)>; 4],
    key_at: [FxMap<Val, usize>; 4],
}

/// The fields of a trace event.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Action,
    Addr,
    Size,
    Stream,
    Time,
    Frames,
    Meta,
    Compile,
    Internal,
    Forward,
    Pool,
    DeviceFree,
    Other,
}

fn bump(v: &mut Vec<(String, u64)>, k: &str) {
    match v.iter_mut().find(|x| x.0 == k) {
        Some(x) => x.1 += 1,
        None => v.push((k.to_owned(), 1)),
    }
}

/// JavaScript truthiness.
fn truthy(a: &Arena, v: Option<Val>) -> bool {
    match v {
        None | Some(Val::None) => false,
        Some(Val::Bool(b)) => b,
        Some(Val::Int(i)) => i != 0,
        Some(Val::Float(f)) => f != 0.0 && !f.is_nan(),
        Some(s @ Val::Str(_)) => !a.as_str(s).unwrap().is_empty(),
        Some(_) => true,
    }
}

impl<'a> Reader<'a> {
    fn key(&mut self, kind: usize, k: Val) {
        match self.key_at[kind].get(&k) {
            Some(&i) => self.keys[kind][i].1 += 1,
            None => {
                self.key_at[kind].insert(k, self.keys[kind].len());
                self.keys[kind].push((k, 1));
            }
        }
    }

    /// The keys of one kind, named: keys that are the same string count together.
    fn key_names(&self, kind: usize) -> Vec<(String, u64)> {
        let mut out: Vec<(String, u64)> = vec![];
        for (k, n) in &self.keys[kind] {
            let name = self.a.key_string(*k);
            match out.iter_mut().find(|x| x.0 == name) {
                Some(x) => x.1 += n,
                None => out.push((name, *n)),
            }
        }
        out
    }

    /// An arena string's id here.
    fn intern_val(&mut self, x: Val) -> u32 {
        if let Some(&i) = self.str_of_val.get(&x) {
            return i;
        }
        let s = self.a.as_str(x).unwrap_or_default().to_owned();
        let i = self.intern(&s);
        self.str_of_val.insert(x, i);
        i
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.str_of.get(s) {
            return i;
        }
        self.strs.push(s.to_owned());
        self.str_of.insert(s.to_owned(), self.strs.len() as u32 - 1);
        self.strs.len() as u32 - 1
    }

    fn frame(&mut self, v: Val) -> u32 {
        if let Some(&i) = self.frame_of.get(&v) {
            return i;
        }
        self.tally.frames += 1;
        let a = self.a;
        for (k, _) in a.entries(v) {
            self.key(3, *k);
        }
        let text = |k: &str| {
            a.get(v, k).and_then(|x| match x {
                Val::None => None,
                Val::Str(_) => a.as_str(x).map(str::to_owned),
                x => Some(a.js_string(x)),
            })
        };
        let f = Frame {
            filename: text("filename"),
            line: a.get(v, "line").and_then(|x| a.num(x)),
            name: text("name"),
            fx_node_name: text("fx_node_name"),
            fx_node_op: text("fx_node_op"),
            fx_node_target: text("fx_node_target"),
            fx_original_trace: text("fx_original_trace"),
        };
        self.frames.push(f);
        let id = self.frames.len() as u32 - 1;
        self.frame_of.insert(v, id);
        id
    }

    /// A list of frames, interned: equal ids are the same frames in the same order.
    fn stack(&mut self, v: Option<Val>) -> u32 {
        let Some(v) = v else { return 0 };
        let Some(st) = self.a.storage(v) else { return 0 };
        if let Some(&i) = self.stack_of_list.get(&st) {
            return i;
        }
        let i = self.stack_of_items(v);
        self.stack_of_list.insert(st, i);
        i
    }

    fn stack_of_items(&mut self, v: Val) -> u32 {
        let ids: Vec<u32> = self.a.items(v).to_vec().into_iter().map(|f| self.frame(f)).collect();
        if ids.is_empty() {
            return 0;
        }
        if let Some(&i) = self.stack_of.get(&ids) {
            return i;
        }
        self.stacks.push(ids.clone());
        self.stack_of.insert(ids, self.stacks.len() as u32 - 1);
        self.stacks.len() as u32 - 1
    }

    fn forward(&mut self, v: Option<Val>) -> Option<u32> {
        let v = v?;
        let st = self.a.storage(v)?;
        if let Some(&i) = self.fwd_of_list.get(&st) {
            return Some(i);
        }
        let i = self.forward_items(v);
        self.fwd_of_list.insert(st, i);
        Some(i)
    }

    fn forward_items(&mut self, v: Val) -> u32 {
        let lines: Vec<String> = self.a.items(v).iter().map(|x| self.a.js_string(*x)).collect();
        if let Some(&i) = self.fwd_of.get(&lines) {
            return i;
        }
        self.fwd.push(lines.clone());
        self.fwd_of.insert(lines, self.fwd.len() as u32 - 1);
        self.fwd.len() as u32 - 1
    }

    fn int(&self, v: Option<Val>) -> Option<i64> {
        v.and_then(|x| self.a.int(x).or_else(|| self.a.num(x).map(|f| f as i64)))
    }

    fn field(&mut self, k: Val) -> Field {
        if let Some(&f) = self.field_of.get(&k) {
            return f;
        }
        let f = match self.a.key_string(k).as_str() {
            "action" => Field::Action,
            "addr" => Field::Addr,
            "size" => Field::Size,
            "stream" => Field::Stream,
            "time_us" => Field::Time,
            "frames" => Field::Frames,
            "user_metadata" => Field::Meta,
            "compile_context" => Field::Compile,
            "internal_metadata" => Field::Internal,
            "forward_frames" => Field::Forward,
            "pool_id" => Field::Pool,
            "device_free" => Field::DeviceFree,
            _ => Field::Other,
        };
        self.field_of.insert(k, f);
        f
    }

    fn action(&mut self, x: Val) -> Act {
        if let Some(&a) = self.act_of.get(&x) {
            return a;
        }
        let s = self.a.js_string(x);
        let act = match ACTS.iter().find(|y| y.0 == s) {
            Some(y) => y.1,
            None => Act::Other(self.intern(&s)),
        };
        if matches!(x, Val::Str(_) | Val::None) {
            self.act_of.insert(x, act);
        }
        act
    }

    /// `_set_memory_metadata` accepts a dict, which torch has stored both as the
    /// dict and as its JSON: make it the string the user wrote, once.
    fn meta(&mut self, x: Val) -> u32 {
        let a = self.a;
        match x {
            Val::None | Val::Set(_) => 0,
            Val::Str(_) => self.intern_val(x),
            Val::Dict(_) | Val::List(_) | Val::Bytes(_) => {
                let empty = match x {
                    Val::Dict(i) => a.dicts[i as usize].is_empty(),
                    Val::List(_) => a.items(x).is_empty(),
                    Val::Bytes(i) => a.bytes[i as usize].is_empty(),
                    _ => true,
                };
                if empty {
                    0
                } else {
                    let s = a.to_json(x);
                    self.intern(&s)
                }
            }
            x => {
                let s = a.js_string(x);
                self.intern(&s)
            }
        }
    }

    fn event(&mut self, v: Val) -> Event {
        let a = self.a;
        self.tally.events += 1;
        let mut e = Event {
            action: Act::Other(0),
            addr: None,
            size: None,
            stream: None,
            time_us: None,
            stack: 0,
            meta: 0,
            compile_context: None,
            internal: None,
            forward: None,
            pool: None,
            device_free: None,
        };
        for &(k, x) in a.entries(v) {
            self.key(2, k);
            let num = |x: Val| if x == Val::None { None } else { a.int(x).or_else(|| a.num(x).map(|f| f as i64)) };
            match self.field(k) {
                Field::Action => e.action = if x == Val::None { Act::Other(self.intern("null")) } else { self.action(x) },
                Field::Addr => e.addr = num(x),
                Field::Size => e.size = num(x),
                Field::Stream => e.stream = num(x),
                Field::Time => e.time_us = num(x),
                Field::DeviceFree => e.device_free = num(x),
                Field::Frames => e.stack = self.stack(Some(x)),
                Field::Meta => e.meta = self.meta(x),
                Field::Compile => e.compile_context = if let Val::Str(_) = x { Some(self.intern_val(x)) } else { None },
                Field::Internal => e.internal = if let Val::Str(_) = x { Some(self.intern_val(x)) } else { None },
                Field::Forward => e.forward = self.forward(Some(x)),
                Field::Pool => e.pool = if let Val::List(_) = x { Some(pool_key(a, Some(x))) } else { None },
                Field::Other => {}
            }
        }
        e
    }

    fn segment(&mut self, v: Val) -> Segment {
        let a = self.a;
        self.tally.segments += 1;
        for (k, _) in a.entries(v) {
            self.key(0, *k);
        }
        let total = self.int(a.get(v, "total_size")).unwrap_or(0);
        let base = self.int(a.get(v, "address")).unwrap_or(0);
        let mut offset = 0i64;
        let mut blocks = vec![];
        for (i, &b) in a.items(a.get(v, "blocks").unwrap_or(Val::None)).iter().enumerate() {
            self.tally.blocks += 1;
            for (k, _) in a.entries(b) {
                self.key(1, *k);
            }
            let size = self.int(a.get(b, "size")).unwrap_or(0);
            // Older snapshots omit block addresses; the blocks tile the segment in order.
            let address = self.int(a.get(b, "address").filter(|x| *x != Val::None)).unwrap_or(base + offset);
            let state = match a.get(b, "state").filter(|x| *x != Val::None) {
                None => State::Inactive,
                Some(x) => match a.js_string(x).as_str() {
                    "active_allocated" => State::Allocated,
                    "active_pending_free" => State::PendingFree,
                    "inactive" => State::Inactive,
                    s => State::Other(self.intern(s)),
                },
            };
            let stack = {
                let f = a.get(b, "frames");
                self.stack(f)
            };
            let forward = {
                let f = a.get(b, "forward_frames");
                self.forward(f).unwrap_or(0)
            };
            blocks.push(Block {
                index: i,
                address,
                offset: address - base,
                size,
                requested: self.int(a.get(b, "requested_size").filter(|x| *x != Val::None)).unwrap_or(size),
                state,
                active: matches!(state, State::Allocated | State::PendingFree),
                stack,
                forward,
                meta: 0,
                annotations: vec![],
                alloc_event: None,
            });
            offset += size;
        }
        let blocks_total: i64 = blocks.iter().map(|b| b.size).sum();
        let kind = match a.get(v, "segment_type").filter(|x| *x != Val::None) {
            Some(x) => a.js_string(x),
            None => "large".into(),
        };
        let stack = {
            let f = a.get(v, "frames");
            self.stack(f)
        };
        let forward = {
            let f = a.get(v, "forward_frames");
            self.forward(f).unwrap_or(0)
        };
        Segment {
            device: self.int(a.get(v, "device").filter(|x| *x != Val::None)).unwrap_or(0),
            address: base,
            total_size: total,
            // Trust the blocks over the header's own counters.
            allocated_size: blocks.iter().filter(|b| b.state == State::Allocated).map(|b| b.size).sum(),
            active_size: blocks.iter().filter(|b| b.active).map(|b| b.size).sum(),
            requested_size: blocks.iter().filter(|b| b.active).map(|b| b.requested).sum(),
            stream: self.int(a.get(v, "stream").filter(|x| *x != Val::None)).unwrap_or(0),
            stream_name: String::new(),
            kind,
            pool: pool_key(a, a.get(v, "segment_pool_id")),
            is_expandable: truthy(a, a.get(v, "is_expandable")),
            stack,
            forward,
            blocks,
            unaccounted: (total - blocks_total).max(0),
            alloc_index: -1,
            meta: 0,
            alloc_event: None,
        }
    }
}

/// `(a, b)` from a pool id; anything else is the default pool.
fn pool_key(a: &Arena, v: Option<Val>) -> PoolKey {
    match v {
        Some(l @ Val::List(_)) if a.items(l).len() == 2 => {
            let x = a.items(l);
            let n = |v: Val| a.num(v).map_or(0, |f| f as i64);
            PoolKey(n(x[0]), n(x[1]))
        }
        _ => DEFAULT_POOL,
    }
}

/// Decode and read a snapshot file's bytes.
pub fn parse(buf: &[u8]) -> Result<Snapshot> {
    let mut a = Arena::default();
    let (raw, format) = crate::mem::decode::decode(buf, &mut a)?;
    read(a, raw, format, buf.len() as u64)
}

/// The tables the model refers into, once the file's values are gone.
struct T {
    frames: Vec<Frame>,
    stacks: Vec<Vec<u32>>,
    strs: Vec<String>,
}

/// Read the decoded values as a snapshot. The values are dropped as soon as
/// they are read, before the model is built from them.
pub fn read(arena: Arena, raw: Val, format: Format, bytes: u64) -> Result<Snapshot> {
    let a = &arena;
    let segs_v = a.get(raw, "segments");
    if !matches!(segs_v, Some(Val::List(_))) {
        bail!(
            "This file decoded, but it is not a memory snapshot: no \"segments\" list. Expected the output of torch.cuda.memory._dump_snapshot(), or torch.cuda.memory._snapshot() saved as JSON."
        );
    }
    let mut r = Reader {
        a,
        frames: vec![],
        frame_of: FxMap::default(),
        stacks: vec![vec![]],
        stack_of: FxMap::default(),
        stack_of_list: FxMap::default(),
        strs: vec![String::new()],
        str_of: FxMap::from_iter([(String::new(), 0)]),
        str_of_val: FxMap::default(),
        fwd: vec![vec![]],
        fwd_of: FxMap::default(),
        fwd_of_list: FxMap::default(),
        field_of: FxMap::default(),
        act_of: FxMap::default(),
        tally: Tally::default(),
        keys: Default::default(),
        key_at: Default::default(),
    };
    for (k, _) in a.entries(raw) {
        bump(&mut r.tally.top, &a.key_string(*k));
    }

    let traces: Vec<Vec<Event>> = match a.get(raw, "device_traces") {
        Some(t @ Val::List(_)) => a
            .items(t)
            .iter()
            .map(|&tr| match tr {
                Val::List(_) => a.items(tr).iter().map(|&e| r.event(e)).collect(),
                _ => vec![],
            })
            .collect(),
        _ => vec![],
    };
    let all_segs: Vec<Segment> = a.items(segs_v.unwrap()).iter().map(|&s| r.segment(s)).collect();

    let allocator_settings = a
        .get(raw, "allocator_settings")
        .filter(|v| *v != Val::None)
        .map(|v| a.entries(v).iter().map(|(k, x)| (a.key_string(*k), format_setting(a, *x))).collect::<Vec<_>>());
    let mut tally = std::mem::take(&mut r.tally);
    tally.segment_keys = r.key_names(0);
    tally.block_keys = r.key_names(1);
    tally.event_keys = r.key_names(2);
    tally.frame_keys = r.key_names(3);
    tally.stacks = r.stacks.len() as u64 - 1;
    let fwd = std::mem::take(&mut r.fwd);
    let r = T { frames: r.frames, stacks: r.stacks, strs: r.strs };
    drop(arena);
    let mut traces = traces;

    let mut ids: Vec<i64> = all_segs.iter().map(|s| s.device).collect();
    for (i, t) in traces.iter().enumerate() {
        if !t.is_empty() {
            ids.push(i as i64);
        }
    }
    if ids.is_empty() {
        ids.push(0);
    }
    ids.sort();
    ids.dedup();

    let mut devices = vec![];
    for id in ids {
        let mut segments: Vec<Segment> = all_segs.iter().filter(|s| s.device == id).cloned().collect();
        segments.sort_by_key(|s| s.address);
        name_streams(&mut segments);
        let events: Vec<Event> = if id >= 0 { traces.get_mut(id as usize).map(std::mem::take).unwrap_or_default() } else { vec![] };
        let has_metadata = attach_metadata(&events, &mut segments);
        let all: Vec<u32> = (0..events.len() as u32).collect();
        let segs: Vec<usize> = (0..segments.len()).collect();
        let mut d = Device {
            id,
            stats: stats(&segments, &segs),
            timeline: timeline(&events, all, 0, &r.strs),
            blame: blame(&r, &segments, &segs),
            events,
            segments,
            pools: vec![],
            has_metadata,
        };
        d.pools = pools(&r, &mut d);
        devices.push(d);
    }

    let has_any_trace = devices.iter().any(|d| d.timeline.has_trace);
    Ok(Snapshot { format, bytes, frames: r.frames, stacks: r.stacks, strs: r.strs, fwd, devices, allocator_settings, has_any_trace, tally })
}

/// A setting as memory viz writes it. Maps (roundup_power2_divisions is one
/// per power of two) show only what was set, so a default reads as one.
fn format_setting(a: &Arena, v: Val) -> String {
    match v {
        Val::Bool(true) => "true".into(),
        Val::Bool(false) => "false".into(),
        Val::None => "—".into(),
        Val::Str(_) if a.as_str(v) == Some("") => "—".into(),
        Val::Dict(_) | Val::List(_) => {
            let pairs: Vec<(String, Val)> = match v {
                Val::Dict(_) => a.entries(v).iter().map(|(k, x)| (a.key_string(*k), *x)).collect(),
                _ => a.items(v).iter().enumerate().map(|(i, x)| (i.to_string(), *x)).collect(),
            };
            let set: Vec<String> = pairs
                .into_iter()
                .filter(|(_, x)| !matches!(x, Val::None | Val::Bool(false)) && a.num(*x) != Some(0.0) && a.as_str(*x) != Some(""))
                .map(|(k, x)| format!("{k}: {}", format_setting(a, x)))
                .collect();
            if set.is_empty() { "—".into() } else { set.join(", ") }
        }
        _ => a.js_string(v),
    }
}

/// Side streams by number, in address order: a cudaStream_t handle is a host
/// pointer nobody can compare by eye.
fn name_streams(segments: &mut [Segment]) {
    let mut side: Vec<i64> = segments.iter().map(|s| s.stream).filter(|&s| s != 0).collect();
    side.sort();
    side.dedup();
    for s in segments.iter_mut() {
        s.stream_name = if s.stream == 0 {
            "default stream".into()
        } else {
            format!("side stream {}", side.iter().position(|&x| x == s.stream).unwrap() + 1)
        };
    }
}

/// Carry user_metadata from the trace onto what is alive at the snapshot.
/// Segments and blocks have none of their own, so replay the trace: a live
/// block's is the one on the alloc that made it, plus any annotate events
/// since; a segment's is the one on its segment_alloc.
fn attach_metadata(trace: &[Event], segments: &mut [Segment]) -> bool {
    struct Live {
        meta: u32,
        notes: Vec<(u32, u32)>,
        event: u32,
    }
    let mut live: HashMap<Option<i64>, Live> = HashMap::new();
    let mut seg_meta: HashMap<Option<i64>, (u32, u32)> = HashMap::new();
    let mut any = false;
    for (i, e) in trace.iter().enumerate() {
        if e.meta != 0 {
            any = true;
        }
        match e.action {
            Act::Alloc => {
                live.insert(e.addr, Live { meta: e.meta, notes: vec![], event: i as u32 });
            }
            Act::FreeCompleted => {
                live.remove(&e.addr);
            }
            Act::Annotate => {
                if let Some(b) = live.get_mut(&e.addr) {
                    b.notes.push((e.meta, e.stack));
                }
            }
            Act::SegmentAlloc | Act::SegmentMap => {
                seg_meta.insert(e.addr, (e.meta, i as u32));
            }
            Act::SegmentFree | Act::SegmentUnmap => {
                seg_meta.remove(&e.addr);
            }
            _ => {}
        }
    }
    for seg in segments.iter_mut() {
        let sm = seg_meta.get(&Some(seg.address));
        seg.meta = sm.map_or(0, |x| x.0);
        seg.alloc_event = sm.map(|x| x.1);
        for b in seg.blocks.iter_mut() {
            let m = if b.active { live.get(&Some(b.address)) } else { None };
            b.meta = m.map_or(0, |x| x.meta);
            b.annotations = m.map(|x| x.notes.clone()).unwrap_or_default();
            b.alloc_event = m.map(|x| x.event);
        }
    }
    any
}

/// The end-state numbers for some segments (a device, or one pool of it).
pub fn stats(all: &[Segment], segs: &[usize]) -> Stats {
    let mut s = Stats::default();
    for &k in segs {
        let seg = &all[k];
        s.reserved += seg.total_size;
        s.allocated += seg.allocated_size;
        s.active += seg.active_size;
        s.requested += seg.requested_size;
        if seg.kind == "small" {
            s.small_segments += 1
        } else {
            s.large_segments += 1
        }
        if seg.is_expandable {
            s.expandable_segments += 1;
        }
        for b in &seg.blocks {
            if b.active {
                s.active_blocks += 1;
            } else {
                s.free_blocks += 1;
                s.free_bytes += b.size;
                s.free_sizes.push(b.size);
                if b.size > s.largest_free_block {
                    s.largest_free_block = b.size;
                }
            }
        }
    }
    // Two kinds of waste with different fixes. Internal: a live block bigger
    // than the tensor in it (rounding). External: free bytes inside reserved
    // segments (expandable_segments, max_split_size, fewer size classes).
    s.internal_waste = s.active - s.requested;
    s.external_free = s.reserved - s.active;
    s.segment_count = segs.len() as i64;
    s.fragmentation = if s.external_free > 0 { 1.0 - s.largest_free_block as f64 / s.external_free as f64 } else { 0.0 };
    s.utilisation = if s.reserved > 0 { s.active as f64 / s.reserved as f64 } else { 0.0 };
    s
}

/// Replay a trace for memory over time. A ring buffer that wrapped starts
/// mid-run, so the running totals can go negative (frees of allocations it
/// never saw); the series is lifted by the deepest dip and marked truncated,
/// rather than clamped.
pub fn timeline(events: &[Event], idx: Vec<u32>, base_reserved: i64, strs: &[String]) -> Timeline {
    if idx.is_empty() {
        return Timeline { has_trace: false, events: idx, ..Default::default() };
    }
    let mut t = Timeline { has_trace: true, ..Default::default() };
    let mut counts: Vec<(Act, u64)> = vec![];
    let (mut allocated, mut reserved) = (0i64, base_reserved);
    let (mut min_a, mut min_r) = (0i64, 0i64);
    let (mut peak_a, mut peak_r) = (0i64, reserved);
    let (mut t0, mut t_last) = (None, None);
    for (i, &k) in idx.iter().enumerate() {
        let e = &events[k as usize];
        let size = e.size0();
        match counts.iter_mut().find(|c| c.0 == e.action) {
            Some(c) => c.1 += 1,
            None => counts.push((e.action, 1)),
        }
        if let Some(tu) = e.time_us {
            if t0.is_none() {
                t0 = Some(tu);
            }
            t_last = Some(tu);
        }
        match e.action {
            Act::Alloc => {
                allocated += size;
                peak_a = peak_a.max(allocated);
            }
            // free_requested is the tensor dying, free_completed the block coming
            // back to the pool. Counting both would double every free.
            Act::FreeCompleted => {
                allocated -= size;
                min_a = min_a.min(allocated);
            }
            Act::SegmentAlloc => {
                reserved += size;
                peak_r = peak_r.max(reserved);
            }
            Act::SegmentFree => {
                reserved -= size;
                min_r = min_r.min(reserved);
            }
            Act::Oom => t.ooms.push(Oom { index: i, size, device_free: e.device_free, time_us: e.time_us, stack: e.stack, event: k }),
            _ => {}
        }
    }
    t.truncated = min_a < 0 || min_r < 0;
    t.peak_allocated = peak_a - min_a;
    t.peak_reserved = peak_r - min_r;
    t.duration_us = match (t0, t_last) {
        (Some(a), Some(b)) => b - a,
        _ => 0,
    };
    t.events = idx;
    t.counts = counts.into_iter().map(|(a, n)| (act_name(a, strs), n)).collect();
    t
}

/// An action as the trace wrote it.
pub fn act_name(a: Act, strs: &[String]) -> String {
    match a {
        Act::Other(0) => "undefined".into(),
        Act::Other(s) => strs[s as usize].clone(),
        a => ACTS.iter().find(|x| x.1 == a).unwrap().0.into(),
    }
}

/// Who holds the memory alive at the snapshot, by the line that allocated it.
fn blame(r: &T, all: &[Segment], segs: &[usize]) -> Vec<Group> {
    let stack = |id: u32| -> Vec<&Frame> { r.stacks[id as usize].iter().map(|&f| &r.frames[f as usize]).collect() };
    let mut groups: Vec<Group> = vec![];
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut key_of: HashMap<u32, (String, Option<u32>)> = HashMap::new();
    for &k in segs {
        for b in all[k].blocks.iter().filter(|b| b.active) {
            let (key, frame) = key_of
                .entry(b.stack)
                .or_insert_with(|| {
                    let fs = stack(b.stack);
                    let pos = frames::blame_pos(&fs);
                    (frames::key(pos.map(|p| fs[p])), pos.map(|p| r.stacks[b.stack as usize][p]))
                })
                .clone();
            let gi = match at.get(&key) {
                Some(&g) => g,
                None => {
                    groups.push(Group {
                        key: key.clone(),
                        frame,
                        label: frames::label(frame.map(|f| &r.frames[f as usize])),
                        bytes: 0,
                        requested: 0,
                        count: 0,
                        stack: b.stack,
                        largest: 0,
                        metadata: vec![],
                    });
                    at.insert(key, groups.len() - 1);
                    groups.len() - 1
                }
            };
            let g = &mut groups[gi];
            g.bytes += b.size;
            g.requested += b.requested;
            g.count += 1;
            g.largest = g.largest.max(b.size);
            if b.meta != 0 {
                match g.metadata.iter_mut().find(|m| m.0 == b.meta) {
                    Some(m) => m.1 += b.size,
                    None => g.metadata.push((b.meta, b.size)),
                }
            }
        }
    }
    groups.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    groups
}

// ---- pools -------------------------------------------------------------------

/// One view per pool, each with its own segments, numbers, blame and timeline.
/// Empty when the default pool is the only one: nothing to choose between.
fn pools(r: &T, d: &mut Device) -> Vec<Pool> {
    let mut by_key: Vec<(PoolKey, Vec<usize>)> = vec![];
    for (i, s) in d.segments.iter().enumerate() {
        match by_key.iter_mut().find(|x| x.0 == s.pool) {
            Some(x) => x.1.push(i),
            None => by_key.push((s.pool, vec![i])),
        }
    }
    if by_key.is_empty() || (by_key.len() == 1 && by_key[0].0 == DEFAULT_POOL) {
        return vec![];
    }
    let (owner, exact) = attribute_trace(&d.events, &mut d.segments);
    let mut out = vec![];
    for (key, segs) in by_key {
        let events: Vec<u32> = (0..d.events.len())
            .filter(|&i| owner[i] == Some(key) || (!exact && key == DEFAULT_POOL && owner[i].is_none()))
            .map(|i| i as u32)
            .collect();
        let cls = classify(r, key, &d.segments, &segs, &d.events, &events);
        let base: i64 = segs.iter().filter(|&&k| d.segments[k].alloc_index < 0).map(|&k| d.segments[k].total_size).sum();
        let mut p = Pool {
            key,
            kind: cls.0,
            label: cls.1.into(),
            kind_label: cls.1.into(),
            name: None,
            origin: cls.2,
            evidence: cls.3,
            metadata: vec![],
            stats: stats(&d.segments, &segs),
            blame: blame(r, &d.segments, &segs),
            timeline: timeline(&d.events, events.clone(), base, &r.strs),
            exact_trace: exact,
            attribution_note: if key == DEFAULT_POOL && !exact {
                Some("Events in segments that were released before the snapshot are counted here: the trace does not say which pool those belonged to.".into())
            } else {
                None
            },
            segs,
        };
        name_from_metadata(r, &mut p, &d.segments, &d.events, &events);
        out.push(p);
    }
    out.sort_by(|a, b| {
        if a.key == DEFAULT_POOL {
            std::cmp::Ordering::Less
        } else if b.key == DEFAULT_POOL {
            std::cmp::Ordering::Greater
        } else {
            b.stats.reserved.cmp(&a.stats.reserved)
        }
    });
    out
}

/// Which pool each event belongs to, or None when no surviving segment explains
/// it. Newer torch stamps every event with its pool. Older traces carry only an
/// address, so an event is placed inside a segment still alive at the snapshot,
/// and only after that segment's own segment_alloc.
fn attribute_trace(trace: &[Event], segments: &mut [Segment]) -> (Vec<Option<PoolKey>>, bool) {
    let mut owner = vec![None; trace.len()];
    let exact = !trace.is_empty() && trace.iter().all(|e| e.pool.is_some() || matches!(e.action, Act::Oom | Act::Snapshot));
    if trace.is_empty() || segments.is_empty() {
        return (owner, exact);
    }
    let mut last: HashMap<Option<i64>, usize> = HashMap::new();
    for (i, e) in trace.iter().enumerate() {
        if matches!(e.action, Act::SegmentAlloc | Act::SegmentMap) {
            last.insert(e.addr, i);
        }
    }
    for s in segments.iter_mut() {
        s.alloc_index = last.get(&Some(s.address)).map_or(-1, |&i| i as i64);
    }
    if exact {
        for (i, e) in trace.iter().enumerate() {
            owner[i] = e.pool;
        }
        return (owner, exact);
    }
    for (i, e) in trace.iter().enumerate() {
        let Some(addr) = e.addr else { continue };
        if let Some(k) = find_segment(segments, addr)
            && i as i64 >= segments[k].alloc_index
        {
            owner[i] = Some(segments[k].pool);
        }
    }
    (owner, exact)
}

/// The segment holding an address, by binary search: segments are sorted by
/// address and do not overlap.
pub fn find_segment(segments: &[Segment], addr: i64) -> Option<usize> {
    let (mut lo, mut hi) = (0i64, segments.len() as i64 - 1);
    while lo <= hi {
        let mid = (lo + hi) >> 1;
        let s = &segments[mid as usize];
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

/// What made a pool, as far as the snapshot can tell, and the evidence for it.
/// The id says some of it: torch numbers a graph's own private pool (N, 0), and
/// every user-made pool (0, N). Past that it is read off the stacks, and the
/// evidence says when it is a guess.
fn classify(
    r: &T,
    key: PoolKey,
    all: &[Segment],
    segs: &[usize],
    events: &[Event],
    idx: &[u32],
) -> (PoolKind, &'static str, String, String) {
    let PoolKey(a, b) = key;
    if key == DEFAULT_POOL {
        return (
            PoolKind::Default,
            "Default pool",
            "The caching allocator's ordinary pool: every allocation not routed anywhere else.".into(),
            "pool id (0, 0)".into(),
        );
    }
    if a > 0 && b == 0 {
        return (
            PoolKind::Graph,
            "CUDA graph pool",
            "The private pool of one torch.cuda.graph capture made without pool=. Nothing else can allocate from it.".into(),
            format!("pool id ({a}, 0): torch numbers capture-private pools this way"),
        );
    }
    let mut stacks: Vec<u32> = vec![];
    for &k in segs {
        stacks.extend(all[k].blocks.iter().filter(|b| b.active).map(|b| b.stack));
    }
    stacks.extend(idx.iter().map(|&i| &events[i as usize]).filter(|e| e.action == Act::Alloc).map(|e| e.stack));
    let any = |test: &dyn Fn(&Frame) -> bool| stacks.iter().any(|&s| r.stacks[s as usize].iter().any(|&f| test(&r.frames[f as usize])));
    let trees = regex::Regex::new(r"torch/_inductor/cudagraph_trees\.py$").unwrap();
    let symm = regex::Regex::new(r"_symmetric_memory|symm_mem").unwrap();
    if any(&|f| trees.is_match(f.filename.as_deref().unwrap_or(""))) {
        return (
            PoolKind::Graph,
            "CUDA graph pool",
            "Shared by the graphs torch.compile(mode=\"reduce-overhead\") recorded. Cudagraph trees put every graph in one pool so they can reuse each other's memory.".into(),
            "allocated from torch/_inductor/cudagraph_trees.py".into(),
        );
    }
    if any(&|f| symm.is_match(&format!("{} {}", f.filename.as_deref().unwrap_or(""), f.name.as_deref().unwrap_or("")))) {
        return (
            PoolKind::Symmetric,
            "Symmetric memory pool",
            "Buffers from torch.distributed._symmetric_memory, mapped so peer GPUs can address them directly.".into(),
            "allocated from torch.distributed._symmetric_memory".into(),
        );
    }
    // Graph capture runs on a side stream, so a user pool whose every segment
    // is on one is very likely a shared graph pool. Likely, not certain.
    if segs.iter().all(|&k| all[k].stream != 0) {
        return (
            PoolKind::Graph,
            "CUDA graph pool",
            "Most likely shared between graphs via torch.cuda.graph_pool_handle().".into(),
            format!("pool id (0, {b}) with every segment on a side stream, where graph capture runs -- inferred, not recorded"),
        );
    }
    (
        PoolKind::MemPool,
        "MemPool",
        "A torch.cuda.MemPool. Symmetric-memory and NCCL-registered pools (MemPool(allocator, symmetric=True)) look exactly like this in a snapshot.".into(),
        format!("pool id (0, {b}): user-created; the snapshot does not record which allocator backs it"),
    )
}

/// A short name out of a metadata string: the `pool` or `name` field of a JSON
/// object, as `_set_memory_metadata({"pool": ...})` writes it.
pub fn metadata_name(meta: &str) -> Option<String> {
    if !meta.starts_with('{') {
        return None;
    }
    let o: serde_json::Value = serde_json::from_str(meta).ok()?;
    let v = match o.get("pool") {
        Some(serde_json::Value::Null) | None => o.get("name"),
        p => p,
    }?;
    v.as_str().filter(|s| !s.is_empty()).map(str::to_owned)
}

/// A pool the user labelled with `_set_memory_metadata({"pool": "kv-cache"})`:
/// the most common such name on its segment_allocs, else its allocs.
fn name_from_metadata(r: &T, p: &mut Pool, all: &[Segment], events: &[Event], idx: &[u32]) {
    let tally = |pred: &dyn Fn(Act) -> bool| {
        let mut m: Vec<(u32, u64)> = vec![];
        for &i in idx {
            let e = &events[i as usize];
            if pred(e.action) && e.meta != 0 {
                match m.iter_mut().find(|x| x.0 == e.meta) {
                    Some(x) => x.1 += 1,
                    None => m.push((e.meta, 1)),
                }
            }
        }
        m
    };
    let mut every = tally(&|a| matches!(a, Act::Alloc | Act::SegmentAlloc | Act::SegmentMap));
    for &k in &p.segs {
        let m = all[k].meta;
        if m != 0 && !every.iter().any(|x| x.0 == m) {
            every.push((m, 1));
        }
    }
    let mut sorted = every.clone();
    sorted.sort_by(|a, b| b.1.cmp(&a.1));
    p.metadata = sorted.iter().map(|(t, n)| (r.strs[*t as usize].clone(), *n)).collect();
    let pick = |m: &[(u32, u64)]| {
        let mut best: Option<(String, String)> = None;
        let mut best_n = 0;
        for (t, n) in m {
            let text = &r.strs[*t as usize];
            if let Some(name) = metadata_name(text)
                && *n > best_n
            {
                best = Some((name, text.clone()));
                best_n = *n;
            }
        }
        best
    };
    let named = pick(&tally(&|a| matches!(a, Act::SegmentAlloc | Act::SegmentMap))).or_else(|| pick(&every));
    if let Some((name, text)) = named {
        p.label = format!("{name} · {}", p.kind_label);
        p.evidence = format!("{}; named by user_metadata {text}", p.evidence);
        p.name = Some(name);
    }
}
