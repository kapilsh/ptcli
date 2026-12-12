//! Questions asked of a parsed trace. Events are numbered by lane, then time
//! (see assemble.rs), so nearly all of these are binary searches. A port of
//! perfview's model.js; times are nanoseconds from the start of the trace.

use std::collections::HashMap;
use std::sync::{LazyLock, OnceLock};

use rayon::prelude::*;
use regex::Regex;
use serde_json::{Map, Value};

use crate::perf::assemble::Args;
use crate::perf::builder::{Counter, Mark, Thread, Wait};
use crate::perf::format::bytes;
use crate::perf::kinds::{GROUP_OF, Group, Kind, N_KINDS, g, is_comm_name, is_gpu_work, is_launch, is_wait_name, k};
use crate::perf::short::short_name;
use crate::perf::sniff::Format;

#[derive(Clone, Copy, Debug)]
pub struct Track {
    pub thread: u32,
    pub group: Group,
    pub lane: u32,
    pub lanes: u32,
    pub lo: u32,
    pub hi: u32,
}

pub struct Model {
    pub n: usize,
    /// ns from the first event's start to the last one's end
    pub span: i64,
    /// where 0 is in the file's own times, ns
    pub t0: i64,
    pub ts: Vec<i64>,
    pub dur: Vec<i64>,
    pub cum: Vec<i64>,
    pub self_time: Vec<i64>,
    pub by_time: Vec<u32>,
    pub name: Vec<u32>,
    pub kind: Vec<Kind>,
    pub refs: Vec<u32>,
    pub arg_off: Vec<u64>,
    pub arg_len: Vec<u32>,
    pub names: Vec<String>,
    pub threads: Vec<Thread>,
    pub tracks: Vec<Track>,
    pub lane_start: Vec<u32>,
    /// ns since 1970 of time 0, if the trace says
    pub wall_start: Option<i64>,
    pub counters: Vec<Counter>,
    pub alloc_bytes: Vec<f64>,
    pub alloc_device: Vec<i32>,
    pub wait_from: Vec<Wait>,
    pub wait_to: Vec<Wait>,
    pub marks: Vec<Mark>,
    pub meta: Map<String, Value>,
    pub warnings: Vec<String>,
    pub tally: Vec<(String, u64)>,
    pub format: Format,
    pub args: Args,
    pub cache: Cache,
}

/// What has been worked out, once per trace. Nothing here is filled with rayon:
/// a worker that blocks on a lock another worker is filling can starve the work
/// that fills it.
#[derive(Default)]
pub struct Cache {
    launches: OnceLock<HashMap<u32, u32>>,
    launched: OnceLock<HashMap<u32, Vec<u32>>>,
    ranges: OnceLock<HashMap<u32, u32>>,
    devices: OnceLock<Vec<Device>>,
    steps: OnceLock<Vec<Step>>,
    short: OnceLock<Vec<String>>,
    autograd: OnceLock<(HashMap<u32, u32>, HashMap<u32, u32>)>,
    order: OnceLock<(HashMap<u32, Vec<u32>>, HashMap<u32, Vec<u32>>)>,
    comm: OnceLock<Vec<bool>>,
    wait: OnceLock<Vec<bool>>,
}

/// First i in [lo, hi) with a[i] >= v.
#[inline]
pub fn lower_bound(a: &[i64], v: i64, lo: usize, hi: usize) -> usize {
    lo + a[lo..hi].partition_point(|&x| x < v)
}

/// A GPU: when it was running anything, as merged intervals.
pub struct Device {
    pub id: i64,
    pub start: Vec<i64>,
    pub end: Vec<i64>,
    pub cum: Vec<i64>,
}

impl Device {
    /// ns the device was busy between a and b.
    pub fn busy_in(&self, a: i64, b: i64) -> i64 {
        let up_to = |t: i64| {
            let i = self.start.partition_point(|&s| s < t);
            if i == 0 { 0 } else { self.cum[i] - (self.end[i - 1] - t).max(0) }
        };
        (up_to(b) - up_to(a)).max(0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub step: u64,
    pub i: usize,
    pub start: i64,
    pub end: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct Gap {
    pub start: i64,
    pub end: i64,
    /// the innermost thing on the main thread that covers most of it
    pub cause: Option<usize>,
}

/// One row of a table: events of one name.
#[derive(Clone, Debug, Default)]
pub struct Row {
    pub id: u32,
    pub count: u64,
    pub total: i64,
    pub self_time: i64,
    pub max: i64,
    pub gpu: i64,
    pub mem: f64,
    pub cpu_mem: f64,
    pub longest: usize,
}

/// Stretches of time to count events in: an event counts, whole, if it starts in one.
#[derive(Clone, Debug)]
pub struct Windows(pub Vec<(i64, i64)>);

impl Windows {
    pub fn all() -> Self {
        Windows(vec![(i64::MIN, i64::MAX)])
    }
    #[inline]
    pub fn has(&self, t: i64) -> bool {
        self.0.iter().any(|&(a, b)| t >= a && t < b)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn len(&self) -> i64 {
        self.0.iter().map(|&(a, b)| b.saturating_sub(a)).sum()
    }
    pub fn is_all(&self) -> bool {
        self.0.len() == 1 && self.0[0] == (i64::MIN, i64::MAX)
    }
}

/// The CPU-side tables, and which events each is made of.
pub const TABLE_OPS: &[Kind] = &[k::OP];
pub const TABLE_CALLS: &[Kind] = &[k::RUNTIME, k::DRIVER];
pub const TABLE_RANGES: &[Kind] = &[k::ANNOTATION];
pub const TABLE_MODULES: &[Kind] = &[k::MODULE];
pub const TABLE_PYTHON: &[Kind] = &[k::PYTHON];

static STEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^ProfilerStep[#*](\d+)$").unwrap());

impl Model {
    #[inline]
    pub fn end(&self, i: usize) -> i64 {
        self.ts[i] + self.dur[i]
    }
    #[inline]
    pub fn name_of(&self, i: usize) -> &str {
        &self.names[self.name[i] as usize]
    }
    pub fn lane(&self, l: usize) -> (usize, usize) {
        (self.lane_start[l] as usize, self.lane_start[l + 1] as usize)
    }

    pub fn short_names(&self) -> &[String] {
        self.cache.short.get_or_init(|| self.names.iter().map(|s| short_name(s)).collect())
    }
    pub fn short_id(&self, id: u32) -> &str {
        &self.short_names()[id as usize]
    }

    /// A name to show for event i.
    pub fn short(&self, i: usize) -> String {
        let b = if self.kind[i] == k::MEMORY && self.refs[i] != 0 { self.alloc_bytes[self.refs[i] as usize - 1] } else { 0.0 };
        if b != 0.0 && self.is_out_of_memory(i) {
            return format!("out of memory: {} asked for", bytes(b));
        }
        if b != 0.0 {
            return format!("{} {}", if b > 0.0 { "allocate" } else { "free" }, bytes(b.abs()));
        }
        self.short_id(self.name[i]).to_owned()
    }

    /// An allocation that failed. PyTorch records one when it raises OutOfMemoryError.
    pub fn is_out_of_memory(&self, i: usize) -> bool {
        self.kind[i] == k::MEMORY && self.name_of(i) == "[OutOfMemory]"
    }

    pub fn out_of_memory(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .tracks
            .iter()
            .filter(|t| t.group == g::MEMORY)
            .flat_map(|t| t.lo as usize..t.hi as usize)
            .filter(|&i| self.is_out_of_memory(i))
            .collect();
        out.sort_by_key(|&i| self.ts[i]);
        out
    }

    /// The track an event is on.
    pub fn track_of(&self, i: usize) -> &Track {
        let k = self.tracks.partition_point(|t| t.lo as usize <= i);
        &self.tracks[k - 1]
    }

    pub fn lane_of(&self, i: usize) -> usize {
        let t = self.track_of(i);
        let mut l = t.lane as usize;
        while self.lane_start[l + 1] as usize <= i {
            l += 1
        }
        l
    }

    /// The event running at a time on a lane. The time is doubled, so that the
    /// middle of an event is a whole number.
    pub fn event_at2(&self, lane: usize, t2: i64) -> Option<usize> {
        let (lo, hi) = self.lane(lane);
        let t = t2.div_euclid(2) + t2.rem_euclid(2); // rounded up
        let i = lower_bound(&self.ts, t, lo, hi);
        if t2 % 2 == 0 && i < hi && self.ts[i] == t {
            return Some(i);
        }
        if i > lo && self.end(i - 1) >= t { Some(i - 1) } else { None }
    }
    pub fn event_at(&self, lane: usize, t: i64) -> Option<usize> {
        self.event_at2(lane, t * 2)
    }
    #[inline]
    pub fn mid2(&self, i: usize) -> i64 {
        self.ts[i] * 2 + self.dur[i]
    }

    /// What encloses event i on its own track, outermost first.
    pub fn parents(&self, i: usize) -> Vec<usize> {
        let t = self.track_of(i);
        let lane = self.lane_of(i);
        let mid = self.mid2(i);
        (t.lane as usize..lane).filter_map(|l| self.event_at2(l, mid)).collect()
    }

    /// Everything a thread was doing around event i in some groups, longest first.
    pub fn context(&self, i: usize, groups: &[Group]) -> Vec<usize> {
        let own = *self.track_of(i);
        let mid = self.mid2(i);
        let mut out = self.parents(i);
        for t in &self.tracks {
            if t.thread != own.thread || t.group == own.group || !groups.contains(&t.group) {
                continue;
            }
            for l in t.lane..t.lane + t.lanes {
                if let Some(e) = self.event_at2(l as usize, mid)
                    && self.dur[e] >= self.dur[i]
                {
                    out.push(e)
                }
            }
        }
        out.sort_by(|&a, &b| self.dur[b].cmp(&self.dur[a]));
        out
    }

    /// The innermost event of a track at a time (doubled), and how deep it is.
    pub fn innermost(&self, t: &Track, t2: i64) -> Option<usize> {
        // Stacks nest, so lanes that have something at a time are the top few.
        let (mut lo, mut hi) = (0u32, t.lanes);
        let mut found = None;
        while lo < hi {
            let mid = (lo + hi) / 2;
            match self.event_at2((t.lane + mid) as usize, t2) {
                Some(e) => {
                    found = Some(e);
                    lo = mid + 1
                }
                None => hi = mid,
            }
        }
        found
    }

    // ---- links --------------------------------------------------------------

    /// correlation id -> the CPU call that has it.
    fn launches(&self) -> &HashMap<u32, u32> {
        self.cache.launches.get_or_init(|| {
            let mut out = HashMap::new();
            for t in self.tracks.iter().filter(|t| t.group == g::OP) {
                for i in t.lo..t.hi {
                    if self.refs[i as usize] != 0 && is_launch(self.kind[i as usize]) {
                        out.insert(self.refs[i as usize], i);
                    }
                }
            }
            out
        })
    }

    /// correlation id -> GPU work. A CUDA graph launch has many.
    pub fn launched(&self) -> &HashMap<u32, Vec<u32>> {
        self.cache.launched.get_or_init(|| {
            let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
            for t in self.tracks.iter().filter(|t| t.group == g::GPU) {
                for i in t.lo..t.hi {
                    let r = self.refs[i as usize];
                    if r != 0 {
                        out.entry(r).or_default().push(i);
                    }
                }
            }
            out
        })
    }

    /// External id -> the record_function range that has it.
    fn ranges(&self) -> &HashMap<u32, u32> {
        self.cache.ranges.get_or_init(|| {
            let mut out = HashMap::new();
            for t in self.tracks.iter().filter(|t| t.group == g::ANNOTATION) {
                for i in t.lo..t.hi {
                    if self.refs[i as usize] != 0 {
                        out.insert(self.refs[i as usize], i);
                    }
                }
            }
            out
        })
    }

    /// The CPU call that started GPU event i, or the CPU range a GPU one mirrors.
    pub fn launch_of(&self, i: usize) -> Option<usize> {
        let r = self.refs[i];
        if r == 0 {
            return None;
        }
        let map = if self.kind[i] == k::GPU_ANNOTATION { self.ranges() } else { self.launches() };
        map.get(&r).map(|&x| x as usize)
    }

    /// GPU work started by event i or by anything running inside it.
    pub fn work_of(&self, i: usize) -> Vec<usize> {
        if is_launch(self.kind[i]) {
            return self.launched().get(&self.refs[i]).map_or(vec![], |v| v.iter().map(|&x| x as usize).collect());
        }
        let t = *self.track_of(i);
        let end = self.end(i);
        let mut out = vec![];
        for u in self.tracks.iter().filter(|u| u.thread == t.thread && u.group == g::OP) {
            // An annotation or module covers whatever its thread's ops launched.
            for l in u.lane..u.lane + u.lanes {
                let (lo, hi) = self.lane(l as usize);
                let mut j = lower_bound(&self.ts, self.ts[i], lo, hi);
                while j < hi && self.ts[j] < end {
                    if is_launch(self.kind[j])
                        && let Some(w) = self.launched().get(&self.refs[j])
                    {
                        out.extend(w.iter().map(|&x| x as usize));
                    }
                    j += 1;
                }
            }
        }
        out.sort_by_key(|&x| self.ts[x]);
        out
    }

    /// The forward op of a backward one, and the other way about. As Kineto
    /// does it: of the ops sharing a sequence number, the forward one that
    /// started last and the backward one that ended first.
    pub fn partner_of(&self, i: usize) -> Option<usize> {
        if self.kind[i] != k::OP || self.refs[i] == 0 {
            return None;
        }
        let (fwd, bwd) = self.cache.autograd.get_or_init(|| {
            let (mut f, mut b): (HashMap<u32, u32>, HashMap<u32, u32>) = Default::default();
            for t in self.tracks.iter().filter(|t| t.group == g::OP) {
                for j in t.lo..t.hi {
                    let ju = j as usize;
                    if self.kind[ju] != k::OP || self.refs[ju] == 0 {
                        continue;
                    }
                    let seq = self.refs[ju] >> 1;
                    if self.refs[ju] & 1 == 1 {
                        match b.get(&seq) {
                            Some(&o) if self.end(ju) >= self.end(o as usize) => {}
                            _ => {
                                b.insert(seq, j);
                            }
                        }
                    } else {
                        match f.get(&seq) {
                            Some(&o) if self.ts[ju] < self.ts[o as usize] => {}
                            _ => {
                                f.insert(seq, j);
                            }
                        }
                    }
                }
            }
            (f, b)
        });
        let seq = self.refs[i] >> 1;
        let (a, b) = (*fwd.get(&seq)? as usize, *bwd.get(&seq)? as usize);
        if i == b {
            Some(a)
        } else if i == a {
            Some(b)
        } else {
            None
        }
    }

    /// What was recorded with event i, read back from the trace.
    pub fn args_of(&self, i: usize) -> Value {
        if self.arg_len[i] == 0 {
            return Value::Object(Map::new());
        }
        let text: &[u8] = match &self.args {
            Args::Trace(t) => t,
            Args::Written(v) => v,
        };
        let (a, b) = (self.arg_off[i] as usize, self.arg_off[i] as usize + self.arg_len[i] as usize);
        let s = String::from_utf8_lossy(&text[a..b.min(text.len())]);
        serde_json::from_str(&s).unwrap_or_else(|_| {
            // Kineto writes a bare nan or inf where a rate was divided by zero.
            static BARE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?i):\s*(-?(?:nan|inf(?:inity)?))\b"#).unwrap());
            serde_json::from_str(&BARE.replace_all(&s, r#":"$1""#)).unwrap_or_else(|_| serde_json::json!({ "args": s }))
        })
    }

    /// What a GPU sync (Stream Wait Event, Event Sync) waited for: the call
    /// that recorded the CUDA event, and the work that event follows, the last
    /// queued before it on the stream it was recorded on.
    pub fn waited_for(&self, i: usize, args: &Value) -> Option<(Option<usize>, Option<usize>, Value)> {
        let corr = args.get("wait_on_cuda_event_record_corr_id")?.as_f64()?;
        if self.kind[i] != k::SYNC || corr < 0.0 {
            return None;
        }
        let stream = args.get("wait_on_stream").cloned().unwrap_or(Value::Null);
        let pid = &self.threads[self.track_of(i).thread as usize].pid;
        let mut work: Option<usize> = None;
        for t in self.tracks.iter().filter(|t| t.group == g::GPU) {
            let th = &self.threads[t.thread as usize];
            if th.pid != *pid || stream.as_i64() != th.tid.num() {
                continue;
            }
            for j in t.lo as usize..t.hi as usize {
                let r = self.refs[j];
                if r != 0 && (r as f64) < corr && work.is_none_or(|w| r > self.refs[w]) {
                    work = Some(j)
                }
            }
        }
        Some((self.launches().get(&(corr as u32)).map(|&x| x as usize), work, stream))
    }

    /// What a kernel in a CUDA graph ran after and before, as the graph says.
    fn graph_order(&self) -> &(HashMap<u32, Vec<u32>>, HashMap<u32, Vec<u32>>) {
        self.cache.order.get_or_init(|| {
            let (mut after, mut before): (HashMap<u32, Vec<u32>>, HashMap<u32, Vec<u32>>) = Default::default();
            let gpu: HashMap<u32, Track> = self.tracks.iter().filter(|t| t.group == g::GPU).map(|t| (t.thread, *t)).collect();
            // Events of a thread that start, or end, at a time.
            let at = |thread: u32, time: i64, end: bool| -> Vec<usize> {
                let mut found = vec![];
                let Some(t) = gpu.get(&thread) else { return found };
                for l in t.lane..t.lane + t.lanes {
                    let (lo, hi) = self.lane(l as usize);
                    let mut i = lower_bound(&self.ts, time + 1, lo, hi);
                    while i > lo {
                        i -= 1;
                        let x = if end { self.end(i) } else { self.ts[i] };
                        if x < time {
                            break;
                        }
                        if x == time {
                            found.push(i)
                        }
                    }
                }
                found
            };
            let mut ended: HashMap<u64, Vec<usize>> = HashMap::new();
            for (k, w) in self.wait_from.iter().enumerate() {
                ended.entry(w.id).or_default().push(k);
            }
            for w in &self.wait_to {
                let to = at(w.thread, w.ts, false);
                for &f in ended.get(&w.id).map_or(&[][..], |v| v) {
                    let wf = self.wait_from[f];
                    let from = at(wf.thread, wf.ts, true);
                    // Both are of one launch of the graph, so they have its correlation id.
                    let Some(&i) = to.iter().find(|&&x| from.iter().any(|&y| y != x && self.refs[y] == self.refs[x])) else { continue };
                    let j = *from.iter().find(|&&y| y != i && self.refs[y] == self.refs[i]).unwrap();
                    after.entry(i as u32).or_default().push(j as u32);
                    before.entry(j as u32).or_default().push(i as u32);
                }
            }
            (after, before)
        })
    }
    pub fn ran_after(&self, i: usize) -> &[u32] {
        self.graph_order().0.get(&(i as u32)).map_or(&[], |v| v)
    }
    pub fn ran_before(&self, i: usize) -> &[u32] {
        self.graph_order().1.get(&(i as u32)).map_or(&[], |v| v)
    }

    // ---- GPU time -------------------------------------------------------------

    /// One entry per GPU: when it was running anything.
    pub fn devices(&self) -> &[Device] {
        self.cache.devices.get_or_init(|| {
            let mut by: std::collections::BTreeMap<i64, Vec<Track>> = Default::default();
            for t in self.tracks.iter().filter(|t| t.group == g::GPU) {
                by.entry(self.threads[t.thread as usize].device).or_default().push(*t);
            }
            by.into_iter()
                .map(|(id, tracks)| {
                    let mut ids: Vec<u32> = tracks.iter().flat_map(|t| t.lo..t.hi).collect();
                    ids.sort_by_key(|&i| self.ts[i as usize]);
                    let (mut start, mut end): (Vec<i64>, Vec<i64>) = (vec![], vec![]);
                    for &i in &ids {
                        let (a, b) = (self.ts[i as usize], self.end(i as usize));
                        match end.last_mut() {
                            Some(z) if a <= *z => *z = (*z).max(b),
                            _ => {
                                start.push(a);
                                end.push(b)
                            }
                        }
                    }
                    let mut cum = vec![0i64; start.len() + 1];
                    for i in 0..start.len() {
                        cum[i + 1] = cum[i] + end[i] - start[i];
                    }
                    Device { id, start, end, cum }
                })
                .collect()
        })
    }

    /// ProfilerStep#N ranges, in order.
    pub fn steps(&self) -> &[Step] {
        self.cache.steps.get_or_init(|| {
            let num: Vec<Option<u64>> = self.names.iter().map(|s| STEP.captures(s).and_then(|c| c[1].parse().ok())).collect();
            let mut out = vec![];
            for t in self.tracks.iter().filter(|t| t.group == g::ANNOTATION) {
                for i in t.lo as usize..t.hi as usize {
                    if let Some(s) = num[self.name[i] as usize] {
                        out.push(Step { step: s, i, start: self.ts[i], end: self.end(i) });
                    }
                }
            }
            out.sort_by_key(|s| s.start);
            out
        })
    }

    /// The longest stretches a GPU had nothing to run, each with the busiest
    /// explanation for it: the innermost thing on the main thread that covers
    /// most of the gap.
    pub fn idle_gaps(&self, d: &Device, limit: usize) -> Vec<Gap> {
        // Waiting for the first kernel, or after the last, is waiting too.
        let n = d.start.len();
        let mut gaps: Vec<Gap> = (0..=n)
            .map(|i| Gap { start: if i > 0 { d.end[i - 1] } else { 0 }, end: if i < n { d.start[i] } else { self.span }, cause: None })
            .collect();
        gaps.sort_by(|a, b| (b.end - b.start).cmp(&(a.end - a.start)));
        gaps.truncate(limit);
        for gp in &mut gaps {
            gp.cause = self.cause_of(gp.start, gp.end);
        }
        gaps
    }

    pub fn cause_of(&self, a: i64, b: i64) -> Option<usize> {
        let len = b - a;
        let steps: std::collections::HashSet<usize> = self.steps().iter().map(|s| s.i).collect(); // covers everything, explains nothing
        let mut best: Option<usize> = None;
        for t in &self.tracks {
            if !self.threads[t.thread as usize].main || t.group > g::OP {
                continue;
            }
            for l in t.lane..t.lane + t.lanes {
                let (lo, hi) = self.lane(l as usize);
                let mut i = lower_bound(&self.ts, a, lo, hi);
                if i > lo {
                    i -= 1
                }
                while i < hi && self.ts[i] < b {
                    let over = b.min(self.end(i)) - a.max(self.ts[i]);
                    if over as f64 >= len as f64 * 0.6 && !steps.contains(&i) && best.is_none_or(|x| self.dur[i] < self.dur[x]) {
                        best = Some(i)
                    }
                    i += 1;
                }
            }
        }
        best
    }

    // ---- tables ---------------------------------------------------------------

    /// Rows, by name id, of the events of `wanted` kinds that start in the windows.
    fn tally(&self, tracks: &[Track], wanted: &[bool; N_KINDS], w: &Windows) -> Vec<Option<Row>> {
        let mut by: Vec<Option<Row>> = vec![None; self.names.len()];
        for t in tracks {
            for i in t.lo as usize..t.hi as usize {
                if !wanted[self.kind[i] as usize] || !w.has(self.ts[i]) {
                    continue;
                }
                let id = self.name[i];
                let r = by[id as usize].get_or_insert_with(|| Row { id, ..Default::default() });
                r.count += 1;
                r.total += self.dur[i];
                r.self_time += self.self_time[i];
                if self.dur[i] >= r.max {
                    r.max = self.dur[i];
                    r.longest = i;
                }
            }
        }
        by
    }

    /// GPU work by name. An event counts, whole, if it starts in a window.
    pub fn kernel_stats(&self, w: &Windows) -> Vec<Row> {
        let tracks: Vec<Track> = self.tracks.iter().filter(|t| t.group == g::GPU).copied().collect();
        let mut wanted = [false; N_KINDS];
        for (x, slot) in wanted.iter_mut().enumerate() {
            *slot = is_gpu_work(x as Kind);
        }
        finish(self.tally(&tracks, &wanted, w))
    }

    /// CPU events of some kinds by name: their time, their time less what they
    /// called, and the GPU time and net memory of everything done under them.
    /// These are PyTorch's key_averages(), and are tested against it, except
    /// that work under a call to itself is charged to a name once, not once per
    /// level.
    pub fn cpu_stats(&self, kinds: &[Kind], w: &Windows) -> Vec<Row> {
        let group = GROUP_OF[kinds[0] as usize];
        let mine: Vec<Track> = self.tracks.iter().filter(|t| t.group == group).copied().collect();
        let mut wanted = [false; N_KINDS];
        for &x in kinds {
            wanted[x as usize] = true;
        }
        let mut by = self.tally(&mine, &wanted, w);
        let mut seen = vec![0u32; self.names.len()]; // the last charge each name took part in
        let mut turn = 0u32;
        let work = self.launched();
        let track_for: HashMap<u32, Track> = mine.iter().map(|t| (t.thread, *t)).collect();
        let mut charge = |t: &Track, i: usize, what: u8, amount: f64, by: &mut Vec<Option<Row>>| {
            turn += 1;
            let mid = self.mid2(i);
            for l in t.lane..t.lane + t.lanes {
                let Some(e) = self.event_at2(l as usize, mid) else { continue };
                let id = self.name[e] as usize;
                if !wanted[self.kind[e] as usize] || !w.has(self.ts[e]) || seen[id] == turn {
                    continue;
                }
                seen[id] = turn;
                let r = by[id].as_mut().unwrap();
                match what {
                    0 => r.gpu += amount as i64,
                    1 => r.mem += amount,
                    _ => r.cpu_mem += amount,
                }
            }
        };
        for u in &self.tracks {
            let Some(t) = track_for.get(&u.thread) else { continue };
            if u.group != g::OP && u.group != g::MEMORY {
                continue;
            }
            for i in u.lo as usize..u.hi as usize {
                if self.kind[i] == k::MEMORY {
                    if self.refs[i] != 0 {
                        let a = self.refs[i] as usize - 1;
                        charge(t, i, if self.alloc_device[a] < 0 { 2 } else { 1 }, self.alloc_bytes[a], &mut by);
                    }
                } else if is_launch(self.kind[i])
                    && let Some(done) = work.get(&self.refs[i])
                {
                    let s: i64 = done.iter().map(|&x| self.dur[x as usize]).sum();
                    charge(t, i, 0, s as f64, &mut by);
                }
            }
        }
        finish(by)
    }

    /// ns of GPU time by what it went on: compute, comm, memory.
    pub fn gpu_mix(&self, w: &Windows) -> (i64, i64, i64) {
        let comm = self.cache.comm.get_or_init(|| self.names.iter().map(|s| is_comm_name(s)).collect());
        let (mut c, mut n, mut m) = (0, 0, 0);
        for t in self.tracks.iter().filter(|t| t.group == g::GPU) {
            for i in t.lo as usize..t.hi as usize {
                if !w.has(self.ts[i]) {
                    continue;
                }
                if self.kind[i] == k::MEMCPY || self.kind[i] == k::MEMSET {
                    m += self.dur[i]
                } else if comm[self.name[i] as usize] {
                    n += self.dur[i]
                } else {
                    c += self.dur[i]
                }
            }
        }
        (c, n, m)
    }

    pub fn is_wait(&self, i: usize) -> bool {
        self.cache.wait.get_or_init(|| self.names.iter().map(|s| is_wait_name(s)).collect())[self.name[i] as usize]
    }

    /// The main thread's waits for the GPU: CUDA calls that block, not counting
    /// a driver wait inside a runtime one, which is the same wait.
    pub fn waits(&self, w: &Windows) -> Vec<usize> {
        let mut out = vec![];
        for t in self.tracks.iter().filter(|t| t.group == g::OP && self.threads[t.thread as usize].main) {
            for i in t.lo as usize..t.hi as usize {
                if is_launch(self.kind[i]) && w.has(self.ts[i]) && self.is_wait(i) && !self.parents(i).iter().any(|&e| self.is_wait(e)) {
                    out.push(i)
                }
            }
        }
        out
    }

    /// Ids of events with a name that matches, in lane order.
    pub fn search(&self, re: &Regex) -> Vec<usize> {
        let hit: Vec<bool> = self.names.par_iter().zip(self.short_names()).map(|(n, s)| re.is_match(n) || re.is_match(s)).collect();
        (0..self.n).filter(|&i| hit[self.name[i] as usize]).collect()
    }
}

fn finish(by: Vec<Option<Row>>) -> Vec<Row> {
    let mut out: Vec<Row> = by.into_iter().flatten().collect();
    out.sort_by(|a, b| b.total.cmp(&a.total));
    out
}
