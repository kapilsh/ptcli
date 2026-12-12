//! What a reader collected, turned into the model every command reads: plain
//! columns, sorted so each *lane* (one depth of one stack of one thread) is a
//! contiguous run of events that do not overlap.
//!
//! That ordering is what makes a nine-million-event trace quick to ask things
//! of. Whatever is at a time on a lane is a binary search; so is the parent of
//! an event (the lane above, same time), and so is how busy a lane was over any
//! interval (`cum` is a running total of durations). A port of perfview's
//! assemble.js; events come out numbered as there.

use std::collections::HashMap;

use anyhow::{Result, bail};

use crate::perf::builder::{Counter, Id, Part, Wait};
use crate::perf::kinds::{GROUP_OF, Group, N_GROUPS, g, is_launch, k};
use crate::perf::model::{Model, Track};
use crate::perf::sniff::Format;
use crate::source::Bytes;

pub enum Args {
    /// Offsets are into the trace text itself.
    Trace(Bytes),
    /// Offsets are into JSON written while reading (a .pftrace's args).
    Written(Vec<u8>),
}

pub fn assemble(mut part: Part, format: Format, args: Args) -> Result<Model> {
    let n = part.len();
    if n == 0 {
        bail!("the trace has no events in it");
    }
    let (mut t0, mut t1) = (i64::MAX, i64::MIN);
    for i in 0..n {
        t0 = t0.min(part.ts[i]);
        t1 = t1.max(part.ts[i] + part.dur[i]);
    }

    let adopted = adopt_orphans(&mut part);
    if adopted > 0 {
        part.warnings.push(format!(
            "{adopted} CUDA calls were recorded under an unknown thread. They are shown on the one thread whose ops they fit."
        ));
    }

    // Events arrive in order of time; sorting by track is stable, so within a
    // track they stay in it.
    let track_key: Vec<u32> = (0..n).map(|i| part.thread[i] * N_GROUPS as u32 + GROUP_OF[part.kind[i] as usize] as u32).collect();
    let n_keys = part.threads.len() * N_GROUPS;
    let mut track_at = vec![0u32; n_keys + 1];
    let ident: Vec<u32> = (0..n as u32).collect();
    let mut order = counting_sort(&ident, &track_key, n_keys, &mut track_at);

    // Where two events start together the parent has to come first: the longer
    // one, or by kind (an op contains the CUDA call it makes), or as recorded.
    const RANK: [i32; 15] = [2, 0, 1, 1, 3, 4, 1, 1, 1, 0, 2, 2, 2, 1, 5];
    let (ts, dur, kind) = (&part.ts, &part.dur, &part.kind);
    let before = |a: usize, b: usize| -> std::cmp::Ordering {
        dur[b].cmp(&dur[a]).then(RANK[kind[a] as usize].cmp(&RANK[kind[b] as usize])).then(a.cmp(&b))
    };
    for i in 1..n {
        let id = order[i] as usize;
        let mut j = i;
        while j > 0 {
            let prev = order[j - 1] as usize;
            if track_key[prev] == track_key[id] && ts[prev] == ts[id] && before(id, prev).is_lt() {
                order[j] = order[j - 1];
                j -= 1;
            } else {
                break;
            }
        }
        order[j] = id as u32;
    }

    // Older Kineto rounds to whole microseconds, so a child can appear to end
    // up to one after its parent. That is rounding, not an overlap.
    let whole = (0..n.min(2000)).all(|i| dur[i] % 1000 == 0);
    let eps = if whole { 1001 } else { 1 };

    // Depth: one below the deepest event still running. Self time: duration
    // less what ran directly underneath.
    //
    // GPU work does not nest: on one stream a kernel can start before the last
    // one ends (programmatic dependent launch), and a stack would put each such
    // kernel a lane deeper than the one before, 29 deep for one decode step of a
    // megakernel. There, work goes in the first lane free when it starts.
    let mut depth = vec![0u16; n];
    let mut own_self = vec![0i64; n];
    let mut tracks = Vec::new();
    let mut lane_base = 0u32;
    let mut lane_of_event = vec![0u32; n];
    let (mut ends, mut ids, mut own): (Vec<i64>, Vec<usize>, Vec<i64>) = (vec![], vec![], vec![]);
    for key in 0..n_keys {
        let (lo, hi) = (track_at[key] as usize, track_at[key + 1] as usize);
        if lo == hi {
            continue;
        }
        ends.clear();
        let mut max = 0usize;
        if key % N_GROUPS == g::GPU as usize {
            for &id in &order[lo..hi] {
                let id = id as usize;
                let t = ts[id];
                let l = ends.iter().position(|&e| e <= t).unwrap_or(ends.len());
                depth[id] = l as u16;
                if l == ends.len() {
                    ends.push(0)
                }
                ends[l] = t + dur[id];
                own_self[id] = dur[id];
            }
            max = ends.len();
        } else {
            ids.clear();
            own.clear();
            let mut sp = 0usize;
            for &id in &order[lo..hi] {
                let id = id as usize;
                let (t, d) = (ts[id], dur[id]);
                while sp > 0 && ends[sp - 1] <= t {
                    sp -= 1;
                    own_self[ids[sp]] = own[sp].max(0);
                }
                let mut end = t + d;
                if sp > 0 {
                    if end > ends[sp - 1] && end <= ends[sp - 1] + eps {
                        end = ends[sp - 1];
                    }
                    own[sp - 1] -= end.min(ends[sp - 1]) - t;
                }
                depth[id] = sp as u16;
                if sp == ends.len() {
                    ends.push(0);
                    ids.push(0);
                    own.push(0);
                }
                ends[sp] = end;
                ids[sp] = id;
                own[sp] = d;
                sp += 1;
                max = max.max(sp);
            }
            while sp > 0 {
                sp -= 1;
                own_self[ids[sp]] = own[sp].max(0);
            }
        }
        for &id in &order[lo..hi] {
            lane_of_event[id as usize] = lane_base + depth[id as usize] as u32;
        }
        tracks.push(Track {
            thread: (key / N_GROUPS) as u32,
            group: (key % N_GROUPS) as Group,
            lane: lane_base,
            lanes: max as u32,
            lo: lo as u32,
            hi: hi as u32,
        });
        lane_base += max as u32;
    }
    let mut lane_start = vec![0u32; lane_base as usize + 1];
    let order = counting_sort(&order, &lane_of_event, lane_base as usize, &mut lane_start);

    // `order` is now the events' final order. Their order in time, in those terms:
    let mut by_time = vec![0u32; n];
    for (i, &o) in order.iter().enumerate() {
        by_time[o as usize] = i as u32;
    }
    for i in 1..n {
        // parents before what they started with
        let id = by_time[i];
        let mut j = i;
        while j > 0 && by_time[j - 1] > id && ts[order[by_time[j - 1] as usize] as usize] == ts[order[id as usize] as usize] {
            by_time[j] = by_time[j - 1];
            j -= 1;
        }
        by_time[j] = id;
    }

    let take = |v: &[i64]| -> Vec<i64> { order.iter().map(|&o| v[o as usize]).collect() };
    let mut ts_out = take(&part.ts);
    for t in &mut ts_out {
        *t -= t0;
    }
    let dur_out = take(&part.dur);
    let self_out = take(&own_self);
    let mut cum = vec![0i64; n + 1];
    for i in 0..n {
        cum[i + 1] = cum[i] + dur_out[i];
    }
    let pick = |v: &[u32]| -> Vec<u32> { order.iter().map(|&o| v[o as usize]).collect() };
    let name = pick(&part.name);
    let refs = pick(&part.refs);
    let arg_len = pick(&part.arg_len);
    let arg_off: Vec<u64> = order.iter().map(|&o| part.arg_off[o as usize]).collect();
    let kind_out: Vec<u8> = order.iter().map(|&o| part.kind[o as usize]).collect();

    let counters = std::mem::take(&mut part.counters)
        .into_values()
        .map(|c| {
            let mut idx: Vec<usize> = (0..c.ts.len()).collect();
            idx.sort_by_key(|&i| c.ts[i]);
            Counter {
                name: c.name,
                unit: c.unit,
                ts: idx.iter().map(|&i| c.ts[i] - t0).collect(),
                val: idx.iter().map(|&i| c.val[i]).collect(),
            }
        })
        .collect();
    let shift = |w: &Vec<Wait>| w.iter().map(|x| Wait { ts: x.ts - t0, ..*x }).collect();
    let mut m = Model {
        n,
        span: (t1 - t0).max(1),
        t0,
        ts: ts_out,
        dur: dur_out,
        cum,
        self_time: self_out,
        by_time,
        name,
        kind: kind_out,
        refs,
        arg_off,
        arg_len,
        names: std::mem::take(&mut part.names),
        threads: std::mem::take(&mut part.threads),
        tracks,
        lane_start,
        wall_start: part.wall_offset.map(|o| t0 + o),
        counters,
        alloc_bytes: std::mem::take(&mut part.alloc_bytes),
        alloc_device: std::mem::take(&mut part.alloc_device),
        wait_from: shift(&part.waits_from),
        wait_to: shift(&part.waits_to),
        marks: part.marks.iter().map(|x| crate::perf::builder::Mark { ts: x.ts - t0, ..x.clone() }).collect(),
        meta: std::mem::take(&mut part.meta),
        warnings: std::mem::take(&mut part.warnings),
        tally: std::mem::take(&mut part.tally).into_iter().collect(),
        format,
        args,
        cache: Default::default(),
    };
    for (what, n) in &m.tally {
        if what.starts_with('"') {
            m.warnings.push(format!("{n} {what} are not shown: PyTorch does not write them, and this tool does not read them."));
        }
    }
    describe_threads(&mut m, &part.proc_labels);
    Ok(m)
}

/// cuspy files the CUDA calls of threads it does not know (autograd's) under
/// the raw pthread id, on a thread of their own with nothing around them --
/// which would leave every matmul without the op that launched it. When only
/// one real thread was inside an op for all of them that were made in one,
/// they are its calls. (Between ops there is no telling, nor a need to: Kineto,
/// which knows, puts those on the same thread.)
fn adopt_orphans(p: &mut Part) -> usize {
    let n = p.len();
    let mut has = vec![0u8; p.threads.len()]; // 1: only launches, 2: has ops, 4: has anything else
    for i in 0..n {
        let kd = p.kind[i];
        has[p.thread[i] as usize] |= if is_launch(kd) {
            1
        } else if kd == k::OP {
            2
        } else {
            4
        };
    }
    let orphans: Vec<usize> = has.iter().enumerate().filter(|(_, h)| **h == 1).map(|(t, _)| t).collect();
    if orphans.is_empty() {
        return 0;
    }
    let mut spans: indexmap::IndexMap<u32, Vec<(i64, i64)>> = indexmap::IndexMap::new();
    for i in 0..n {
        if p.kind[i] == k::OP {
            spans.entry(p.thread[i]).or_default().push((p.ts[i], p.ts[i] + p.dur[i]));
        }
    }
    for list in spans.values_mut() {
        list.sort_by_key(|s| s.0);
        let mut out: Vec<(i64, i64)> = Vec::new();
        for &s in list.iter() {
            match out.last_mut() {
                Some(last) if s.0 <= last.1 => last.1 = last.1.max(s.1),
                _ => out.push(s),
            }
        }
        *list = out;
    }
    let inside = |list: &[(i64, i64)], a: i64, b: i64| {
        let lo = list.partition_point(|s| s.0 <= a + 10);
        lo > 0 && list[lo - 1].1 >= b - 10
    };
    let mut calls: HashMap<usize, Vec<usize>> = orphans.iter().map(|&t| (t, vec![])).collect();
    for i in 0..n {
        if let Some(v) = calls.get_mut(&(p.thread[i] as usize)) {
            v.push(i);
        }
    }
    let mut adopted = 0;
    for &t in &orphans {
        let ids = &calls[&t];
        let near: Vec<(&u32, &Vec<(i64, i64)>)> = spans.iter().filter(|(h, _)| p.threads[**h as usize].pid == p.threads[t].pid).collect();
        let holds = |list: &[(i64, i64)], i: usize| inside(list, p.ts[i], p.ts[i] + p.dur[i]);
        let in_ops: Vec<usize> = ids.iter().copied().filter(|&i| near.iter().any(|(_, l)| holds(l, i))).collect();
        let homes: Vec<u32> = if in_ops.is_empty() {
            vec![]
        } else {
            near.iter().filter(|(_, l)| in_ops.iter().all(|&i| holds(l, i))).map(|(h, _)| **h).collect()
        };
        if homes.len() != 1 {
            continue;
        }
        for &i in ids {
            p.thread[i] = homes[0];
        }
        adopted += ids.len();
    }
    adopted
}

/// Stable; fills `start` (length keys + 1) with where each key's run begins.
fn counting_sort(order: &[u32], key: &[u32], keys: usize, start: &mut [u32]) -> Vec<u32> {
    for &id in order {
        start[key[id as usize] as usize + 1] += 1;
    }
    for k in 0..keys {
        start[k + 1] += start[k];
    }
    let mut at = start[..keys].to_vec();
    let mut out = vec![0u32; order.len()];
    for &id in order {
        let s = &mut at[key[id as usize] as usize];
        out[*s as usize] = id;
        *s += 1;
    }
    out
}

/// Give each thread a role and a name a person would use.
fn describe_threads(m: &mut Model, proc_labels: &indexmap::IndexMap<Id, String>) {
    #[derive(Default, Clone)]
    struct Info {
        gpu: bool,
        ops: usize,
        autograd: usize,
    }
    let mut info = vec![Info::default(); m.threads.len()];
    let evaluates: Vec<bool> = m.names.iter().map(|s| s.starts_with("autograd::engine::evaluate_function")).collect();
    for t in &m.tracks {
        let x = &mut info[t.thread as usize];
        if t.group == g::GPU || t.group == g::GPU_ANNOTATION || t.group == g::SYNC {
            x.gpu = true;
        }
        if t.group == g::OP {
            let (a, b) = (m.lane_start[t.lane as usize] as usize, m.lane_start[t.lane as usize + 1] as usize);
            x.ops = b - a;
            x.autograd += (a..b).filter(|&i| evaluates[m.name[i] as usize]).count();
        }
    }
    let given_re = regex::Regex::new(r"\(([^)]+)\)\s*$").unwrap();
    let lead_re = regex::Regex::new(r"^\[\d+\]\s*").unwrap();
    for (i, t) in m.threads.iter_mut().enumerate() {
        let x = &info[i];
        t.gpu = x.gpu;
        if x.gpu {
            t.device = t.pid.num().unwrap_or(0);
            let s = lead_re.replace(&t.name, "").trim().to_owned();
            t.label = format!("GPU {} · {}", t.pid, if s.is_empty() { format!("stream {}", t.tid) } else { s });
            continue;
        }
        let given = given_re.captures(&t.name).map(|c| c[1].to_owned());
        let main = t.pid == t.tid;
        let what = if main {
            "main thread".to_owned()
        } else if x.autograd as f64 > x.ops as f64 / 2.0 {
            "autograd".to_owned()
        } else if let Some(gv) = given.filter(|gv| gv != "python") {
            gv
        } else if t.pid == Id::Num(-1) {
            "profiler overhead".to_owned()
        } else {
            "thread".to_owned()
        };
        t.main = main;
        t.label = if main || t.pid == Id::Num(-1) { what } else { format!("{what} {}", t.tid) };
    }
    // The number is only worth its space when it tells two threads apart.
    let mains = m.threads.iter().filter(|t| t.main).count();
    let autograds = m.threads.iter().filter(|t| t.label.starts_with("autograd")).count();
    for t in m.threads.iter_mut() {
        if t.main && mains > 1 {
            t.label = format!("main thread {}", t.pid);
        }
        if t.label.starts_with("autograd") && autograds == 1 {
            t.label = "autograd".into();
        }
    }
    for t in m.threads.iter_mut() {
        t.process = proc_labels.get(&t.pid).cloned().unwrap_or_default();
    }
}
