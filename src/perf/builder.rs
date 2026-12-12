//! Readers feed events into a Part, one column per field and no object per
//! event. Parts of one file read separately are joined with `append`, put in
//! order of time with `sort`, and assemble.rs makes the model.
//!
//! Times are whole nanoseconds, as the profilers measured them. (perfview keeps
//! microseconds in doubles and rounds to the nanosecond where it compares.)

use std::collections::HashMap;
use std::fmt;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::perf::kinds::{Kind, k};

/// A pid or tid: a number, or for some lanes a name ("Spans", "GPU 0 ...").
#[derive(Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Id {
    Num(i64),
    Str(String),
}

impl fmt::Display for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Id::Num(n) => write!(f, "{n}"),
            Id::Str(s) => f.write_str(s),
        }
    }
}

impl Id {
    pub fn num(&self) -> Option<i64> {
        match self {
            Id::Num(n) => Some(*n),
            Id::Str(s) => s.parse().ok(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Thread {
    pub pid: Id,
    pub tid: Id,
    pub name: String,
    // Filled in by assemble:
    pub gpu: bool,
    pub device: i64,
    pub main: bool,
    pub label: String,
    pub process: String,
}

#[derive(Clone, Debug, Default)]
pub struct Counter {
    pub name: String,
    pub unit: &'static str,
    pub ts: Vec<i64>,
    pub val: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Mark {
    pub name: String,
    pub ts: i64,
    pub dur: i64,
}

/// One side of a dependency in a CUDA graph: `from` is work that had to end
/// (at ts), `to` work that could then start (at ts). Sides with one id belong
/// together.
#[derive(Clone, Copy, Debug)]
pub struct Wait {
    pub id: u64,
    pub thread: u32,
    pub ts: i64,
}

#[derive(Default)]
pub struct Part {
    pub ts: Vec<i64>,
    pub dur: Vec<i64>,
    pub name: Vec<u32>,
    pub thread: Vec<u32>,
    pub kind: Vec<Kind>,
    pub refs: Vec<u32>,
    pub arg_off: Vec<u64>,
    pub arg_len: Vec<u32>,

    pub names: Vec<String>,
    name_ids: HashMap<String, u32>,
    is_module: Vec<bool>,
    pub threads: Vec<Thread>,
    thread_ids: HashMap<(Id, Id), u32>,
    pub proc_labels: IndexMap<Id, String>,
    pub counters: IndexMap<String, Counter>,
    /// A memory event's ref points in here, from 1. Device -1 is the CPU.
    pub alloc_bytes: Vec<f64>,
    pub alloc_device: Vec<i32>,
    pub waits_from: Vec<Wait>,
    pub waits_to: Vec<Wait>,
    /// Moments that belong to the trace, not to a thread.
    pub marks: Vec<Mark>,
    /// Every record in the file by what it was: nothing is dropped unsaid.
    pub tally: IndexMap<String, u64>,
    pub meta: Map<String, Value>,
    pub warnings: Vec<String>,
    /// Add to a time to have it on the wall clock, in ns, if the trace says.
    pub wall_offset: Option<i64>,
}

impl Part {
    pub fn len(&self) -> usize {
        self.ts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }

    pub fn name(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.name_ids.get(s) {
            return id;
        }
        self.name_owned(s.to_owned())
    }

    pub fn name_owned(&mut self, s: String) -> u32 {
        if let Some(&id) = self.name_ids.get(&s) {
            return id;
        }
        let id = self.names.len() as u32;
        self.is_module.push(s.starts_with("nn.Module: "));
        self.names.push(s.clone());
        self.name_ids.insert(s, id);
        id
    }

    pub fn thread(&mut self, pid: &Id, tid: &Id) -> u32 {
        if let Some(&id) = self.thread_ids.get(&(pid.clone(), tid.clone())) {
            return id;
        }
        let id = self.threads.len() as u32;
        self.thread_ids.insert((pid.clone(), tid.clone()), id);
        self.threads.push(Thread {
            pid: pid.clone(),
            tid: tid.clone(),
            name: String::new(),
            gpu: false,
            device: 0,
            main: false,
            label: String::new(),
            process: String::new(),
        });
        id
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push(&mut self, thread: u32, kind: Kind, name: u32, ts: i64, dur: i64, r: u32, arg_off: u64, arg_len: u32) {
        self.ts.push(ts);
        self.dur.push(dur.max(0));
        self.name.push(name);
        self.thread.push(thread);
        self.kind.push(if kind == k::PYTHON && self.is_module[name as usize] { k::MODULE } else { kind });
        self.refs.push(r);
        self.arg_off.push(arg_off);
        self.arg_len.push(arg_len);
    }

    /// Count records of the file, whether or not they end up as events.
    pub fn saw(&mut self, what: &str, n: u64) {
        if let Some(c) = self.tally.get_mut(what) {
            *c += n;
        } else {
            self.tally.insert(what.to_owned(), n);
        }
    }

    /// A memory event's ref.
    pub fn alloc(&mut self, bytes: f64, device: i32) -> u32 {
        self.alloc_device.push(device);
        self.alloc_bytes.push(bytes);
        self.alloc_bytes.len() as u32
    }

    pub fn counter(&mut self, name: &str, unit: &'static str, ts: i64, value: f64) {
        let c = self.counters.entry(name.to_owned()).or_insert_with(|| Counter { name: name.to_owned(), unit, ..Default::default() });
        c.ts.push(ts);
        c.val.push(value);
    }

    /// Another part of the same file, read after this one.
    pub fn append(&mut self, p: Part) {
        let name: Vec<u32> = p.names.into_iter().map(|s| self.name_owned(s)).collect();
        let thread: Vec<u32> = p
            .threads
            .iter()
            .map(|t| {
                let id = self.thread(&t.pid, &t.tid);
                if !t.name.is_empty() {
                    self.threads[id as usize].name = t.name.clone(); // the last to name it wins
                }
                id
            })
            .collect();
        let allocs = self.alloc_bytes.len() as u32;
        self.ts.extend(p.ts);
        self.dur.extend(p.dur);
        self.name.extend(p.name.iter().map(|&x| name[x as usize]));
        self.thread.extend(p.thread.iter().map(|&x| thread[x as usize]));
        self.refs.extend(p.refs.iter().zip(&p.kind).map(|(&r, &kd)| if kd == k::MEMORY && r != 0 { r + allocs } else { r }));
        self.kind.extend(p.kind);
        self.arg_off.extend(p.arg_off);
        self.arg_len.extend(p.arg_len);
        self.alloc_bytes.extend(p.alloc_bytes);
        self.alloc_device.extend(p.alloc_device);
        let moved = |w: Wait| Wait { thread: thread[w.thread as usize], ..w };
        self.waits_from.extend(p.waits_from.into_iter().map(moved));
        self.waits_to.extend(p.waits_to.into_iter().map(moved));
        for (_, c) in p.counters {
            for (t, v) in c.ts.into_iter().zip(c.val) {
                self.counter(&c.name, c.unit, t, v);
            }
        }
        self.proc_labels.extend(p.proc_labels);
        for (what, n) in p.tally {
            self.saw(&what, n);
        }
        self.marks.extend(p.marks);
        self.warnings.extend(p.warnings);
        self.meta.extend(p.meta);
        if self.wall_offset.is_none() {
            self.wall_offset = p.wall_offset;
        }
    }

    /// Events in order of time; those at one time stay in the order they were read.
    pub fn sort(&mut self) {
        if self.ts.windows(2).all(|w| w[0] <= w[1]) {
            return;
        }
        let mut order: Vec<u32> = (0..self.ts.len() as u32).collect();
        {
            use rayon::slice::ParallelSliceMut;
            let ts = &self.ts;
            order.par_sort_by_key(|&i| ts[i as usize]); // stable
        }
        fn take<T: Copy>(v: &mut Vec<T>, order: &[u32]) {
            *v = order.iter().map(|&i| v[i as usize]).collect();
        }
        take(&mut self.ts, &order);
        take(&mut self.dur, &order);
        take(&mut self.name, &order);
        take(&mut self.thread, &order);
        take(&mut self.kind, &order);
        take(&mut self.refs, &order);
        take(&mut self.arg_off, &order);
        take(&mut self.arg_len, &order);
    }
}

/// An op's place in the autograd graph, packed into its `ref`: forward and
/// backward ops that belong together share a sequence number.
pub fn pack_seq(seq: i64, backward: bool) -> u32 {
    if (0..1 << 30).contains(&seq) { ((seq + 1) * 2 + backward as i64) as u32 } else { 0 }
}
