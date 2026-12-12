//! A reader for Perfetto's protobuf traces, as cuspy writes them (the encoder
//! is torch/csrc/profiler/cuspy/cuspy_pftrace.cpp): CPU slices are TrackEvents,
//! GPU work is GpuRenderStageEvents, power and clocks are GpuCounterEvents.
//! (A port of perfview's pftrace.js.)
//!
//! Args are written out as JSON text, so an event's details come from the same
//! place whichever format the trace was in.

use std::collections::HashMap;
use std::io::Read;

use anyhow::{Result, bail};
use serde_json::{Map, Number, Value};

use crate::perf::builder::{Id, Mark, Part, Wait, pack_seq};
use crate::perf::kinds::{KIND_LABEL, Kind, k, kind_of};

/// A cursor over protobuf fields. After next(): field, wire, and num or [at, to).
#[derive(Clone)]
struct Msg<'a> {
    buf: &'a [u8],
    p: usize,
    stop: usize,
    field: u64,
    wire: u64,
    num: u64,
    dbl: f64,
    at: usize,
    to: usize,
}

impl<'a> Msg<'a> {
    fn new(buf: &'a [u8], at: usize, stop: usize) -> Self {
        Msg { buf, p: at, stop, field: 0, wire: 0, num: 0, dbl: 0.0, at: 0, to: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let Some(&c) = self.buf.get(self.p) else { bail!("the .pftrace is cut short") };
            self.p += 1;
            if shift < 64 {
                v |= ((c & 127) as u64) << shift;
            }
            if c < 128 {
                return Ok(v);
            }
            shift += 7;
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.p >= self.stop {
            return Ok(false);
        }
        let tag = self.varint()?;
        self.field = tag >> 3;
        self.wire = tag & 7;
        match self.wire {
            0 => {
                self.num = self.varint()?;
                self.dbl = self.num as f64;
            }
            2 => {
                let len = self.varint()? as usize;
                self.at = self.p;
                self.to = self.p + len;
                if self.to > self.stop {
                    bail!("the .pftrace is cut short");
                }
                self.p = self.to;
            }
            1 => {
                let Some(b) = self.buf.get(self.p..self.p + 8) else { bail!("the .pftrace is cut short") };
                self.num = u64::from_le_bytes(b.try_into().unwrap());
                self.dbl = f64::from_bits(self.num);
                self.at = self.p;
                self.p += 8;
            }
            5 => {
                let Some(b) = self.buf.get(self.p..self.p + 4) else { bail!("the .pftrace is cut short") };
                self.num = u32::from_le_bytes(b.try_into().unwrap()) as u64;
                self.dbl = f32::from_bits(self.num as u32) as f64;
                self.p += 4;
            }
            _ => bail!("the .pftrace is damaged"),
        }
        Ok(true)
    }

    fn str(&self) -> String {
        String::from_utf8_lossy(&self.buf[self.at..self.to]).into_owned()
    }
    fn sub(&self) -> Msg<'a> {
        Msg::new(self.buf, self.at, self.to)
    }
    fn bytes(&self) -> &'a [u8] {
        &self.buf[self.at..self.to]
    }
    /// The value as a signed integer, or for fixed64/float fields their number.
    fn signed(&self) -> f64 {
        if self.wire == 0 { self.num as i64 as f64 } else { self.dbl }
    }
}

#[derive(Default)]
struct Seq {
    names: HashMap<u64, String>,
    cats: HashMap<u64, String>,
    arg_names: HashMap<u64, String>,
    strings: HashMap<u64, String>,
    specs: HashMap<u64, String>,
    kernels: HashMap<u64, String>,
    kernel_args: HashMap<u64, String>,
    counters: HashMap<u64, CounterDesc>,
}

#[derive(Default, Clone)]
struct CounterDesc {
    gpu: u64,
    specs: HashMap<u64, String>,
}

#[derive(Clone)]
struct Track {
    pid: Id,
    tid: Id,
    name: String,
}

struct Begin {
    ts: i64,
    uuid: u64,
    name: Option<String>, // None: an END
    cat: String,
    args: Option<Map<String, Value>>,
}

/// Returns the part, and the args text that arg_off / arg_len point into.
pub fn parse(buf: &[u8]) -> Result<(Part, Vec<u8>)> {
    let mut r = Reader {
        b: Part::default(),
        out: Vec::new(),
        tracks: HashMap::new(),
        seqs: HashMap::new(),
        begins: Vec::new(),
        ends: Vec::new(),
        loose: Vec::new(),
        ahead: None,
        last: i64::MIN,
        first: None,
    };
    r.packets(buf)?;
    r.finish();
    let mut b = r.b;
    b.sort();
    Ok((b, r.out))
}

struct Reader {
    b: Part,
    out: Vec<u8>,
    tracks: HashMap<u64, Track>,
    seqs: HashMap<u64, Seq>,
    begins: Vec<Begin>,
    ends: Vec<Begin>,
    loose: Vec<Begin>,
    ahead: Option<i64>, // ns from trace time to the wall clock
    last: i64,
    first: Option<i64>,
}

impl Reader {
    fn packets(&mut self, buf: &[u8]) -> Result<()> {
        let mut trace = Msg::new(buf, 0, buf.len());
        while trace.next()? {
            if trace.field == 1
                && let Some(squeezed) = self.packet(trace.sub())?
            {
                let mut out = Vec::new();
                if flate2::read::ZlibDecoder::new(squeezed).read_to_end(&mut out).is_err() {
                    bail!("the .pftrace has a damaged compressed packet");
                }
                self.packets(&out)?;
            }
        }
        Ok(())
    }

    fn packet<'a>(&mut self, mut m: Msg<'a>) -> Result<Option<&'a [u8]>> {
        let (mut ts, mut seq, mut flags, mut clock) = (0i64, 0u64, 0u64, 0u64);
        let (mut body, mut body_field, mut interned, mut other) = (None, 0u64, None, 0u64);
        while m.next()? {
            match m.field {
                8 => ts = m.num as i64,
                10 => seq = m.num,
                13 => flags = m.num,
                58 => clock = m.num,
                12 => interned = Some(m.sub()),
                59 => clock = clock.max(defaults(m.sub())?),
                50 => return Ok(Some(m.bytes())),
                5 | 6 | 11 | 52 | 53 | 60 => {
                    body_field = m.field;
                    body = Some(m.sub())
                }
                f => {
                    if m.wire == 2 {
                        other = f
                    }
                }
            }
        }
        if other != 0 && body_field == 0 && interned.is_none() {
            self.b.saw(&format!("\"{other}\" packets"), 1);
        }
        if clock >= 64 {
            bail!("this .pftrace was recorded by something other than the PyTorch profiler (it uses Perfetto SDK clocks)");
        }
        if flags & 1 != 0 || !self.seqs.contains_key(&seq) {
            self.seqs.insert(seq, Seq::default());
        }
        if let Some(i) = interned {
            self.intern(i, seq)?;
        }
        let Some(body) = body else { return Ok(None) };
        match body_field {
            5 => self.metadata(body)?,
            6 => self.clocks(body)?,
            60 => self.track(body)?,
            11 => {
                let t = self.at(ts);
                self.slice(body, t, seq)?
            }
            53 => {
                let t = self.at(ts);
                self.gpu(body, t, seq)?
            }
            52 => {
                let t = self.at(ts);
                self.gpu_counter(body, t, seq)?
            }
            _ => {}
        }
        Ok(None)
    }

    fn at(&mut self, ts: i64) -> i64 {
        self.first.get_or_insert(ts);
        self.last = self.last.max(ts);
        ts
    }

    fn clocks(&mut self, mut m: Msg) -> Result<()> {
        let mut at = HashMap::new();
        while m.next()? {
            if m.field != 1 {
                continue;
            }
            let mut c = m.sub();
            let (mut id, mut ts) = (0, 0);
            while c.next()? {
                if c.field == 1 {
                    id = c.num
                } else if c.field == 2 {
                    ts = c.num as i64
                }
            }
            at.insert(id, ts);
        }
        if let (Some(real), Some(boot)) = (at.get(&1), at.get(&6)) {
            self.ahead.get_or_insert(real - boot);
        }
        Ok(())
    }

    /// What the JSON export keeps at the top level: GPU names, rank, versions.
    fn metadata(&mut self, mut m: Msg) -> Result<()> {
        while m.next()? {
            if m.field != 2 {
                continue;
            }
            let mut d = m.sub();
            let (mut key, mut v) = (String::new(), Value::Null);
            while d.next()? {
                match d.field {
                    1 => key = d.str(),
                    5 => v = serde_json::from_str(&d.str()).unwrap_or_else(|_| Value::String(d.str())),
                    2 => v = Value::String(d.str()),
                    _ => v = num(d.signed()),
                }
            }
            self.b.meta.insert(key, v);
        }
        Ok(())
    }

    fn track(&mut self, mut m: Msg) -> Result<()> {
        let mut t = Track { pid: Id::Num(0), tid: Id::Num(0), name: String::new() };
        let (mut uuid, mut thread) = (0, false);
        while m.next()? {
            match m.field {
                1 => uuid = m.num,
                2 => t.name = m.str(),
                3 | 4 => {
                    thread = m.field == 4;
                    let mut d = m.sub();
                    while d.next()? {
                        if d.field == 1 {
                            t.pid = Id::Num(d.num as i64)
                        } else if d.field == 2 && thread {
                            t.tid = Id::Num(d.num as i64)
                        } else if d.field == if thread { 5 } else { 6 } {
                            t.name = d.str()
                        }
                    }
                }
                _ => {}
            }
        }
        // The encoder keeps pids positive; the overhead lane's is really -1.
        if t.pid == Id::Num(0x7fffffff) {
            t.pid = Id::Num(-1);
        }
        if !thread && t.pid == Id::Num(0) {
            t.pid = Id::Str(uuid.to_string());
        }
        self.tracks.insert(uuid, t);
        Ok(())
    }

    fn intern(&mut self, mut m: Msg, seq: u64) -> Result<()> {
        while m.next()? {
            let f = m.field;
            if f == 47 {
                let (iid, d) = intern_counters(m.sub())?;
                self.seqs.get_mut(&seq).unwrap().counters.insert(iid, d);
                continue;
            }
            if !matches!(f, 1 | 2 | 3 | 29 | 24 | 1000 | 1001) {
                continue;
            }
            let mut e = m.sub();
            let (mut iid, mut name) = (0, String::new());
            while e.next()? {
                if e.field == 1 {
                    iid = e.num
                } else if e.field == 2 || (f == 1000 && e.field == 3) {
                    name = e.str()
                }
            }
            let st = self.seqs.get_mut(&seq).unwrap();
            let into = match f {
                1 => &mut st.cats,
                2 => &mut st.names,
                3 => &mut st.arg_names,
                29 => &mut st.strings,
                24 => &mut st.specs,
                1000 => &mut st.kernels,
                _ => &mut st.kernel_args,
            };
            into.insert(iid, name);
        }
        Ok(())
    }

    fn slice(&mut self, mut m: Msg, ts: i64, seq: u64) -> Result<()> {
        let (mut ty, mut uuid, mut name, mut cat, mut value) = (0, 0, String::new(), String::new(), None);
        let mut args: Option<Map<String, Value>> = None;
        while m.next()? {
            let st = &self.seqs[&seq];
            match m.field {
                9 => ty = m.num,
                11 => uuid = m.num,
                10 => name = st.names.get(&m.num).cloned().unwrap_or_default(),
                23 => name = m.str(),
                3 => cat = st.cats.get(&m.num).cloned().unwrap_or_default(),
                22 => cat = m.str(),
                30 => value = Some(m.num as i64 as f64),
                44 => value = Some(m.dbl),
                4 => {
                    let a = args.get_or_insert_with(Map::new);
                    arg(m.sub(), st, a)?;
                }
                _ => {}
            }
        }
        match ty {
            1 => {
                if !self.ends.is_empty() {
                    self.settle();
                }
                self.begins.push(Begin { ts, uuid, name: Some(name), cat, args });
            }
            2 => self.ends.push(Begin { ts, uuid, name: None, cat: String::new(), args: None }),
            3 => {
                self.b.saw("moments", 1);
                self.b.marks.push(Mark { name, ts, dur: 0 });
            }
            4 => {
                if let Some(v) = value {
                    self.b.saw("counter samples", 1);
                    let n = self.tracks.get(&uuid).map(|t| t.name.clone()).filter(|s| !s.is_empty()).unwrap_or("counter".into());
                    self.b.counter(&n, "", ts, v);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Match up the BEGINs and ENDs read since the last time.
    ///
    /// cuspy writes a whole group's BEGINs and then its ENDs, in the same order,
    /// so the k-th of one belongs to the k-th of the other. That beats pairing
    /// them up by time, which goes wrong where one slice ends exactly as the next
    /// begins. Packets in time order are from something else, and are left to
    /// be paired the usual way, with a stack per track.
    fn settle(&mut self) {
        let begins = std::mem::take(&mut self.begins);
        let ends = std::mem::take(&mut self.ends);
        let mut grouped = begins.len() == ends.len() && begins.iter().zip(&ends).all(|(s, e)| s.uuid == e.uuid && e.ts >= s.ts);
        if grouped {
            let all: Vec<i64> = begins.iter().chain(&ends).map(|s| s.ts).collect();
            grouped = all.windows(2).any(|w| w[1] < w[0]);
        }
        if grouped {
            for (s, e) in begins.into_iter().zip(ends) {
                self.emit(s, e.ts);
            }
        } else {
            self.loose.extend(begins);
            self.loose.extend(ends);
        }
    }

    fn finish(&mut self) {
        self.settle();
        let mut loose = std::mem::take(&mut self.loose);
        loose.sort_by_key(|s| s.ts); // stable
        let mut open: indexmap::IndexMap<u64, Vec<Begin>> = indexmap::IndexMap::new();
        for s in loose {
            let stack = open.entry(s.uuid).or_default();
            if s.name.is_some() {
                stack.push(s)
            } else if let Some(b) = stack.pop() {
                self.emit(b, s.ts)
            }
        }
        let unfinished: Vec<Begin> = open.into_values().flatten().collect();
        let n = unfinished.len();
        for s in unfinished {
            let end = self.last;
            self.emit(s, end);
        }
        if n > 0 {
            self.b.warnings.push(format!("{n} events never ended in the recording. They are drawn up to its end."));
        }
        if let Some(a) = self.ahead
            && self.first.is_some_and(|f| (f + a) / 1000 > 1_000_000_000_000_000)
        {
            self.b.wall_offset = Some(a);
        }
    }

    fn emit(&mut self, s: Begin, end: i64) {
        let t =
            self.tracks.get(&s.uuid).cloned().unwrap_or(Track { pid: Id::Num(0), tid: Id::Str(s.uuid.to_string()), name: String::new() });
        let mut kind = kind_of(&s.cat);
        // Two kinds are written without a category.
        if s.cat.is_empty() {
            if s.args.as_ref().is_some_and(|a| a.contains_key("cuda_sync_kind")) {
                kind = k::SYNC
            } else if t.pid == Id::Num(-1) {
                kind = k::OVERHEAD
            }
        }
        let thread = self.b.thread(&t.pid, &t.tid);
        if !t.name.is_empty() && self.b.threads[thread as usize].name.is_empty() {
            self.b.threads[thread as usize].name = t.name.clone();
        }
        self.push(thread, kind, &s.name.unwrap_or_default(), s.ts, end - s.ts, s.args);
    }

    fn push(&mut self, thread: u32, kind: Kind, name: &str, ts: i64, dur: i64, args: Option<Map<String, Value>>) {
        let (mut r, mut off, mut len) = (0u32, 0u64, 0u32);
        if let Some(a) = &args {
            let f = |k: &str| a.get(k).and_then(Value::as_f64);
            r = match f("correlation") {
                Some(c) => to_u32(c),
                None => pack_seq(f("Sequence number").map_or(-1, |s| s as i64), f("Fwd thread id").is_some_and(|x| x > 0.0)),
            };
            off = self.out.len() as u64;
            serde_json::to_writer(&mut self.out, a).unwrap();
            len = (self.out.len() as u64 - off) as u32;
        }
        if kind == k::ANNOTATION || kind == k::GPU_ANNOTATION {
            r = args.as_ref().and_then(|a| a.get("External id")).and_then(Value::as_f64).map_or(0, to_u32);
        }
        self.b.saw(KIND_LABEL[kind as usize], 1);
        let name = self.b.name(name);
        self.b.push(thread, kind, name, ts, dur, r, off, len);
    }

    fn gpu(&mut self, mut m: Msg, ts: i64, seq: u64) -> Result<()> {
        let mut args = Map::new();
        let mut after = Vec::new();
        let (mut dur, mut gpu, mut id) = (0i64, 0u64, 0u64);
        let (mut queue, mut stage, mut name, mut kernel) = (String::new(), String::new(), String::new(), String::new());
        while m.next()? {
            let st = &self.seqs[&seq];
            match m.field {
                1 => id = m.num,
                2 => dur = m.num as i64,
                11 => gpu = m.num,
                13 => queue = st.specs.get(&m.num).cloned().unwrap_or_else(|| m.num.to_string()),
                14 => stage = st.specs.get(&m.num).cloned().unwrap_or_default(),
                17 => name = m.str(),
                18 => after.push(m.num),
                20 => name = st.names.get(&m.num).cloned().unwrap_or_default(),
                19 => kernel = st.kernels.get(&m.num).cloned().unwrap_or_default(),
                21 => launch(m.sub(), st, &mut args)?,
                6 => {
                    let mut e = m.sub();
                    let (mut key, mut v) = (String::new(), String::new());
                    while e.next()? {
                        if e.field == 1 {
                            key = e.str()
                        } else if e.field == 2 {
                            v = e.str()
                        }
                    }
                    let small = v.len() <= 16 && v.trim_start_matches('-').len() <= 15 && {
                        let d = v.strip_prefix('-').unwrap_or(&v);
                        !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit())
                    };
                    args.insert(key, if small { Value::Number(v.parse::<i64>().unwrap().into()) } else { Value::String(v) });
                }
                _ => {}
            }
        }
        let kind = match stage.as_str() {
            "Kernel" => k::KERNEL,
            "Memcpy" => k::MEMCPY,
            "Memset" => k::MEMSET,
            "Annotation" => k::GPU_ANNOTATION,
            _ => k::GRAPH_NODE,
        };
        // Lanes are named "[07] stream 7", or "[07] DP" when something named them.
        let lane =
            queue.strip_prefix('[').and_then(|s| s.split(']').next()).filter(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()));
        let tid = match lane {
            Some(d) => Id::Num(d.parse().unwrap_or(0)),
            None => Id::Str(queue.clone()),
        };
        let thread = self.b.thread(&Id::Num(gpu as i64), &tid);
        if self.b.threads[thread as usize].name.is_empty() {
            self.b.threads[thread as usize].name = queue.clone();
        }
        let shown = if !name.is_empty() {
            name
        } else if !kernel.is_empty() {
            kernel
        } else {
            stage
        };
        let graph = args.contains_key("graph id");
        self.push(thread, kind, &shown, ts, dur, Some(args));
        if graph {
            self.b.waits_from.push(Wait { id, thread, ts: ts + dur });
        }
        for x in after {
            self.b.waits_to.push(Wait { id: x, thread, ts });
        }
        Ok(())
    }

    fn gpu_counter(&mut self, mut m: Msg, ts: i64, seq: u64) -> Result<()> {
        let mut desc = None;
        let mut samples = Vec::new();
        while m.next()? {
            if m.field == 4 {
                desc = self.seqs[&seq].counters.get(&m.num).cloned();
            } else if m.field == 2 {
                let mut c = m.sub();
                let (mut id, mut v) = (0, 0.0);
                while c.next()? {
                    if c.field == 1 { id = c.num } else { v = c.signed() }
                }
                samples.push((id, v));
            }
        }
        self.b.saw("counter samples", samples.len() as u64);
        for (id, v) in samples {
            let gpu = desc.as_ref().map_or(0, |d| d.gpu);
            let what = desc.as_ref().and_then(|d| d.specs.get(&id).cloned()).unwrap_or_else(|| format!("counter {id}"));
            self.b.counter(&format!("GPU {gpu} {what}"), "", ts, v);
        }
        Ok(())
    }
}

fn defaults(mut m: Msg) -> Result<u64> {
    while m.next()? {
        if m.field == 58 {
            return Ok(m.num);
        }
    }
    Ok(0)
}

fn intern_counters(mut m: Msg) -> Result<(u64, CounterDesc)> {
    let mut d = CounterDesc::default();
    let mut iid = 0;
    while m.next()? {
        match m.field {
            1 => iid = m.num,
            3 => d.gpu = m.num,
            2 => {
                let mut c = m.sub();
                while c.next()? {
                    if c.field != 1 {
                        continue;
                    }
                    let mut s = c.sub();
                    let (mut id, mut name) = (0, String::new());
                    while s.next()? {
                        if s.field == 1 {
                            id = s.num
                        } else if s.field == 2 {
                            name = s.str()
                        }
                    }
                    d.specs.insert(id, name);
                }
            }
            _ => {}
        }
    }
    Ok((iid, d))
}

fn arg(mut m: Msg, st: &Seq, into: &mut Map<String, Value>) -> Result<()> {
    let mut name = String::new();
    let (mut v, mut dict, mut list): (Option<Value>, Option<Map<String, Value>>, Option<Vec<Value>>) = (None, None, None);
    while m.next()? {
        match m.field {
            1 => name = st.arg_names.get(&m.num).cloned().unwrap_or_default(),
            10 => name = m.str(),
            2 => v = Some(Value::Bool(m.num != 0)),
            3 | 4 | 7 => v = Some(num(m.signed())),
            5 => v = Some(num(m.dbl)),
            6 | 9 => v = Some(Value::String(m.str())),
            17 => v = Some(Value::String(st.strings.get(&m.num).cloned().unwrap_or_default())),
            11 => arg(m.sub(), st, dict.get_or_insert_with(Map::new))?,
            12 => {
                let mut one = Map::new();
                arg(m.sub(), st, &mut one)?;
                list.get_or_insert_with(Vec::new).push(one.into_iter().next().map_or(Value::Null, |(_, v)| v));
            }
            _ => {}
        }
    }
    let value = dict.map(Value::Object).or(list.map(Value::Array)).or(v).unwrap_or(Value::Array(vec![]));
    into.insert(name, value);
    Ok(())
}

fn launch(mut m: Msg, st: &Seq, args: &mut Map<String, Value>) -> Result<()> {
    while m.next()? {
        let mut d = m.sub();
        if m.field == 1 || m.field == 2 {
            let mut v = [0u64; 3];
            while d.next()? {
                if (1..=3).contains(&d.field) {
                    v[d.field as usize - 1] = d.num
                }
            }
            args.insert(if m.field == 1 { "grid" } else { "block" }.into(), Value::Array(v.iter().map(|&x| x.into()).collect()));
        } else if m.field == 3 {
            let (mut key, mut v) = (String::new(), Value::from(0));
            while d.next()? {
                match d.field {
                    1 => key = st.kernel_args.get(&d.num).cloned().unwrap_or_default(),
                    2 => key = d.str(),
                    6 => v = Value::String(d.str()),
                    _ => v = num(d.signed()),
                }
            }
            args.insert(key.replace('_', " "), v);
        }
    }
    Ok(())
}

/// A number as JSON: an integer where it is one.
fn num(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9.007e15 {
        Value::Number((v as i64).into())
    } else {
        Number::from_f64(v).map_or(Value::Null, Value::Number)
    }
}

fn to_u32(v: f64) -> u32 {
    if v.is_finite() { v.trunc().rem_euclid(4294967296.0) as u32 } else { 0 }
}
