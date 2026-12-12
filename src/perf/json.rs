//! A reader for Chrome trace JSON as Kineto and cuspy write it.
//!
//! It works on bytes and never builds an object per event: fields go straight
//! into the Part's columns, names are interned by their bytes, and `args` is
//! remembered only as a place in the file, to be parsed if asked for. Two args
//! are read on the way past, because links depend on them: the correlation id,
//! and an op's autograd sequence number. (A port of perfview's chromeTrace.js.)
//!
//! A big file is read in several parts at once. The cuts are guesses at where
//! an event starts, but checked ones: the first part starts where the file does,
//! so if it ends exactly at the next cut the second starts on an event too, and
//! so on down the line. If any does not, the file is read again in one go.

use std::collections::HashMap;
use std::sync::LazyLock;

use anyhow::{Result, bail};
use indexmap::IndexMap;
use rayon::prelude::*;
use serde_json::Value;

use crate::perf::builder::{Id, Part, Wait, pack_seq};
use crate::perf::kinds::{Kind, k, kind_of};

/// Flows with ids from here on join the nodes of a CUDA graph.
const DEPENDENCY: f64 = 1099511627776.0; // 2^40

pub fn parse(buf: &[u8]) -> Result<Part> {
    parse_in(buf, (buf.len() / (24 << 20)).clamp(1, rayon::current_num_threads().max(1) * 2))
}

/// Read in `count` parts at once (if the file is cut where they meet).
pub fn parse_in(buf: &[u8], count: usize) -> Result<Part> {
    if count > 1 {
        let mut cuts = vec![0];
        for i in 1..count {
            let at = buf.len() * i / count;
            if at <= *cuts.last().unwrap() {
                continue;
            }
            if let Some(c) = event_in(&buf[at..(at + NEAR).min(buf.len())]) {
                cuts.push(at + c);
            }
        }
        cuts.push(buf.len());
        let parts: Vec<Option<Part>> =
            cuts.par_windows(2).enumerate().map(|(i, w)| read_part(buf, w[0], w[1], i == 0, w[1] == buf.len())).collect::<Result<_>>()?;
        if parts.iter().all(Option::is_some) {
            let mut it = parts.into_iter().map(Option::unwrap);
            let mut whole = it.next().unwrap();
            for p in it {
                whole.append(p);
            }
            return Ok(finish(whole));
        }
    }
    Ok(finish(read_part(buf, 0, buf.len(), true, true)?.unwrap()))
}

fn finish(mut p: Part) -> Part {
    p.sort();
    // What a time is on the wall clock: Kineto counts from baseTimeNanoseconds.
    let base = p.meta.get("baseTimeNanoseconds").and_then(Value::as_f64).unwrap_or(0.0) as i64;
    if let Some(&t) = p.ts.first()
        && (t + base) / 1000 > 1_000_000_000_000_000
    {
        p.wall_offset = Some(base); // i.e. after 2001: a real date
    }
    p
}

const NEAR: usize = 1 << 18;
static EVENT: LazyLock<regex::bytes::Regex> =
    LazyLock::new(|| regex::bytes::Regex::new(r#"\}\s*,\s*(\{\s*"(?:ph|name|cat|pid|tid|ts)")"#).unwrap());

/// Where an event seems to start in some text.
fn event_in(bytes: &[u8]) -> Option<usize> {
    EVENT.captures(bytes).map(|c| c.get(1).unwrap().start())
}

/// One part, or None if it does not end exactly where the next begins.
fn read_part(buf: &[u8], from: usize, to: usize, first: bool, last: bool) -> Result<Option<Part>> {
    let mut p = Parser::new(buf);
    let mut at = from;
    if first {
        at = p.head()?;
    } else {
        p.state = State::Events;
    }
    let end = p.events(at, to);
    if !last && (end != to || p.state != State::Events) {
        return Ok(None);
    }
    p.finish(last, end)?;
    Ok(Some(p.b))
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum State {
    Head,
    Events,
    Tail,
    Cut,
}

struct Cat {
    cat: String,
    kind: i16, // -1: a 'Trace' span, which belongs to the trace and not a thread
    n: u64,
}

struct Parser<'a> {
    buf: &'a [u8],
    b: Part,
    state: State,
    ids: HashMap<&'a [u8], u32>,
    kinds: IndexMap<&'a [u8], Cat>,
    others: IndexMap<u8, u64>, // phases there is no place for
    last: Option<(Id, Id, u32)>,
}

fn decode(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

impl<'a> Parser<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Parser {
            buf,
            b: Part::default(),
            state: State::Head,
            ids: HashMap::new(),
            kinds: IndexMap::new(),
            others: IndexMap::new(),
            last: None,
        }
    }

    #[inline]
    fn ws(&self, mut p: usize) -> usize {
        let buf = self.buf;
        while p < buf.len() && (buf[p] <= 32 || buf[p] == b',') {
            p += 1
        }
        p
    }

    /// Past the string starting at p, or None if it runs off the end.
    #[inline]
    fn string(&self, p: usize) -> Option<usize> {
        let buf = self.buf;
        let mut p = p + 1;
        while p < buf.len() {
            {
                let o = memchr::memchr2(b'"', b'\\', &buf[p..])?;
                p += o;
                if buf[p] == b'"' {
                    return Some(p + 1);
                }
                p += 2;
            }
        }
        None
    }

    /// Past the value starting at p, or None.
    fn value(&self, mut p: usize) -> Option<usize> {
        let buf = self.buf;
        let c = *buf.get(p)?;
        if c == b'"' {
            return self.string(p);
        }
        if c == b'{' || c == b'[' {
            let mut depth = 0usize;
            while p < buf.len() {
                let d = buf[p];
                if d == b'"' {
                    p = self.string(p)?;
                    continue;
                }
                if d == b'{' || d == b'[' {
                    depth += 1
                } else if d == b'}' || d == b']' {
                    depth -= 1;
                    if depth == 0 {
                        return Some(p + 1);
                    }
                }
                p += 1;
            }
            return None;
        }
        while p < buf.len() && buf[p] != b',' && buf[p] != b'}' && buf[p] != b']' && buf[p] > 32 {
            p += 1
        }
        if p < buf.len() { Some(p) } else { None }
    }

    /// A number (or a string, for pids like "Spans").
    fn id(&self, p: usize, q: usize) -> Id {
        let s = &self.buf[p..q];
        if s.first() == Some(&b'"') {
            return Id::Str(decode(&s[1..s.len().saturating_sub(1)]));
        }
        match int(s) {
            Some(v) => Id::Num(v),
            None => match std::str::from_utf8(s).ok().and_then(|t| t.parse::<f64>().ok()) {
                Some(v) if v.fract() == 0.0 && v.abs() < 9e18 => Id::Num(v as i64),
                _ => Id::Str(decode(s)),
            },
        }
    }

    /// A number as JavaScript would read it, for args.
    fn number(&self, p: usize, q: usize) -> f64 {
        let s = &self.buf[p..q];
        if let Some(v) = int(s) {
            return v as f64;
        }
        let s = if s.first() == Some(&b'"') { &s[1..s.len().saturating_sub(1)] } else { s };
        std::str::from_utf8(s).ok().and_then(|t| t.trim().parse::<f64>().ok()).unwrap_or(f64::NAN)
    }

    /// A length in microseconds, as nanoseconds.
    fn dur(&self, p: usize, q: usize) -> i64 {
        match int(&self.buf[p..q]) {
            Some(v) => v.saturating_mul(1000),
            None => {
                let v = self.number(p, q);
                if v.is_finite() { (v * 1000.0).round() as i64 } else { 0 }
            }
        }
    }

    /// A timestamp in microseconds, as nanoseconds. Epoch microseconds with three
    /// decimals do not fit in a double, so they are read as two integers.
    ///
    /// Past three decimals the writer printed a double (cuspy's JSON does, for
    /// GPU annotations), and the digits are only its shortest spelling: 0.7295
    /// is 0.72949... and 729 ns, as in the .pftrace of the same capture. So such
    /// a time is read as that double, to the nanosecond, as Perfetto reads it.
    fn time(&self, p: usize, q: usize) -> i64 {
        let s = &self.buf[p..q];
        let neg = s.first() == Some(&b'-');
        let digits = &s[neg as usize..];
        let dot = digits.iter().position(|&c| c == b'.').unwrap_or(digits.len());
        let (w, f) = (&digits[..dot], if dot < digits.len() { &digits[dot + 1..] } else { &[][..] });
        let ok = !w.is_empty() && w.len() <= 17 && w.iter().chain(f).all(u8::is_ascii_digit);
        let ns = if ok && f.len() <= 3 {
            let whole = w.iter().fold(0i64, |v, &c| v * 10 + (c - b'0') as i64);
            let frac = f.iter().fold(0i64, |v, &c| v * 10 + (c - b'0') as i64) * [1000, 100, 10, 1][f.len()];
            whole * 1000 + frac
        } else {
            let v = self.number(p, q).abs();
            if !v.is_finite() {
                return 0;
            }
            if ok {
                let whole = v.floor();
                whole as i64 * 1000 + ((v - whole) * 1000.0).round() as i64 // exact: taking the whole part off a double loses nothing
            } else {
                (v * 1000.0).round() as i64 // 1.5e6
            }
        };
        if neg { -ns } else { ns }
    }

    fn json(&self, p: usize, q: usize) -> Option<Value> {
        if p == 0 {
            return None;
        }
        serde_json::from_slice(&self.buf[p..q]).ok()
    }

    /// Up to the event list, reading the metadata that comes before it.
    fn head(&mut self) -> Result<usize> {
        let buf = self.buf;
        let mut p = self.ws(if buf.starts_with(&[0xef, 0xbb, 0xbf]) { 3 } else { 0 });
        if buf.get(p) == Some(&b'[') {
            self.state = State::Events;
            return Ok(p + 1);
        }
        p += 1;
        loop {
            p = self.ws(p);
            let key_at = p;
            if p >= buf.len() || buf[p] == b'}' {
                bail!("no \"traceEvents\" in this JSON, so it is not a profiler trace");
            }
            let Some(q) = self.string(p) else { bail!("no \"traceEvents\" in this JSON, so it is not a profiler trace") };
            let key = &buf[p + 1..q - 1];
            p = self.ws(q);
            p = self.ws(p + 1);
            if key == b"traceEvents" {
                let s = String::from_utf8_lossy(&buf[..key_at]);
                let s = s.trim_end().trim_end_matches(',');
                if let Ok(Value::Object(m)) = serde_json::from_str(&format!("{s}}}")) {
                    self.b.meta.extend(m); // metadata is a nicety
                }
                self.state = State::Events;
                return Ok(p + 1);
            }
            match self.value(p) {
                Some(q) => p = q,
                None => bail!("no \"traceEvents\" in this JSON, so it is not a profiler trace"),
            }
        }
    }

    /// Events from p until `stop`; where it stopped.
    fn events(&mut self, mut p: usize, stop: usize) -> usize {
        let buf = self.buf;
        loop {
            while p < stop && (buf[p] <= 32 || buf[p] == b',') {
                p += 1
            }
            if p >= stop {
                return p;
            }
            if buf[p] == b']' {
                self.state = State::Tail;
                return p + 1;
            }
            match self.event(p) {
                Some(q) => p = q,
                None => {
                    self.state = State::Cut; // the file ends in the middle of an event
                    return p;
                }
            }
        }
    }

    fn finish(&mut self, last: bool, end: usize) -> Result<()> {
        let kinds = std::mem::take(&mut self.kinds);
        for c in kinds.values() {
            if c.n > 0 {
                self.b.saw(&c.cat, c.n);
            }
        }
        for (ph, n) in std::mem::take(&mut self.others) {
            self.b.saw(&format!("\"{}\" events", ph as char), n);
        }
        if !last {
            return Ok(());
        }
        match self.state {
            State::Tail => {
                // Anything after the events (traceName, and metadata some writers put last).
                let s = String::from_utf8_lossy(&self.buf[end..]);
                let s = s.trim_start();
                let s = s.strip_prefix(',').unwrap_or(s);
                if s.trim().len() > 1
                    && let Ok(Value::Object(m)) = serde_json::from_str(&format!("{{{s}"))
                {
                    self.b.meta.extend(m);
                }
            }
            State::Events | State::Cut => {
                self.b.warnings.push("The file ends in the middle of the event list, so the trace is cut short.".into())
            }
            State::Head => bail!("no \"traceEvents\" in this JSON, so it is not a profiler trace"),
        }
        Ok(())
    }

    fn event(&mut self, mut p: usize) -> Option<usize> {
        let buf = self.buf;
        if buf[p] != b'{' {
            return self.value(p);
        }
        p += 1;
        let mut ph = 0u8;
        let (mut pid, mut tid) = ((0, 0), (0, 0));
        let mut dur = (0, 0);
        let (mut id, mut cat, mut name, mut ts, mut args) = ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0));
        loop {
            p = self.ws(p);
            if p >= buf.len() {
                return None;
            }
            if buf[p] == b'}' {
                p += 1;
                break;
            }
            let kk = p + 1;
            p = self.string(p)?;
            let len = p - 1 - kk;
            while p < buf.len() && (buf[p] <= 32 || buf[p] == b':') {
                p += 1
            }
            if p >= buf.len() {
                return None;
            }
            let v = p;
            let c = buf[kk];
            p = self.value(p)?;
            match (len, c) {
                (2, b'p') => ph = buf[v + 1],
                (2, b't') => ts = (v, p),
                (2, b'i') => id = (v, p),
                (3, b'p') => pid = (v, p),
                (3, b't') => tid = (v, p),
                (3, b'c') => cat = (v + 1, p - 1),
                (3, b'd') => dur = (v, p),
                (4, b'n') => name = (v + 1, p - 1),
                (4, b'a') => args = (v, p),
                _ => {}
            }
        }

        match ph {
            b'X' => {
                let (kind, catn) = self.kind(cat.0, cat.1);
                self.kinds[catn].n += 1;
                let ts = self.time(ts.0, ts.1);
                let dur = if dur.0 != 0 { self.dur(dur.0, dur.1) } else { 0 };
                if kind < 0 {
                    let name = decode(&buf[name.0..name.1]);
                    self.b.marks.push(crate::perf::builder::Mark { name, ts, dur });
                    return Some(p);
                }
                let kind = kind as Kind;
                let r = if args.0 != 0 && kind != k::PYTHON { self.refs(args.0 + 1, args.1, kind) } else { 0 };
                let thread = self.thread(pid, tid);
                let name = self.name_id(name.0, name.1);
                self.b.push(thread, kind, name, ts, dur, r, args.0 as u64, (args.1 - args.0) as u32);
            }
            b'M' => {
                self.b.saw("names and sort order", 1);
                let what = &buf[name.0..name.1];
                if let Some(Value::Object(a)) = self.json(args.0, args.1) {
                    if what == b"thread_name" {
                        let t = self.thread(pid, tid);
                        self.b.threads[t as usize].name = js_string(a.get("name"));
                    } else if what == b"process_labels" {
                        let pid = self.id(pid.0, pid.1);
                        self.b.proc_labels.insert(pid, js_string(a.get("labels")));
                    }
                }
            }
            b'i' | b'I' => {
                let ts = self.time(ts.0, ts.1);
                self.instant(cat, pid, tid, name, ts, args);
            }
            b'C' => {
                self.b.saw("counter samples", 1);
                let ts = self.time(ts.0, ts.1);
                let a = self.json(args.0, args.1);
                // cuspy names every GPU's counters the same and tells them apart by pid.
                let pid = self.id(pid.0, pid.1).to_string();
                let gpu = GPU.find(&pid).map(|m| m.as_str().to_owned());
                let name = decode(&buf[name.0..name.1]);
                let label = [gpu.unwrap_or_default(), name].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
                if let Some(Value::Object(a)) = a {
                    let many = a.len() > 1;
                    for (key, v) in &a {
                        if let Some(v) = v.as_f64().filter(|_| v.is_number()) {
                            let n = if many { format!("{label} {key}") } else { label.clone() };
                            self.b.counter(&n, "", ts, v);
                        }
                    }
                }
            }
            b's' | b'f' | b't' => {
                let idv = if id.1 - id.0 > 12 { self.number(id.0, id.1) } else { 0.0 };
                let (_, catn) = self.kind(cat.0, cat.1);
                if idv >= DEPENDENCY && self.kinds[catn].cat == "ac2g" {
                    self.b.saw("graph dependencies", 1);
                    let w = Wait { id: idv as u64, thread: self.thread(pid, tid), ts: self.time(ts.0, ts.1) };
                    if ph == b's' { self.b.waits_from.push(w) } else { self.b.waits_to.push(w) }
                } else {
                    self.kinds[catn].n += 1; // redrawn from the ids they were made from
                }
            }
            _ => *self.others.entry(ph).or_insert(0) += 1,
        }
        Some(p)
    }

    fn instant(
        &mut self,
        cat: (usize, usize),
        pid: (usize, usize),
        tid: (usize, usize),
        name: (usize, usize),
        ts: i64,
        args: (usize, usize),
    ) {
        let (kind, catn) = self.kind(cat.0, cat.1);
        let name = decode(&self.buf[name.0..name.1]);
        if kind != k::MEMORY as i16 {
            self.b.saw("moments", 1);
            self.b.marks.push(crate::perf::builder::Mark { name, ts, dur: 0 });
            return;
        }
        self.kinds[catn].n += 1;
        let a = match self.json(args.0, args.1) {
            Some(Value::Object(a)) => a,
            _ => Default::default(),
        };
        let num = |k: &str| a.get(k).and_then(Value::as_f64);
        // Type 0 is the CPU allocator.
        let gpu = if num("Device Type") == Some(0.0) { -1 } else { num("Device Id").map_or(-1, |d| d as i32) };
        let r = match num("Bytes") {
            Some(b) => self.b.alloc(b, gpu),
            None => 0,
        };
        let thread = self.thread(pid, tid);
        let name = self.b.name_owned(name);
        self.b.push(thread, k::MEMORY, name, ts, 0, r, args.0 as u64, (args.1 - args.0) as u32);
        if gpu >= 0 && a.contains_key("Total Allocated") {
            self.b.counter(&format!("GPU {gpu} memory reserved"), "bytes", ts, num("Total Reserved").unwrap_or(f64::NAN));
            self.b.counter(&format!("GPU {gpu} memory allocated"), "bytes", ts, num("Total Allocated").unwrap_or(f64::NAN));
        }
    }

    /// The id that ties an event to its counterpart; p is just inside args.
    fn refs(&self, mut p: usize, end: usize, kind: Kind) -> u32 {
        let buf = self.buf;
        let range = kind == k::ANNOTATION || kind == k::GPU_ANNOTATION; // a range and its GPU side share an External id
        let (mut seq, mut bwd) = (-1i64, false);
        while p < end {
            while p < end && (buf[p] <= 32 || buf[p] == b',') {
                p += 1
            }
            if p >= end || buf[p] == b'}' {
                break;
            }
            let kk = p + 1;
            let Some(q) = self.string(p) else { break };
            p = q;
            let len = p - 1 - kk;
            while p < end && (buf[p] <= 32 || buf[p] == b':') {
                p += 1
            }
            let v = p;
            let Some(q) = self.value(p) else { break };
            p = q;
            let key = &buf[kk..kk + len];
            if range && key == b"External id" {
                return to_u32(self.number(v, p));
            }
            if key == b"correlation" {
                return to_u32(self.number(v, p));
            }
            if key == b"Sequence number" {
                let s = self.number(v, p);
                seq = if s.is_finite() { s as i64 } else { -1 };
            }
            if key == b"Fwd thread id" {
                bwd = self.number(v, p) > 0.0;
            }
        }
        pack_seq(seq, bwd)
    }

    fn kind(&mut self, p: usize, q: usize) -> (i16, usize) {
        let key = &self.buf[p..q];
        if let Some(i) = self.kinds.get_index_of(key) {
            return (self.kinds[i].kind, i);
        }
        let cat = decode(key);
        let kind = if cat == "Trace" { -1 } else { kind_of(&cat) as i16 };
        let (i, _) = self.kinds.insert_full(key, Cat { cat, kind, n: 0 });
        (kind, i)
    }

    fn thread(&mut self, pid: (usize, usize), tid: (usize, usize)) -> u32 {
        let pid = self.id(pid.0, pid.1);
        let tid = self.id(tid.0, tid.1);
        if let Some((a, b, t)) = &self.last
            && *a == pid
            && *b == tid
        {
            return *t;
        }
        let t = self.b.thread(&pid, &tid);
        self.last = Some((pid, tid, t));
        t
    }

    /// Name ids looked up by raw bytes, so a repeated name is never decoded twice.
    fn name_id(&mut self, p: usize, q: usize) -> u32 {
        let raw = &self.buf[p..q];
        if let Some(&id) = self.ids.get(raw) {
            return id;
        }
        let mut s = decode(raw);
        if s.contains('\\')
            && let Ok(Value::String(u)) = serde_json::from_str(&format!("\"{s}\""))
        {
            s = u;
        }
        let id = self.b.name_owned(s);
        self.ids.insert(raw, id);
        id
    }
}

static GPU: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(r"^GPU \d+").unwrap());

/// An integer, if that is all the text is.
#[inline]
fn int(s: &[u8]) -> Option<i64> {
    let (neg, d) = match s.first()? {
        b'-' => (true, &s[1..]),
        _ => (false, s),
    };
    if d.is_empty() || d.len() > 18 || !d.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let v = d.iter().fold(0i64, |v, &c| v * 10 + (c - b'0') as i64);
    Some(if neg { -v } else { v })
}

/// JavaScript's `x >>> 0`.
fn to_u32(v: f64) -> u32 {
    if !v.is_finite() {
        return 0;
    }
    (v.trunc().rem_euclid(4294967296.0)) as u32
}

/// JavaScript's String(x ?? '').
fn js_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
    }
}
