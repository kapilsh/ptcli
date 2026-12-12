//! Answers built from the model's: where GPU time came from in the source,
//! what each step cost, what looks wrong, and what changed between two traces.
//! The command line and the TUI both show these.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::perf::kinds::{Group, g, is_gpu_work, k};
use crate::perf::model::{Model, Row, Track, Windows};

// ---- where GPU time came from ---------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum By {
    /// The innermost function of your own Python (needs with_stack=True).
    Source,
    /// The innermost nn.Module (needs with_stack=True or with_modules).
    Module,
    /// The outermost op: the one your code called.
    Op,
    /// The innermost record_function range, other than the step.
    Range,
}

#[derive(Clone, Debug)]
pub struct Blame {
    pub key: String,
    /// The Python frame, when by source: (file, line, function).
    pub frame: Option<(String, u32, String)>,
    /// Run by the backward of what this is.
    pub backward: bool,
    pub gpu: i64,
    pub count: u64,
    /// GPU work under it by name, most first.
    pub kernels: Vec<(u32, i64, u64)>,
    /// One launch, to look at with `show`.
    pub example: Option<usize>,
}

static FRAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.*)\((\d+)\): (.*)$").unwrap());

/// (file, line, function) of a Python frame's name, `path/to/file.py(12): fn`.
pub fn frame_of(name: &str) -> Option<(String, u32, String)> {
    let c = FRAME.captures(name)?;
    Some((c[1].to_owned(), c[2].parse().ok()?, c[3].to_owned()))
}

/// Python's standard library, which a scrubbed trace names without a path.
const STDLIB: &[&str] = &[
    "abc",
    "argparse",
    "ast",
    "asyncio",
    "base_events",
    "bisect",
    "builtins",
    "codecs",
    "collections",
    "concurrent",
    "contextlib",
    "copy",
    "copyreg",
    "dataclasses",
    "datetime",
    "dis",
    "enum",
    "events",
    "functools",
    "genericpath",
    "glob",
    "heapq",
    "importlib",
    "inspect",
    "io",
    "itertools",
    "json",
    "linecache",
    "logging",
    "math",
    "multiprocessing",
    "numbers",
    "operator",
    "os",
    "pathlib",
    "pickle",
    "pkgutil",
    "posixpath",
    "queue",
    "random",
    "re",
    "reprlib",
    "runpy",
    "selectors",
    "shutil",
    "signal",
    "socket",
    "sre_compile",
    "sre_parse",
    "string",
    "subprocess",
    "tempfile",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "tokenize",
    "traceback",
    "types",
    "typing",
    "unittest",
    "uuid",
    "warnings",
    "weakref",
    "_weakrefset",
    "__init__",
];

/// A path as a person would type it: from the current directory, or from ~.
pub fn tidy_path(file: &str) -> String {
    static PLACES: LazyLock<(String, String)> = LazyLock::new(|| {
        let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_default();
        let home = std::env::var("HOME").unwrap_or_default();
        (cwd, home)
    });
    let (cwd, home) = &*PLACES;
    if !cwd.is_empty()
        && cwd != "/"
        && let Some(r) = file.strip_prefix(cwd.as_str()).and_then(|r| r.strip_prefix('/'))
    {
        return r.to_owned();
    }
    if !home.is_empty()
        && let Some(r) = file.strip_prefix(home.as_str())
    {
        return format!("~{r}");
    }
    file.to_owned()
}

/// Is a frame in somebody else's code: Python itself, torch, or an installed package?
pub fn is_library(file: &str) -> bool {
    if file.starts_with('<') {
        return true;
    }
    let f = file.replace('\\', "/");
    // Installed packages, Python itself, and code fetched at run time (Hugging Face hub kernels, Triton's cache).
    for dir in ["site-packages/", "dist-packages/", "/lib/python3", "/lib64/python3", "/.cache/", "huggingface/hub/", "/.triton/"] {
        if f.contains(dir) {
            return true;
        }
    }
    for lib in ["torch/", "triton/", "functorch/", "transformers/", "accelerate/", "deepspeed/", "apex/", "numpy/"] {
        if f.starts_with(lib) || f.contains(&format!("/{lib}")) {
            return true;
        }
    }
    let base = f.rsplit('/').next().unwrap_or(&f);
    !f.contains('/') && STDLIB.contains(&base.trim_end_matches(".py"))
}

impl Model {
    /// A track of a thread, by group.
    pub fn track(&self, thread: u32, group: Group) -> Option<&Track> {
        self.tracks.iter().find(|t| t.thread == thread && t.group == group)
    }

    /// What is running on a track at a (doubled) time, outermost first.
    pub fn stack_at(&self, t: &Track, t2: i64) -> Vec<usize> {
        let mut out = vec![];
        for l in t.lane..t.lane + t.lanes {
            match self.event_at2(l as usize, t2) {
                Some(e) => out.push(e),
                None => break, // stacks nest: nothing deeper either
            }
        }
        out
    }

    /// The Python stack of whatever made call or op i, outermost first (frames, not modules).
    pub fn python_at(&self, i: usize) -> Vec<usize> {
        let th = self.track_of(i).thread;
        self.track(th, g::PYTHON).map_or(vec![], |t| self.stack_at(t, self.mid2(i)))
    }

    /// The innermost frame of the user's own code around event i, else the innermost frame.
    pub fn user_frame(&self, i: usize, all_frames: bool) -> Option<usize> {
        let frames = self.python_at(i);
        let named: Vec<usize> = frames.iter().copied().filter(|&f| self.kind[f] == k::PYTHON).collect();
        if !all_frames
            && let Some(&f) = named.iter().rev().find(|&&f| frame_of(self.name_of(f)).is_some_and(|(file, _, _)| !is_library(&file)))
        {
            return Some(f);
        }
        named.last().copied()
    }

    /// The forward op behind a backward event: from the innermost op outwards,
    /// the first whose autograd partner is known.
    pub fn forward_of(&self, i: usize) -> Option<usize> {
        let mut ops: Vec<usize> = self.parents(i).into_iter().filter(|&p| self.kind[p] == k::OP).collect();
        if self.kind[i] == k::OP {
            ops.push(i);
        }
        ops.iter().rev().find_map(|&op| if self.refs[op] & 1 == 1 { self.partner_of(op) } else { None })
    }

    /// GPU time by where in the program it was asked for.
    pub fn blame(&self, by: By, w: &Windows, all_frames: bool) -> Vec<Blame> {
        use rayon::prelude::*;
        let work: Vec<usize> = self
            .tracks
            .iter()
            .filter(|t| t.group == g::GPU)
            .flat_map(|t| t.lo as usize..t.hi as usize)
            .filter(|&i| is_gpu_work(self.kind[i]) && w.has(self.ts[i]))
            .collect();
        let mut launches: Vec<usize> = work.iter().filter_map(|&i| self.launch_of(i)).collect();
        launches.sort_unstable();
        launches.dedup();
        // Fill what the workers will read before they start (see model::Cache).
        self.short_names();
        if let Some(&l) = launches.first() {
            self.blame_key(l, by, all_frames);
        }
        if let Some(op) = (0..self.n).find(|&i| self.kind[i] == k::OP && self.refs[i] != 0) {
            self.partner_of(op);
        }
        let keys: HashMap<usize, (String, Option<(String, u32, String)>, bool)> =
            launches.par_iter().map(|&l| (l, self.blame_key(l, by, all_frames))).collect();
        let mut rows: HashMap<String, Blame> = HashMap::new();
        {
            for &i in &work {
                let l = self.launch_of(i);
                let (key, frame, backward) = match l {
                    None => ("(launch not recorded)".to_owned(), None, false),
                    Some(l) => keys[&l].clone(),
                };
                let r = rows.entry(key.clone()).or_insert_with(|| Blame {
                    key,
                    frame,
                    backward,
                    gpu: 0,
                    count: 0,
                    kernels: vec![],
                    example: l,
                });
                r.gpu += self.dur[i];
                r.count += 1;
                match r.kernels.iter_mut().find(|x| x.0 == self.name[i]) {
                    Some(x) => {
                        x.1 += self.dur[i];
                        x.2 += 1
                    }
                    None => r.kernels.push((self.name[i], self.dur[i], 1)),
                }
            }
        }
        let mut out: Vec<Blame> = rows.into_values().collect();
        for r in &mut out {
            r.kernels.sort_by(|a, b| b.1.cmp(&a.1));
        }
        out.sort_by(|a, b| b.gpu.cmp(&a.gpu).then_with(|| a.key.cmp(&b.key)));
        out
    }

    fn blame_key(&self, l: usize, by: By, all_frames: bool) -> (String, Option<(String, u32, String)>, bool) {
        let th = self.track_of(l).thread;
        let mid = self.mid2(l);
        let in_group = |thread: u32, t2: i64, group: Group| self.track(thread, group).map_or(vec![], |t| self.stack_at(t, t2));
        match by {
            By::Source | By::Module => {
                let group = if by == By::Source { g::PYTHON } else { g::MODULE };
                let pick = |at: usize| -> Option<usize> {
                    if by == By::Source {
                        self.user_frame(at, all_frames)
                    } else {
                        in_group(self.track_of(at).thread, self.mid2(at), group).last().copied()
                    }
                };
                let (found, backward) = match pick(l) {
                    Some(f) => (Some(f), false),
                    // Backward runs in C++ on autograd's thread. Its forward has the Python.
                    None => match self.forward_of(l) {
                        Some(fw) => (pick(fw), true),
                        None => (None, false),
                    },
                };
                let Some(f) = found else {
                    let why = if self.tracks.iter().all(|t| t.group != group) {
                        if by == By::Source {
                            "(no Python stack: profile with with_stack=True)"
                        } else {
                            "(no modules: profile with with_stack=True)"
                        }
                    } else if backward {
                        if by == By::Source { "(backward of code outside Python)" } else { "(backward of work outside any module)" }
                    } else if by == By::Source {
                        "(outside Python)"
                    } else {
                        "(outside any module)"
                    };
                    return (why.to_owned(), None, false);
                };
                let name = self.name_of(f);
                let frame = if by == By::Source { frame_of(name) } else { None };
                let shown = match &frame {
                    Some((file, line, func)) => format!("{}:{line} {func}", tidy_path(file)),
                    None => self.short(f),
                };
                (if backward { format!("{shown} (backward)") } else { shown }, frame, backward)
            }
            By::Op => {
                let ops = in_group(th, mid, g::OP);
                match ops.first() {
                    Some(&o) if self.kind[o] == k::OP => (self.name_of(o).to_owned(), None, false),
                    _ => (format!("(outside any op) {}", self.name_of(l)), None, false),
                }
            }
            By::Range => {
                let ranges = in_group(th, mid, g::ANNOTATION);
                match ranges.iter().rev().find(|&&r| !self.name_of(r).starts_with("ProfilerStep")) {
                    Some(&r) => (self.name_of(r).to_owned(), None, false),
                    None => ("(no range)".to_owned(), None, false),
                }
            }
        }
    }
}

// ---- steps --------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct StepCost {
    pub step: u64,
    pub i: usize,
    pub start: i64,
    pub dur: i64,
    /// per device: (id, busy ns)
    pub busy: Vec<(i64, i64)>,
    pub kernels: u64,
    pub compute: i64,
    pub comm: i64,
    pub memory: i64,
    pub wait: i64,
}

impl Model {
    pub fn step_costs(&self) -> Vec<StepCost> {
        self.steps()
            .iter()
            .map(|s| {
                let w = Windows(vec![(s.start, s.end)]);
                let (compute, comm, memory) = self.gpu_mix(&w);
                let kernels = self
                    .tracks
                    .iter()
                    .filter(|t| t.group == g::GPU)
                    .map(|t| (t.lo as usize..t.hi as usize).filter(|&i| w.has(self.ts[i])).count() as u64)
                    .sum();
                StepCost {
                    step: s.step,
                    i: s.i,
                    start: s.start,
                    dur: s.end - s.start,
                    busy: self.devices().iter().map(|d| (d.id, d.busy_in(s.start, s.end))).collect(),
                    kernels,
                    compute,
                    comm,
                    memory,
                    wait: self.waits(&w).iter().map(|&i| self.dur[i]).sum(),
                }
            })
            .collect()
    }

    /// The stretch to judge a trace by: its steps if it has any, else all of it.
    pub fn body(&self) -> Windows {
        let s = self.steps();
        if s.is_empty() { Windows(vec![(0, self.span)]) } else { Windows(s.iter().map(|s| (s.start, s.end)).collect()) }
    }
}

// ---- what looks wrong -------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Finding {
    /// A stable name for the rule, for scripts: gpu-idle, host-sync, ...
    pub rule: &'static str,
    pub title: String,
    pub detail: String,
    /// An event to look at, with `show`.
    pub example: Option<usize>,
    /// The command that shows more.
    pub next: String,
}

impl Model {
    pub fn findings(&self) -> Vec<Finding> {
        use crate::perf::format::{count, pct, time};
        let mut out = vec![];
        let body = self.body();
        let span = body.len().max(1);
        let per = if self.steps().is_empty() { String::new() } else { " of the steps' time".into() };

        // The GPU stood idle.
        for d in self.devices() {
            let busy: i64 = body.0.iter().map(|&(a, b)| d.busy_in(a, b)).sum();
            let idle = 1.0 - busy as f64 / span as f64;
            if idle < 0.25 {
                continue;
            }
            let gaps: Vec<_> =
                self.idle_gaps(d, 400).into_iter().filter(|gp| body.0.iter().any(|&(a, b)| gp.start < b && gp.end > a)).collect();
            let mut causes: HashMap<String, (i64, usize)> = HashMap::new();
            for gp in &gaps {
                let key = gp.cause.map_or("(nothing on the main thread)".to_owned(), |c| self.short(c));
                let e = causes.entry(key).or_insert((0, gp.cause.unwrap_or(usize::MAX)));
                e.0 += gp.end - gp.start;
            }
            let mut causes: Vec<_> = causes.into_iter().collect();
            causes.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            let top: Vec<String> = causes.iter().take(3).map(|(k, (t, _))| format!("{k} ({})", time(*t))).collect();
            out.push(Finding {
                rule: "gpu-idle",
                title: format!("GPU {} was idle {}{per}", d.id, pct(idle)),
                detail: if top.is_empty() {
                    String::new()
                } else {
                    format!("The main thread was in, during the longest gaps: {}.", top.join(", "))
                },
                example: causes.first().map(|c| c.1.1).filter(|&x| x != usize::MAX),
                next: "gaps".into(),
            });
        }

        // The CPU stood still waiting for the GPU.
        let waits = self.waits(&body);
        let waited: i64 = waits.iter().map(|&i| self.dur[i]).sum();
        if waited as f64 > span as f64 * 0.05 {
            let mut from: HashMap<String, (i64, u64, usize)> = HashMap::new();
            for &i in &waits {
                let key = self.user_frame(i, false).map_or_else(
                    || self.parents(i).first().map_or_else(|| self.short(i), |&p| self.short(p)),
                    |f| frame_of(self.name_of(f)).map_or(self.short(f), |(file, line, func)| format!("{}:{line} {func}", tidy_path(&file))),
                );
                let e = from.entry(key).or_insert((0, 0, i));
                e.0 += self.dur[i];
                e.1 += 1;
            }
            let mut from: Vec<_> = from.into_iter().collect();
            from.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            let top: Vec<String> = from.iter().take(3).map(|(k, (t, n, _))| format!("{k} ({}, {}×)", time(*t), count(*n))).collect();
            out.push(Finding {
                rule: "host-sync",
                title: format!("The main thread waited for the GPU {} ({}{per}) in {} calls", time(waited), pct(waited as f64 / span as f64), count(waits.len() as u64)),
                detail: format!(
                    "A wait is a sync: .item(), .cpu(), .tolist(), printing a tensor, torch.cuda.synchronize(). It is fine at the end of a step and costly inside one. From: {}.",
                    top.join(", ")
                ),
                example: from.first().map(|f| f.1.2),
                next: "events --kind runtime --grep Synchronize".into(),
            });
        }

        // Many small kernels: the GPU waits on the launches.
        let kernels = self.kernel_stats(&body);
        let (n, total): (u64, i64) = kernels.iter().fold((0, 0), |(n, t), r| (n + r.count, t + r.total));
        if n > 0 {
            let avg = total / n as i64;
            let busy: i64 = self.devices().first().map_or(0, |d| body.0.iter().map(|&(a, b)| d.busy_in(a, b)).sum());
            if avg < 15_000 && n as f64 / (span as f64 / 1e6) > 20.0 && (busy as f64) < span as f64 * 0.8 {
                out.push(Finding {
                    rule: "small-kernels",
                    title: format!("{} GPU kernels and copies averaging {}", count(n), time(avg)),
                    detail: "At this size the CPU's cost of launching each one (around 5 µs) is as much as the work, so the GPU waits on the launches. torch.compile, CUDA graphs or fusing ops cut the number.".into(),
                    example: None,
                    next: "kernels".into(),
                });
            }
        }

        // Copies from memory that is not pinned.
        let pageable: Vec<&Row> = kernels.iter().filter(|r| self.names[r.id as usize].contains("Pageable")).collect();
        let pt: i64 = pageable.iter().map(|r| r.total).sum();
        if pt as f64 > span as f64 * 0.01 {
            out.push(Finding {
                rule: "pageable-copy",
                title: format!("{} spent copying to or from pageable memory ({} copies)", time(pt), count(pageable.iter().map(|r| r.count).sum())),
                detail: "A copy from memory that is not pinned goes through a staging buffer and cannot overlap other work. Pin it: tensor.pin_memory(), or DataLoader(pin_memory=True), and copy with non_blocking=True.".into(),
                example: pageable.first().map(|r| r.longest),
                next: "kernels --grep Pageable".into(),
            });
        }

        // Steps that took much longer than the others.
        let steps = self.step_costs();
        if steps.len() >= 3 {
            let mut d: Vec<i64> = steps.iter().map(|s| s.dur).collect();
            d.sort();
            let median = d[d.len() / 2];
            let slow: Vec<&StepCost> = steps.iter().filter(|s| s.dur as f64 > median as f64 * 1.25).collect();
            if let Some(worst) = slow.iter().max_by_key(|s| s.dur) {
                out.push(Finding {
                    rule: "slow-step",
                    title: format!(
                        "{} of {} steps took over 1.25× the median {}; step {} took {}",
                        slow.len(),
                        steps.len(),
                        time(median),
                        worst.step,
                        time(worst.dur)
                    ),
                    detail: "The first steps are often slow (warm-up, autotuning, allocator growth); a slow step later on is worth a look."
                        .into(),
                    example: Some(worst.i),
                    next: "steps".into(),
                });
            }
        }

        // Collectives the compute did not hide.
        for d in self.devices() {
            let (exposed, comm) = self.exposed_comm(d.id, &body);
            if comm > 0 && exposed as f64 > span as f64 * 0.05 {
                out.push(Finding {
                    rule: "exposed-comm",
                    title: format!("{} of communication on GPU {} ran with no compute beside it ({} of {})", time(exposed), d.id, pct(exposed as f64 / comm as f64), time(comm)),
                    detail: "Time the GPU spends only on collectives is time the step waits on the network. Overlap them with compute (bucketing in DDP/FSDP, prefetching).".into(),
                    example: None,
                    next: "kernels --grep nccl".into(),
                });
            }
        }

        // Failed allocations.
        let oom = self.out_of_memory();
        if let Some(&first) = oom.first() {
            out.push(Finding {
                rule: "out-of-memory",
                title: format!("{} allocation{} failed: {}", oom.len(), if oom.len() > 1 { "s" } else { "" }, self.short(first)),
                detail: "PyTorch raised OutOfMemoryError here; what was allocated before it is in the memory events.".into(),
                example: Some(first),
                next: "events --kind memory".into(),
            });
        }

        // The profiler's own cost.
        let overhead: i64 =
            self.tracks.iter().filter(|t| t.group == g::OVERHEAD).map(|t| (t.lo..t.hi).map(|i| self.dur[i as usize]).sum::<i64>()).sum();
        if overhead as f64 > self.span as f64 * 0.05 {
            out.push(Finding {
                rule: "profiler-overhead",
                title: format!("The profiler itself took {} ({})", time(overhead), pct(overhead as f64 / self.span as f64)),
                detail: "Times nearby are inflated by it. with_stack and record_shapes cost the most; profile fewer steps or turn those off to check a number.".into(),
                example: None,
                next: "events --kind overhead".into(),
            });
        }
        out
    }

    /// ns of collectives on a device with no compute running beside them, and their total busy time.
    pub fn exposed_comm(&self, device: i64, w: &Windows) -> (i64, i64) {
        let comm = |name: u32| crate::perf::kinds::is_comm_name(&self.names[name as usize]);
        let (mut c, mut x): (Vec<(i64, i64)>, Vec<(i64, i64)>) = (vec![], vec![]);
        for t in self.tracks.iter().filter(|t| t.group == g::GPU && self.threads[t.thread as usize].device == device) {
            for i in t.lo as usize..t.hi as usize {
                if !w.has(self.ts[i]) {
                    continue;
                }
                if self.kind[i] == k::KERNEL && comm(self.name[i]) {
                    c.push((self.ts[i], self.end(i)))
                } else if self.kind[i] == k::KERNEL {
                    x.push((self.ts[i], self.end(i)))
                }
            }
        }
        let c = merge(c);
        let x = merge(x);
        let total: i64 = c.iter().map(|(a, b)| b - a).sum();
        let mut covered = 0;
        let mut j = 0;
        for &(a, b) in &c {
            while j < x.len() && x[j].1 <= a {
                j += 1
            }
            let mut k = j;
            while k < x.len() && x[k].0 < b {
                covered += b.min(x[k].1) - a.max(x[k].0);
                k += 1;
            }
        }
        (total - covered, total)
    }
}

fn merge(mut v: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    v.sort();
    let mut out: Vec<(i64, i64)> = vec![];
    for (a, b) in v {
        match out.last_mut() {
            Some(z) if a <= z.1 => z.1 = z.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

// ---- two traces ---------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Change {
    pub name: String,
    pub a: i64,
    pub b: i64,
    pub calls_a: f64,
    pub calls_b: f64,
}

/// Rows of two tables by name, scaled by `sa` and `sb` (1 / steps, to compare per step).
pub fn compare(ma: &Model, a: &[Row], sa: f64, mb: &Model, b: &[Row], sb: f64, value: fn(&Row) -> i64) -> Vec<Change> {
    let mut by: indexmap::IndexMap<&str, Change> = indexmap::IndexMap::new();
    for r in a {
        let n = ma.names[r.id as usize].as_str();
        let e = by.entry(n).or_insert(Change { name: n.to_owned(), a: 0, b: 0, calls_a: 0.0, calls_b: 0.0 });
        e.a += (value(r) as f64 * sa) as i64;
        e.calls_a += r.count as f64 * sa;
    }
    for r in b {
        let n = mb.names[r.id as usize].as_str();
        let e = by.entry(n).or_insert(Change { name: n.to_owned(), a: 0, b: 0, calls_a: 0.0, calls_b: 0.0 });
        e.b += (value(r) as f64 * sb) as i64;
        e.calls_b += r.count as f64 * sb;
    }
    let mut out: Vec<Change> = by.into_values().collect();
    out.sort_by(|x, y| (y.b - y.a).abs().cmp(&(x.b - x.a).abs()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn library_frames() {
        assert!(is_library("torch/nn/modules/module.py"));
        assert!(is_library("/usr/lib/python3.12/threading.py"));
        assert!(is_library("/home/u/.venv/lib/python3.12/site-packages/transformers/x.py"));
        assert!(is_library("typing.py"));
        assert!(is_library("<built-in method item>"));
        assert!(!is_library("make_traces.py"));
        assert!(!is_library("/home/u/proj/train.py"));
        assert_eq!(frame_of("make_traces.py(41): forward"), Some(("make_traces.py".into(), 41, "forward".into())));
    }
}
