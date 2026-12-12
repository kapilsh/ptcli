//! `torchcli perf`: what can be asked of a profiler trace, and how answers are printed.

pub mod diff;
pub mod events;
pub mod report;
pub mod tui;

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use regex::Regex;
use serde_json::{Value, json};
use torchcli::perf::Model;
use torchcli::perf::format::{count, parse_time, time};
use torchcli::perf::model::Windows;

pub use super::{Out, arg};

pub const LONG_ABOUT: &str = "PyTorch profiler traces in the terminal: where the time went, and why.

Reads what torch.profiler writes: Kineto's Chrome trace JSON (.json, .json.gz,
.json.zst) and cuspy's Perfetto .pftrace. Every number is held to an outside
witness: PyTorch's key_averages(), the links in the file, and Perfetto's engine.

Start with `torchcli perf TRACE`, which is `torchcli perf summary TRACE`. Times are
from the start of the trace; units are written out (12ms, 3.5us, 2s; a bare number
is µs).";

/// Which part of a trace to count.
#[derive(Args, Clone, Default)]
pub struct Scope {
    /// Only ProfilerStep#N (a list: --step 3,4)
    #[arg(long, value_delimiter = ',', value_name = "N")]
    pub step: Vec<u64>,
    /// Only inside record_function ranges whose name matches (a regex)
    #[arg(long, value_name = "REGEX")]
    pub range: Option<String>,
    /// Only between two times from the start, e.g. 10ms..25ms, ..5ms, 1s..
    #[arg(long, value_name = "FROM..TO")]
    pub window: Option<String>,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum OpsBy {
    /// ATen and autograd ops
    Ops,
    /// CUDA runtime and driver calls
    Calls,
    /// record_function ranges
    Ranges,
    /// nn.Modules
    Modules,
    /// Python functions
    Python,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum OpsSort {
    Total,
    #[value(name = "self")]
    SelfTime,
    Gpu,
    Count,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum BlameBy {
    /// The innermost function of your own Python code (needs with_stack=True)
    Source,
    /// The innermost nn.Module
    Module,
    /// The outermost op: the one your code called
    Op,
    /// The innermost record_function range
    Range,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// The whole picture: GPU use, steps, top kernels and ops, idle time, and what looks wrong
    Summary {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Rows per table
        #[arg(long, default_value_t = 5)]
        top: usize,
    },
    /// GPU kernels, copies and memsets by name: time, calls, average, longest
    Kernels {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Rows to show
        #[arg(long, default_value_t = 20)]
        top: usize,
        /// Only names that match (a regex, case ignored)
        #[arg(long, short)]
        grep: Option<String>,
        /// Full C++ names, not the short ones
        #[arg(long, short = 'F')]
        full: bool,
    },
    /// CPU-side tables, as PyTorch's key_averages(): ops, CUDA calls, ranges, modules, Python
    Ops {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Which table
        #[arg(long, value_enum, default_value_t = OpsBy::Ops)]
        by: OpsBy,
        /// Order of the rows
        #[arg(long, value_enum, default_value_t = OpsSort::Total)]
        sort: OpsSort,
        /// Rows to show
        #[arg(long, default_value_t = 20)]
        top: usize,
        /// Only names that match (a regex, case ignored)
        #[arg(long, short)]
        grep: Option<String>,
        /// Full C++ names, not the short ones
        #[arg(long, short = 'F')]
        full: bool,
    },
    /// GPU time by what asked for it: functions of your code, modules, ops or ranges
    Blame {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// What to charge GPU time to
        #[arg(long, value_enum, default_value_t = BlameBy::Source)]
        by: BlameBy,
        /// Rows to show
        #[arg(long, default_value_t = 20)]
        top: usize,
        /// Count the innermost frame, even in torch or the standard library
        #[arg(long)]
        all_frames: bool,
        /// Only names that match (a regex, case ignored)
        #[arg(long, short)]
        grep: Option<String>,
    },
    /// The longest stretches each GPU had nothing to do, and what the CPU was doing then
    Gaps {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        /// Rows to show
        #[arg(long, default_value_t = 15)]
        top: usize,
        /// Only gaps at least this long (e.g. 100us)
        #[arg(long)]
        min: Option<String>,
    },
    /// Each ProfilerStep: its time, GPU use, kernels, copies, collectives and syncs
    Steps {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
    },
    /// What changed between two traces: time per step, GPU use, kernels and ops
    Diff {
        before: PathBuf,
        after: PathBuf,
        /// Rows to show
        #[arg(long, default_value_t = 15)]
        top: usize,
        /// Compare totals, not per step
        #[arg(long)]
        total: bool,
        /// Full C++ names, not the short ones
        #[arg(long, short = 'F')]
        full: bool,
    },
    /// Find events: by name, kind, thread, length; listed by start or length
    Events {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Names that match (a regex, case ignored)
        #[arg(long, short)]
        grep: Option<String>,
        /// Kinds: op, range, python, module, runtime, driver, kernel, memcpy, memset, gpu-range, sync, overhead, memory, graph-node, other, or gpu (kernel+memcpy+memset)
        #[arg(long, value_delimiter = ',')]
        kind: Vec<String>,
        /// Threads whose label matches (a regex), e.g. 'main', 'GPU 0', 'stream 7'
        #[arg(long)]
        thread: Option<String>,
        /// At least this long (e.g. 50us)
        #[arg(long)]
        min: Option<String>,
        /// Longest first, not in order of time
        #[arg(long)]
        longest: bool,
        /// Events to list
        #[arg(long, default_value_t = 30)]
        limit: usize,
        /// Full C++ names, not the short ones
        #[arg(long, short = 'F')]
        full: bool,
    },
    /// One event: what it is inside, what launched it, what it launched, its args
    Show {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
        /// Event ids, as `events`, `kernels` and the rest print them
        #[arg(required = true)]
        ids: Vec<usize>,
    },
    /// What is in the file: format, devices, threads, counters, and a count of every record
    Info {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
    },
    /// A timeline to look around in, with the tables beside it
    Tui {
        /// The trace: .json, .json.gz, .json.zst or .pftrace(.gz); - for standard input
        file: PathBuf,
    },
    /// Every event, one JSON line each (for checking against Perfetto)
    #[command(hide = true)]
    Dump { file: PathBuf },
}

pub fn run(out: &Out, cmd: Cmd) -> Result<()> {
    match cmd {
        Cmd::Summary { file, scope, top } => report::summary(out, &file, &load(&file)?, &scope, top),
        Cmd::Kernels { file, scope, top, grep, full } => report::kernels(out, &file, &load(&file)?, &scope, top, grep.as_deref(), full),
        Cmd::Ops { file, scope, by, sort, top, grep, full } => {
            report::ops(out, &file, &load(&file)?, &scope, by, sort, top, grep.as_deref(), full)
        }
        Cmd::Blame { file, scope, by, top, all_frames, grep } => {
            report::blame(out, &file, &load(&file)?, &scope, by, top, all_frames, grep.as_deref())
        }
        Cmd::Gaps { file, top, min } => report::gaps(out, &file, &load(&file)?, top, min.as_deref()),
        Cmd::Steps { file } => report::steps(out, &file, &load(&file)?),
        Cmd::Diff { before, after, top, total, full } => {
            let (a, b) = rayon::join(|| load(&before), || load(&after));
            diff::diff(out, (&before, &a?), (&after, &b?), top, total, full)
        }
        Cmd::Events { file, scope, grep, kind, thread, min, longest, limit, full } => {
            let q = events::Query { grep, kind, thread, min, longest, limit, full };
            events::events(out, &file, &load(&file)?, &scope, &q)
        }
        Cmd::Show { file, ids } => events::show(out, &file, &load(&file)?, &ids),
        Cmd::Info { file } => report::info(out, &file, &load(&file)?),
        Cmd::Tui { file } => tui::run(&file, load(&file)?),
        Cmd::Dump { file } => report::dump(&load(&file)?),
    }
}

fn load(path: &Path) -> Result<Model> {
    torchcli::perf::load(path).map_err(|e| super::at_path(path, e))
}

/// Microseconds, as JSON.
pub fn us(ns: i64) -> Value {
    json!(ns as f64 / 1000.0)
}

pub fn regex(s: &str) -> Result<Regex> {
    Ok(regex::RegexBuilder::new(s).case_insensitive(true).build()?)
}

impl Scope {
    pub fn is_empty(&self) -> bool {
        self.step.is_empty() && self.range.is_none() && self.window.is_none()
    }

    /// The stretches of the trace this asks for, and how to say so.
    pub fn windows(&self, m: &Model) -> Result<(Windows, String)> {
        let given = [!self.step.is_empty(), self.range.is_some(), self.window.is_some()].iter().filter(|x| **x).count();
        if given > 1 {
            bail!("give one of --step, --range and --window");
        }
        if !self.step.is_empty() {
            let steps = m.steps();
            let mut w = vec![];
            for &n in &self.step {
                match steps.iter().find(|s| s.step == n) {
                    Some(s) => w.push((s.start, s.end)),
                    None => {
                        let have: Vec<String> = steps.iter().map(|s| s.step.to_string()).collect();
                        bail!(
                            "no ProfilerStep#{n} in this trace{}",
                            if have.is_empty() { String::new() } else { format!(" (it has {})", have.join(", ")) }
                        );
                    }
                }
            }
            let list: Vec<String> = self.step.iter().map(|s| s.to_string()).collect();
            return Ok((Windows(w), format!("step {}", list.join(", "))));
        }
        if let Some(r) = &self.range {
            let re = regex(r)?;
            let mut w = vec![];
            for t in m.tracks.iter().filter(|t| t.group == torchcli::perf::kinds::g::ANNOTATION) {
                for i in t.lo as usize..t.hi as usize {
                    if re.is_match(m.name_of(i)) {
                        w.push((m.ts[i], m.end(i)));
                    }
                }
            }
            if w.is_empty() {
                bail!("no record_function range matches '{r}'");
            }
            let n = w.len();
            return Ok((Windows(w), format!("{} range{} matching '{r}'", count(n as u64), if n > 1 { "s" } else { "" })));
        }
        if let Some(s) = &self.window {
            let Some((a, b)) = s.split_once("..") else { bail!("--window wants FROM..TO, e.g. 10ms..25ms") };
            let a = if a.trim().is_empty() { 0 } else { parse_time(a).ok_or_else(|| anyhow::anyhow!("cannot read the time '{a}'"))? };
            let b = if b.trim().is_empty() {
                m.span + 1
            } else {
                parse_time(b).ok_or_else(|| anyhow::anyhow!("cannot read the time '{b}'"))?
            };
            return Ok((Windows(vec![(a, b)]), format!("{}..{}", time(a), time(b.min(m.span)))));
        }
        Ok((Windows::all(), String::new()))
    }
}

/// One line saying what was read.
pub fn header(out: &Out, path: &Path, m: &Model) -> String {
    let what = match m.format {
        torchcli::perf::sniff::Format::Json => "Kineto JSON",
        torchcli::perf::sniff::Format::Pftrace => "cuspy .pftrace",
    };
    let mut bits = vec![what.to_owned(), time(m.span), format!("{} events", count(m.n as u64))];
    let s = m.steps().len();
    if s > 0 {
        bits.push(format!("{s} step{}", if s > 1 { "s" } else { "" }));
    }
    for d in device_names(m) {
        bits.push(d);
    }
    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    format!("{} {}", out.ui.bold(&name), out.ui.dim(&format!("· {}", bits.join(" · "))))
}

/// "GPU 0: NVIDIA H100" for each GPU the trace names.
pub fn device_names(m: &Model) -> Vec<String> {
    let mut out = vec![];
    if let Some(Value::Array(d)) = m.meta.get("deviceProperties") {
        for p in d {
            if let (Some(id), Some(name)) = (p.get("id").and_then(Value::as_i64), p.get("name").and_then(Value::as_str))
                && m.devices().iter().any(|x| x.id == id)
            {
                out.push(format!("GPU {id} {name}"));
            }
        }
    }
    out
}
