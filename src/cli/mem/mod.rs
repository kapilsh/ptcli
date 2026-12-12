//! `torchcli mem`: what can be asked of a memory snapshot, and how answers are printed.

pub mod report;
pub mod trace;
pub mod tui;

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{Value, json};
use torchcli::mem::Snapshot;
use torchcli::mem::analysis::View;
use torchcli::mem::format::{bytes, count, duration};
use torchcli::mem::snapshot::{Act, Device, Pool, PoolKind};

pub use super::{Out, arg};

pub const LONG_ABOUT: &str = "PyTorch CUDA memory snapshots in the terminal: what is holding the memory, and why.

Reads what torch.cuda.memory._dump_snapshot() writes (a .pickle), or the same
snapshot saved as JSON; gzip and zstd are unpacked. Nothing in the file is
executed. The numbers are memory viz's, the web viewer's, for the same file, and
are held to what torch itself reported when the snapshot was taken.

Start with `torchcli mem SNAPSHOT`, which is `torchcli mem summary SNAPSHOT`.
Events are numbered from 0 in the order the trace recorded them (#N); addresses
are hex (0x7f...).";

/// Which part of a snapshot to look at.
#[derive(Args, Clone, Default)]
pub struct Scope {
    /// The device (its CUDA index); the first one if not given
    #[arg(long, short)]
    pub device: Option<i64>,
    /// One pool of it: its id (1,0), its name, or its kind (default, graph, mempool, symmetric)
    #[arg(long, short)]
    pub pool: Option<String>,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum SegSort {
    Address,
    Size,
    Free,
    Fragments,
    Pool,
}

const FILE_HELP: &str = "The snapshot: .pickle (or JSON), plain, .gz or .zst; - for standard input";

#[derive(Subcommand)]
pub enum Cmd {
    /// The whole picture: the numbers at the snapshot, the timeline, pools, who holds it, and what looks wrong
    Summary {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Rows per table
        #[arg(long, default_value_t = 8)]
        top: usize,
    },
    /// Memory alive at the snapshot, by the line of your code that allocated it
    #[command(visible_alias = "blame")]
    Allocations {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Only sources whose name, stack or metadata contain this (case ignored)
        #[arg(long, short)]
        grep: Option<String>,
        /// Print each source's stack
        #[arg(long, short)]
        stack: bool,
        /// Rows to show
        #[arg(long, default_value_t = 25)]
        top: usize,
    },
    /// The memory map: every segment, what is live and free in it, and the free block sizes
    Segments {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Order of the rows
        #[arg(long, value_enum, default_value_t = SegSort::Address)]
        sort: SegSort,
        /// Only segments that are partly used: live blocks with free space between
        #[arg(long)]
        fragmented: bool,
        /// List every block of each segment
        #[arg(long, short)]
        blocks: bool,
        /// Segments to show
        #[arg(long, default_value_t = 60)]
        limit: usize,
    },
    /// The memory pools: default, CUDA graph, MemPool; what each holds, and how it knows what it is
    Pools {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
    },
    /// The allocator's layers: device, pool, free list (pool, size class, stream), segment, and who holds each
    Structure {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Segments to show per free list
        #[arg(long, default_value_t = 8)]
        segments: usize,
    },
    /// Memory over the trace: the peaks, the OOMs, and what was alive at the peak (or at --at)
    Timeline {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// What was alive after this event (#N, N, `peak`, `oom`, `end`); the peak if not given
        #[arg(long)]
        at: Option<String>,
        /// Rows per table
        #[arg(long, default_value_t = 12)]
        top: usize,
    },
    /// The allocator's state at one event: every segment and block as they stood then
    History {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// The event (#N, N, `oom`, `peak`, `end`); the last OOM if there was one, else the end
        #[arg(long)]
        at: Option<String>,
        /// List every block of each segment
        #[arg(long, short)]
        blocks: bool,
        /// Segments to show
        #[arg(long, default_value_t = 40)]
        limit: usize,
    },
    /// The trace's events: by action, size, address or the code that made them
    Events {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
        /// Actions: alloc, free_requested, free_completed, segment_alloc, segment_free, segment_map, segment_unmap, oom, snapshot, annotate
        #[arg(long, short, value_delimiter = ',')]
        action: Vec<String>,
        /// An address (0x..., inside the block or segment) or text in a frame or the metadata (case ignored)
        #[arg(long, short)]
        grep: Option<String>,
        /// At least this big (e.g. 64MiB)
        #[arg(long)]
        min: Option<String>,
        /// Only events from..to, e.g. 100..200
        #[arg(long)]
        range: Option<String>,
        /// Largest first, not in order
        #[arg(long)]
        largest: bool,
        /// Events to list
        #[arg(long, default_value_t = 40)]
        limit: usize,
    },
    /// Allocations over the whole trace that match an address or text, as memory viz's search box finds them
    Search {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        /// An address (0x7f..., or 8+ hex digits; one inside a block finds it), or text in the stack or metadata
        query: String,
        #[command(flatten)]
        scope: Scope,
        /// Allocations to list
        #[arg(long, default_value_t = 40)]
        limit: usize,
    },
    /// One thing in detail: an address (0x...) or an event (#N)
    Show {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        /// Addresses (0x7f...) or events (#123, or 123)
        #[arg(required = true)]
        what: Vec<String>,
        #[command(flatten)]
        scope: Scope,
    },
    /// What is in the file: devices, records, keys, and the allocator's settings
    Info {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
    },
    /// Look around: the timeline, the segment map, who holds what, the history
    Tui {
        #[arg(help = FILE_HELP)]
        file: PathBuf,
        #[command(flatten)]
        scope: Scope,
    },
    /// The model, one JSON line at a time (for checking against memory viz)
    #[command(hide = true)]
    Dump { file: PathBuf },
}

pub fn run(out: &Out, cmd: Cmd) -> Result<()> {
    match cmd {
        Cmd::Summary { file, scope, top } => report::summary(out, &file, &load(&file)?, &scope, top),
        Cmd::Allocations { file, scope, grep, stack, top } => {
            report::allocations(out, &file, &load(&file)?, &scope, grep.as_deref(), stack, top)
        }
        Cmd::Segments { file, scope, sort, fragmented, blocks, limit } => {
            report::segments(out, &file, &load(&file)?, &scope, sort, fragmented, blocks, limit)
        }
        Cmd::Pools { file, scope } => report::pools(out, &file, &load(&file)?, &scope),
        Cmd::Structure { file, scope, segments } => report::structure(out, &file, &load(&file)?, &scope, segments),
        Cmd::Timeline { file, scope, at, top } => trace::timeline(out, &file, &load(&file)?, &scope, at.as_deref(), top),
        Cmd::History { file, scope, at, blocks, limit } => trace::history(out, &file, &load(&file)?, &scope, at.as_deref(), blocks, limit),
        Cmd::Events { file, scope, action, grep, min, range, largest, limit } => {
            let q = trace::EventQuery { action, grep, min, range, largest, limit };
            trace::events(out, &file, &load(&file)?, &scope, &q)
        }
        Cmd::Search { file, query, scope, limit } => trace::search(out, &file, &load(&file)?, &scope, &query, limit),
        Cmd::Show { file, what, scope } => trace::show(out, &file, &load(&file)?, &scope, &what),
        Cmd::Info { file } => report::info(out, &file, &load(&file)?),
        Cmd::Tui { file, scope } => {
            let s = load(&file)?;
            let (d, p) = scope.pick(&s)?;
            let (di, pi) =
                (s.devices.iter().position(|x| x.id == d.id).unwrap(), p.map(|p| d.pools.iter().position(|x| x.key == p.key).unwrap()));
            tui::run(&file, s, di, pi)
        }
        Cmd::Dump { file } => {
            use std::io::Write;
            let s = load(&file)?;
            let mut w = std::io::BufWriter::new(std::io::stdout().lock());
            for l in torchcli::mem::dump::dump(&s) {
                writeln!(w, "{l}")?;
            }
            Ok(())
        }
    }
}

fn load(path: &Path) -> Result<Snapshot> {
    torchcli::mem::load(path).map_err(|e| super::at_path(path, e))
}

impl Scope {
    /// The device and pool asked for.
    pub fn pick<'a>(&self, s: &'a Snapshot) -> Result<(&'a Device, Option<&'a Pool>)> {
        let d = match self.device {
            Some(id) => match s.devices.iter().find(|d| d.id == id) {
                Some(d) => d,
                None => {
                    let have: Vec<String> = s.devices.iter().map(|d| d.id.to_string()).collect();
                    bail!("no device {id} in this snapshot (it has {})", have.join(", "))
                }
            },
            None => &s.devices[0],
        };
        let Some(want) = &self.pool else { return Ok((d, None)) };
        if d.pools.is_empty() {
            bail!("cuda:{} has only the default pool", d.id);
        }
        let w = want.trim().trim_start_matches('(').trim_end_matches(')');
        let nums: Vec<i64> = w.split([',', ' ']).filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
        let hits: Vec<&Pool> = if nums.len() == 2 {
            d.pools.iter().filter(|p| p.key.0 == nums[0] && p.key.1 == nums[1]).collect()
        } else {
            let lw = w.to_lowercase();
            let by_name: Vec<&Pool> = d.pools.iter().filter(|p| p.name.as_deref().is_some_and(|n| n.to_lowercase() == lw)).collect();
            if !by_name.is_empty() {
                by_name
            } else {
                d.pools.iter().filter(|p| p.kind.name() == lw || (lw == "symm" && p.kind == PoolKind::Symmetric)).collect()
            }
        };
        match hits.len() {
            1 => Ok((d, Some(hits[0]))),
            0 => bail!("no pool '{want}' on cuda:{} (it has {})", d.id, pool_list(d)),
            _ => bail!("'{want}' is {} pools on cuda:{}: give its id ({})", hits.len(), d.id, pool_list(d)),
        }
    }

    pub fn view<'a>(&self, s: &'a Snapshot) -> Result<View<'a>> {
        let (d, pool) = self.pick(s)?;
        Ok(View { d, pool })
    }
}

fn pool_list(d: &Device) -> String {
    d.pools.iter().map(|p| format!("{} {}", p.key, p.label)).collect::<Vec<_>>().join("; ")
}

/// One line saying what was read.
pub fn header(out: &Out, path: &Path, s: &Snapshot, v: Option<View>) -> String {
    let mut bits = vec![s.format.label().to_owned(), bytes(s.bytes as i64)];
    let devs: Vec<String> = s.devices.iter().map(|d| format!("cuda:{}", d.id)).collect();
    bits.push(devs.join(", "));
    if let Some(v) = v {
        let tl = v.timeline();
        if tl.has_trace {
            bits.push(format!(
                "{} events{}",
                count(tl.events.len() as i64),
                if tl.duration_us > 0 { format!(" over {}", duration(tl.duration_us as f64)) } else { String::new() }
            ));
        } else {
            bits.push("no trace".into());
        }
        if let Some(p) = v.pool {
            bits.push(format!("pool {} {}", p.key.tuple(), p.label));
        }
    }
    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
    format!("{} {}", out.ui.bold(&name), out.ui.dim(&format!("· {}", bits.join(" · "))))
}

/// How an action reads in a list, as memory viz's history writes it.
pub fn act_label(s: &Snapshot, a: Act) -> String {
    match a {
        Act::Alloc => "alloc".into(),
        Act::FreeRequested => "free req".into(),
        Act::FreeCompleted => "free".into(),
        Act::SegmentAlloc => "+segment".into(),
        Act::SegmentFree => "−segment".into(),
        Act::SegmentMap => "+map".into(),
        Act::SegmentUnmap => "−unmap".into(),
        Act::Oom => "OOM".into(),
        Act::Snapshot => "snapshot".into(),
        Act::Annotate => "annotate".into(),
        Act::Other(_) => s.act_name(a),
    }
}

/// `#123`, an event as every command names it.
pub fn ev_id(i: u32) -> String {
    format!("#{i}")
}

/// An event number from `#123`, `123`, or `peak`, `oom`, `end` (resolved by the caller).
pub fn parse_event(s: &str) -> Option<i64> {
    s.trim().trim_start_matches('#').replace(',', "").parse().ok()
}

/// The scope flags, to repeat in a suggested command.
pub fn scope_args(v: View, s: &Snapshot) -> String {
    let mut a = String::new();
    if s.devices.len() > 1 {
        a.push_str(&format!(" --device {}", v.d.id));
    }
    if let Some(p) = v.pool {
        a.push_str(&format!(" --pool {}", p.key));
    }
    a
}

pub fn view_json(v: View) -> Value {
    json!({"device": v.d.id, "pool": v.pool.map(|p| p.key.to_string())})
}
