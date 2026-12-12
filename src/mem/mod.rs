//! memory viz's model of a PyTorch CUDA memory snapshot, for the command line.
//!
//! ```text
//! bytes -> decode (unpickle | JSON) -> value -> snapshot -> Snapshot
//!                                    timeline (every allocation over the trace)
//!                                    history (the allocator's state at any event)
//!                                    structure (device -> pool -> free list -> segment -> source)
//! ```
//!
//! A port of memory viz (github.com/kapilsh/memory_viz, the web viewer): the same
//! snapshot gives the same numbers in both (`scripts/mem_parity.py`), and both are
//! held to what torch itself reported when the snapshot was taken (`tests/mem_witness.rs`).

pub mod analysis;
pub mod decode;
pub mod dump;
pub mod format;
pub mod frames;
pub mod fx;
pub mod history;
pub mod snapshot;
pub mod structure;
pub mod timeline;
pub mod unpickle;
pub mod value;

use std::path::Path;

use anyhow::{Result, bail};

use crate::source::{self, Kind};

pub use snapshot::Snapshot;

/// Read a snapshot file: a pickle or JSON, plain, gzip or zstd; "-" for stdin.
pub fn load(path: &Path) -> Result<Snapshot> {
    let bytes = source::read(path)?;
    if source::kind(&bytes) == Some(Kind::Trace) {
        bail!("this is a profiler trace, not a memory snapshot: read it with `torchcli perf`");
    }
    snapshot::parse(&bytes)
}
