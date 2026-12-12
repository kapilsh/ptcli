//! perfview's model of a PyTorch profiler trace, for the command line.
//!
//! ```text
//! bytes -> json | pftrace -> builder -> assemble -> Model
//! ```
//!
//! The readers and the model are a port of perfview's (github.com/kapilsh/perfview),
//! and are held to the same witnesses: PyTorch's key_averages(), the links the
//! profiler wrote in the file, a count of every record, and Perfetto's engine.

pub mod analysis;
pub mod assemble;
pub mod builder;
pub mod format;
pub mod json;
pub mod kinds;
pub mod model;
pub mod pftrace;
pub mod short;
pub mod sniff;

use std::path::Path;

use anyhow::{Result, bail};

use crate::source::{self, Bytes, Kind};

pub use model::Model;

/// Read a trace file (Kineto JSON or cuspy .pftrace; plain, gzip or zstd; "-" for stdin).
pub fn load(path: &Path) -> Result<Model> {
    let bytes = source::read(path)?;
    if source::kind(&bytes) == Some(Kind::Snapshot) {
        bail!("this is a memory snapshot, not a profiler trace: read it with `torchcli mem`");
    }
    parse(bytes)
}

/// Read a trace already in memory (unpacked).
pub fn load_bytes(bytes: Vec<u8>) -> Result<Model> {
    parse(Bytes::Owned(bytes))
}

fn parse(bytes: Bytes) -> Result<Model> {
    let Some(format) = sniff::sniff(&bytes) else {
        bail!("not a PyTorch profiler trace: expected Chrome trace JSON or a Perfetto .pftrace")
    };
    let (part, args) = match format {
        sniff::Format::Json => (json::parse(&bytes)?, assemble::Args::Trace(bytes)),
        sniff::Format::Pftrace => {
            let (p, out) = pftrace::parse(&bytes)?;
            (p, assemble::Args::Written(out))
        }
    };
    assemble::assemble(part, format, args)
}
