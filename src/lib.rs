//! What PyTorch's own recorders write, read and modelled for the command line.
//!
//! ```text
//! file -> source (mmap, gzip, zstd; which kind is it) -> perf: a profiler trace
//!                                                     -> mem:  a CUDA memory snapshot
//! ```
//!
//! `perf` and `mem` share how a file is opened and nothing else. Each is a port of a
//! web viewer's model (perfview's and memory viz's) and is held to it and to
//! outside witnesses: see CLAUDE.md.

// Tuples of maps and index loops over parallel columns are how this code is written.
#![allow(clippy::type_complexity, clippy::needless_range_loop, clippy::too_many_arguments, clippy::unnecessary_sort_by)]

pub mod mem;
pub mod perf;
pub mod source;
