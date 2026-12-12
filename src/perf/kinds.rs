//! What an event is, and which stack of its thread it is drawn in.
//!
//! Kineto and cuspy both put everything a thread did -- Python frames,
//! nn.Modules, ops, CUDA calls -- into one pile that nests sixty deep. Here
//! each sort of thing gets its own group, so one can be read without the rest.
//! (The same as perfview's src/lib/kinds.js.)

use std::sync::LazyLock;

use regex::Regex;

pub type Kind = u8;

pub mod k {
    use super::Kind;
    pub const OP: Kind = 0;
    pub const ANNOTATION: Kind = 1;
    pub const PYTHON: Kind = 2;
    pub const MODULE: Kind = 3;
    pub const RUNTIME: Kind = 4;
    pub const DRIVER: Kind = 5;
    pub const KERNEL: Kind = 6;
    pub const MEMCPY: Kind = 7;
    pub const MEMSET: Kind = 8;
    pub const GPU_ANNOTATION: Kind = 9;
    pub const SYNC: Kind = 10;
    pub const OVERHEAD: Kind = 11;
    pub const OTHER: Kind = 12;
    pub const GRAPH_NODE: Kind = 13;
    pub const MEMORY: Kind = 14;
}

pub const N_KINDS: usize = 15;

pub const KIND_LABEL: [&str; N_KINDS] = [
    "CPU op",
    "annotation",
    "Python function",
    "nn.Module",
    "runtime call",
    "driver call",
    "GPU kernel",
    "memory copy",
    "memset",
    "GPU annotation",
    "GPU sync",
    "profiler overhead",
    "other",
    "graph node",
    "memory event",
];

/// Short names for the command line: `--kind kernel`.
pub const KIND_KEY: [&str; N_KINDS] = [
    "op",
    "range",
    "python",
    "module",
    "runtime",
    "driver",
    "kernel",
    "memcpy",
    "memset",
    "gpu-range",
    "sync",
    "overhead",
    "other",
    "graph-node",
    "memory",
];

pub type Group = u8;

pub mod g {
    use super::Group;
    pub const ANNOTATION: Group = 0;
    pub const MODULE: Group = 1;
    pub const PYTHON: Group = 2;
    pub const OP: Group = 3;
    pub const GPU_ANNOTATION: Group = 4;
    pub const GPU: Group = 5;
    pub const SYNC: Group = 6;
    pub const OVERHEAD: Group = 7;
    pub const MEMORY: Group = 8;
}
pub const N_GROUPS: usize = 9;
pub const GROUP_LABEL: [&str; N_GROUPS] = ["ranges", "modules", "python", "ops", "ranges", "", "sync", "overhead", "memory"];

pub const GROUP_OF: [Group; N_KINDS] = [
    g::OP,
    g::ANNOTATION,
    g::PYTHON,
    g::MODULE,
    g::OP,
    g::OP,
    g::GPU,
    g::GPU,
    g::GPU,
    g::GPU_ANNOTATION,
    g::SYNC,
    g::OVERHEAD,
    g::OP,
    g::GPU,
    g::MEMORY,
];

pub fn kind_of(cat: &str) -> Kind {
    match cat {
        "cpu_op" => k::OP,
        "user_annotation" => k::ANNOTATION,
        "python_function" => k::PYTHON,
        "kernel" => k::KERNEL,
        "gpu_memcpy" => k::MEMCPY,
        "gpu_memset" => k::MEMSET,
        "gpu_user_annotation" => k::GPU_ANNOTATION,
        "cuda_sync" => k::SYNC,
        "overhead" => k::OVERHEAD,
        "graph_event_node" | "graph_host_node" => k::GRAPH_NODE,
        "cpu_instant_event" => k::MEMORY,
        // cuda_runtime, xpu_runtime, privateuse1_runtime, ...
        c if c.ends_with("_runtime") => k::RUNTIME,
        c if c.ends_with("_driver") => k::DRIVER,
        _ => k::OTHER,
    }
}

pub fn is_gpu_work(x: Kind) -> bool {
    x == k::KERNEL || x == k::MEMCPY || x == k::MEMSET
}
pub fn is_launch(x: Kind) -> bool {
    x == k::RUNTIME || x == k::DRIVER
}

static WAIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(cuda|hip)(Stream|Device|Event)Synchronize|^cu(Stream|Ctx|Event)Synchronize").unwrap());
static COMM: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(nccl|gloo|mpi|ucc|xccl|c10d)[:_]|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|broadcast_oop").unwrap()
});

/// Calls that make the CPU stand still until the GPU catches up.
pub fn is_wait_name(name: &str) -> bool {
    WAIT.is_match(name)
}
/// Work that moves data between ranks.
pub fn is_comm_name(name: &str) -> bool {
    COMM.is_match(name)
}
