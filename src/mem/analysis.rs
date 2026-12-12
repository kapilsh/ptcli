//! What the numbers mean, in words: the findings memory viz shows under
//! "What this looks like", with the same rules and thresholds, and what an OOM
//! ran into. Nothing here prints; `src/cli` does.

use crate::mem::format::{bytes, count, pct};
use crate::mem::history::LStats;
use crate::mem::snapshot::{Device, Pool, PoolKind, Stats, Timeline};

const MIB: i64 = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tone {
    Bad,
    Warn,
    Note,
    Good,
}

impl Tone {
    pub fn name(self) -> &'static str {
        match self {
            Tone::Bad => "bad",
            Tone::Warn => "warn",
            Tone::Note => "note",
            Tone::Good => "good",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Finding {
    /// A stable name: oom, fragmentation, idle-reserved, rounding-waste, small-pool, private-pools, healthy.
    pub rule: &'static str,
    pub tone: Tone,
    pub title: String,
    pub body: String,
    /// Which command shows more: history, segments, allocations, pools.
    pub view: Option<&'static str>,
    /// For an OOM, the device event index of the last one.
    pub event: Option<u32>,
}

/// A device, or one pool of it: what every command reads.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub d: &'a Device,
    pub pool: Option<&'a Pool>,
}

impl<'a> View<'a> {
    pub fn stats(&self) -> &'a Stats {
        self.pool.map_or(&self.d.stats, |p| &p.stats)
    }
    pub fn timeline(&self) -> &'a Timeline {
        self.pool.map_or(&self.d.timeline, |p| &p.timeline)
    }
    pub fn blame(&self) -> &'a [crate::mem::snapshot::Group] {
        self.pool.map_or(&self.d.blame, |p| &p.blame)
    }
    /// Device segment indices, by address.
    pub fn segs(&self) -> Vec<usize> {
        self.pool.map_or_else(|| (0..self.d.segments.len()).collect(), |p| p.segs.clone())
    }
}

pub fn findings(v: View) -> Vec<Finding> {
    let s = v.stats();
    let tl = v.timeline();
    let d = v.d;
    let mut out = vec![];

    if let Some(worst) = tl.ooms.last() {
        let n = tl.ooms.len();
        out.push(Finding {
            rule: "oom",
            tone: Tone::Bad,
            title: format!("{n} OOM event{} in the trace", if n > 1 { "s" } else { "" }),
            body: format!(
                "The last one asked for {} with {}. The history at that event shows what was free, and in what pieces, when it failed.",
                bytes(worst.size),
                worst.device_free.map_or("no room left".into(), |f| format!("{} free on the device", bytes(f)))
            ),
            view: Some("history"),
            event: Some(worst.event),
        });
    }

    // Free memory only means something within one pool, so for the whole
    // device fragmentation is judged on the default pool, where ordinary
    // allocations go; the private-pool finding below speaks for the rest.
    let default_pool = if v.pool.is_none() && !d.pools.is_empty() { d.pools.iter().find(|p| p.kind == PoolKind::Default) } else { None };
    let fs = if v.pool.is_some() || d.pools.is_empty() { Some(s) } else { default_pool.map(|p| &p.stats) };
    let where_ = if default_pool.is_some() { " in the default pool" } else { "" };
    let in_private = v.pool.is_some_and(|p| p.kind != PoolKind::Default);
    let frag_fix = if in_private {
        "Allocations made into this pool can only use its own free blocks, so the fix is in what goes into it, or in giving it more room."
    } else {
        "Try expandable_segments:True, or a smaller max_split_size_mb."
    };
    if let Some(fs) = fs {
        if fs.external_free > 64 * MIB && fs.fragmentation > 0.7 {
            out.push(Finding {
                rule: "fragmentation",
                tone: Tone::Warn,
                title: format!("{} is reserved but free{where_}, and badly fragmented", bytes(fs.external_free)),
                body: format!(
                    "The largest single free block{where_} is only {}, so an allocation bigger than that fails even though {} is technically available. This is the classic \"OOM with plenty of memory free\". {frag_fix}",
                    bytes(fs.largest_free_block),
                    bytes(fs.external_free)
                ),
                view: Some("segments"),
                event: None,
            });
        } else if fs.external_free > fs.active && fs.external_free > 64 * MIB {
            out.push(Finding {
                rule: "idle-reserved",
                tone: Tone::Warn,
                title: format!("More memory is idle than in use{where_}"),
                body: format!(
                    "{} sits free inside reserved segments{where_} against {} actually live. The largest free block is {}, so it is reusable{}",
                    bytes(fs.external_free),
                    bytes(fs.active),
                    bytes(fs.largest_free_block),
                    if in_private {
                        " — by this pool alone."
                    } else {
                        " — but torch.cuda.empty_cache() would hand it back if another process needs the card."
                    }
                ),
                view: Some("segments"),
                event: None,
            });
        }
    }

    if s.internal_waste as f64 > 0.15 * s.active as f64 && s.internal_waste > 8 * MIB {
        out.push(Finding {
            rule: "rounding-waste",
            tone: Tone::Warn,
            title: format!("{} lost to allocator rounding", bytes(s.internal_waste)),
            body: format!(
                "Live blocks total {} but the tensors in them only asked for {} — {} overhead. That is size-class rounding; it moves with tensor shapes, not allocator flags.",
                bytes(s.active),
                bytes(s.requested),
                pct(s.internal_waste as f64 / s.active as f64)
            ),
            view: Some("allocations"),
            event: None,
        });
    }

    if s.small_segments > 0 && s.large_segments > 0 {
        let small: i64 = v.segs().iter().map(|&k| &d.segments[k]).filter(|x| x.kind == "small").map(|x| x.total_size).sum();
        if small > 32 * MIB {
            out.push(Finding {
                rule: "small-pool",
                tone: Tone::Note,
                title: format!("{} small-pool segments holding {}", count(s.small_segments), bytes(small)),
                body: "The allocator keeps a separate pool for allocations under 1 MiB. It never lends that memory to large allocations, so it is permanently unavailable to your activations.".into(),
                view: Some("segments"),
                event: None,
            });
        }
    }

    // Only for the whole device: inside one pool, it is the pool in view.
    let private: Vec<&Pool> = if v.pool.is_some() { vec![] } else { d.pools.iter().filter(|p| p.kind != PoolKind::Default).collect() };
    let private_free: i64 = private.iter().map(|p| p.stats.external_free).sum();
    let private_reserved: i64 = private.iter().map(|p| p.stats.reserved).sum();
    if !private.is_empty() && private_free > 64 * MIB {
        let graphs: Vec<&&Pool> = private.iter().filter(|p| p.kind == PoolKind::Graph).collect();
        let own = graphs.iter().filter(|p| p.key.0 > 0 && p.key.1 == 0).count();
        let mut body = format!(
            "{} private pool{} {} of the {} reserved. Their free blocks cannot serve ordinary allocations, and empty_cache() leaves them alone while the owner is alive.",
            count(private.len() as i64),
            if private.len() > 1 { "s hold" } else { " holds" },
            bytes(private_reserved),
            bytes(s.reserved)
        );
        if !graphs.is_empty() {
            body.push_str(" For a CUDA graph that is the cost of replay: its intermediates live at fixed addresses, so the pool stays as big as the capture's peak.");
        }
        if own > 0 && graphs.len() > 1 {
            body.push_str(&format!(
                " {} of the graph pools {} to a single capture; capturing with pool=torch.cuda.graph_pool_handle() lets graphs that never run at once share one.",
                count(own as i64),
                if own > 1 { "each belong" } else { "belongs" }
            ));
        }
        out.push(Finding {
            rule: "private-pools",
            tone: if private_free > s.active { Tone::Warn } else { Tone::Note },
            title: format!("{} free inside private pools, where nothing else can use it", bytes(private_free)),
            body,
            view: Some("pools"),
            event: None,
        });
    }

    if out.is_empty() {
        out.push(Finding {
            rule: "healthy",
            tone: Tone::Good,
            title: "Nothing obviously wrong".into(),
            body: format!(
                "{} of reserved memory is live, and the largest free block is {}. If this is about an OOM, look at the peak of the timeline rather than at this end state.",
                pct(s.utilisation),
                bytes(s.largest_free_block)
            ),
            view: None,
            event: None,
        });
    }
    out
}

/// Why an allocation of `size` failed, from the allocator's state at that moment.
pub fn oom_reason(size: i64, device_free: Option<i64>, st: &LStats) -> String {
    let mut s = String::new();
    if let Some(f) = device_free {
        s.push_str(&format!("the device had {} free outside the cache · ", bytes(f)));
    }
    if st.largest_free >= size {
        s.push_str(&format!("a free block of {} existed, but in another pool or on another stream", bytes(st.largest_free)));
    } else if st.free_bytes >= size {
        s.push_str(&format!(
            "fragmentation: {} was free in the cache, but no single block was big enough (largest {})",
            bytes(st.free_bytes),
            bytes(st.largest_free)
        ));
    } else {
        s.push_str(&format!(
            "the cache held only {} free, so the allocator had to ask the driver — and the card was full",
            bytes(st.free_bytes)
        ));
    }
    s
}

/// Free blocks by size, in powers of two from 1 KiB: (low, high, count, bytes).
/// Blocks under 1 KiB are not counted, as in memory viz.
pub fn free_histogram(sizes: &[i64]) -> Vec<(i64, i64, i64, i64)> {
    let mut out = vec![];
    for e in 10..=31 {
        let (lo, hi) = (1i64 << e, 1i64 << (e + 1));
        let inb: Vec<i64> = sizes.iter().copied().filter(|&s| s >= lo && s < hi).collect();
        if !inb.is_empty() {
            out.push((lo, hi, inb.len() as i64, inb.iter().sum()));
        }
    }
    out
}

/// How the overview judges a number, for colour.
pub fn frag_tone(s: &Stats) -> Option<Tone> {
    if s.external_free <= 64 * MIB {
        None
    } else if s.fragmentation > 0.8 {
        Some(Tone::Bad)
    } else if s.fragmentation > 0.5 {
        Some(Tone::Warn)
    } else {
        None
    }
}

pub fn util_tone(s: &Stats) -> Option<Tone> {
    if s.utilisation > 0.8 {
        Some(Tone::Good)
    } else if s.utilisation < 0.5 {
        Some(Tone::Warn)
    } else {
        None
    }
}
