//! The caching allocator's structure as a graph, for `torchcli mem structure`.
//!
//! Reserved memory is held in layers, and each narrows which free bytes a
//! request can reach:
//!
//! ```text
//! device      everything cudaMalloc handed over
//! pool        the default pool, or a private one (CUDA graph, MemPool, ...)
//! free list   small (<= 1 MiB requests) and large blocks are kept apart, and a free
//!             block is offered only to requests on its own stream: the real unit
//!             of reuse is (pool, size class, stream)
//! segment     one cudaMalloc, or one expandable mapping
//! held by     the line of code each live block came from, or cached and free
//! ```
//!
//! Every column sums to reserved. A port of `buildStructure` in memory viz's
//! `src/lib/structure.js` (the layout is the browser's and is not ported).

use std::collections::HashMap;

use crate::mem::snapshot::{DEFAULT_POOL, Device, Pool, PoolKey, Snapshot};

/// Past these, a column is a smear: the rest is lumped, never dropped.
pub const MAX_SEGMENTS: usize = 120;
pub const MAX_SOURCES: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeKind {
    Device,
    Pool,
    FreeList,
    Segment,
    SegRest,
    Source,
    Free,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub id: String,
    pub col: usize,
    pub kind: NodeKind,
    pub label: String,
    pub sub: Option<String>,
    pub pool: Option<PoolKey>,
    /// Device segment indices that pass through it.
    pub segments: Vec<usize>,
    /// For a source node: its blame key; `other` is the lump past MAX_SOURCES.
    pub source: Option<String>,
    pub other: bool,
    pub live: i64,
    pub free: i64,
    pub value: i64,
}

#[derive(Clone, Debug)]
pub struct Link {
    pub source: String,
    pub target: String,
    pub live: i64,
    pub free: i64,
}

pub struct Structure {
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
    pub pools: Vec<PoolKey>,
}

/// Pools in view: one pool, the device's pools, or a stand-in default pool.
struct P {
    key: PoolKey,
    label: String,
}

pub fn build(s: &Snapshot, d: &Device, pool: Option<&Pool>) -> Structure {
    let (segs, blame) = match pool {
        Some(p) => (p.segs.clone(), &p.blame),
        None => ((0..d.segments.len()).collect::<Vec<_>>(), &d.blame),
    };
    let pools: Vec<P> = match pool {
        Some(p) => vec![P { key: p.key, label: p.label.clone() }],
        None if !d.pools.is_empty() => d.pools.iter().map(|p| P { key: p.key, label: p.label.clone() }).collect(),
        None => vec![P { key: DEFAULT_POOL, label: "Default pool".into() }],
    };

    let mut nodes: Vec<Node> = vec![];
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut links: Vec<Link> = vec![];
    let mut link_at: HashMap<String, usize> = HashMap::new();

    fn add(nodes: &mut Vec<Node>, at: &mut HashMap<String, usize>, n: Node) -> usize {
        if let Some(&i) = at.get(&n.id) {
            return i;
        }
        at.insert(n.id.clone(), nodes.len());
        nodes.push(n);
        nodes.len() - 1
    }
    let node = |id: String, col: usize, kind: NodeKind, label: String| Node {
        id,
        col,
        kind,
        label,
        sub: None,
        pool: None,
        segments: vec![],
        source: None,
        other: false,
        live: 0,
        free: 0,
        value: 0,
    };
    let mut flow = |links: &mut Vec<Link>, from: &str, to: &str, live: i64, free: i64| {
        let id = format!("{from}>{to}");
        let i = *link_at.entry(id).or_insert_with(|| {
            links.push(Link { source: from.into(), target: to.into(), live: 0, free: 0 });
            links.len() - 1
        });
        links[i].live += live;
        links[i].free += free;
    };

    let kept: Vec<&str> = blame.iter().take(MAX_SOURCES).map(|g| g.key.as_str()).collect();
    let blame_of: HashMap<&str, &crate::mem::snapshot::Group> = blame.iter().map(|g| (g.key.as_str(), g)).collect();
    let source_id = |key: &str| if kept.contains(&key) { format!("src:{key}") } else { "src:other".into() };

    let mut by_size = segs.clone();
    by_size.sort_by(|&a, &b| d.segments[b].total_size.cmp(&d.segments[a].total_size));
    let shown: std::collections::HashSet<usize> = by_size.into_iter().take(MAX_SEGMENTS).collect();

    add(&mut nodes, &mut at, node("dev".into(), 0, NodeKind::Device, format!("cuda:{}", d.id)));

    for &si in &segs {
        let seg = &d.segments[si];
        let p = pools.iter().find(|p| p.key == seg.pool).unwrap_or(&pools[0]);
        let pool_id = format!("pool:{}", p.key);
        let fl_key = format!("{}|{}|{}", seg.pool, seg.kind, seg.stream);
        let fl = format!("fl:{fl_key}");
        let seg_id = if shown.contains(&si) { format!("seg:{}", seg.address) } else { format!("segrest:{fl_key}") };

        let mut pn = node(pool_id.clone(), 1, NodeKind::Pool, p.label.clone());
        pn.sub = Some(p.key.tuple());
        pn.pool = Some(p.key);
        add(&mut nodes, &mut at, pn);
        let mut fln = node(
            fl.clone(),
            2,
            NodeKind::FreeList,
            format!("{}{}", seg.kind, if seg.stream != 0 { format!(" · {}", seg.stream_name) } else { String::new() }),
        );
        fln.sub = if pools.len() > 1 { Some(p.label.clone()) } else { None };
        fln.pool = Some(p.key);
        add(&mut nodes, &mut at, fln);
        let mut sn = node(seg_id.clone(), 3, if shown.contains(&si) { NodeKind::Segment } else { NodeKind::SegRest }, String::new());
        sn.pool = Some(p.key);
        let sk = add(&mut nodes, &mut at, sn);
        nodes[sk].segments.push(si);
        for id in [&fl, &pool_id, &"dev".to_string()] {
            let k = at[id.as_str()];
            nodes[k].segments.push(si);
        }

        // Down to the code: live bytes per source, then what is cached.
        let mut by_source: Vec<(String, i64)> = vec![];
        for b in seg.blocks.iter().filter(|b| b.active) {
            let key = s.source_key(b.stack);
            match by_source.iter_mut().find(|x| x.0 == key) {
                Some(x) => x.1 += b.size,
                None => by_source.push((key, b.size)),
            }
        }
        let free = seg.total_size - seg.active_size;
        let live = seg.active_size;
        let mut src_ids: Vec<(String, i64)> = vec![];
        for (key, n) in by_source {
            let id = source_id(&key);
            match src_ids.iter_mut().find(|x| x.0 == id) {
                Some(x) => x.1 += n,
                None => src_ids.push((id, n)),
            }
        }
        for (id, n) in &src_ids {
            let k = if id == "src:other" {
                let mut o = node(id.clone(), 4, NodeKind::Source, "other sources".into());
                o.other = true;
                add(&mut nodes, &mut at, o)
            } else {
                let key = &id[4..];
                let mut o = node(id.clone(), 4, NodeKind::Source, blame_of.get(key).map_or(key.to_owned(), |g| g.label.clone()));
                o.source = Some(key.to_owned());
                add(&mut nodes, &mut at, o)
            };
            nodes[k].segments.push(si);
            flow(&mut links, &seg_id, id, *n, 0);
        }
        if free > 0 {
            let k = add(&mut nodes, &mut at, node("free".into(), 4, NodeKind::Free, "cached, free".into()));
            nodes[k].segments.push(si);
            flow(&mut links, &seg_id, "free", 0, free);
        }
        flow(&mut links, &fl, &seg_id, live, free);
        flow(&mut links, &pool_id, &fl, live, free);
        flow(&mut links, "dev", &pool_id, live, free);
    }

    // A node is exactly as tall as what flows through it.
    for l in &links {
        let a = at[&l.source];
        let b = at[&l.target];
        if nodes[a].col == 0 {
            nodes[a].live += l.live;
            nodes[a].free += l.free;
        }
        nodes[b].live += l.live;
        nodes[b].free += l.free;
    }
    for n in nodes.iter_mut() {
        n.value = n.live + n.free;
        if n.kind == NodeKind::SegRest {
            n.label = format!("{} smaller segments", n.segments.len());
        }
    }
    Structure { nodes, links, pools: pools.iter().map(|p| p.key).collect() }
}

impl Structure {
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }
    /// Links out of a node, in the order they were made.
    pub fn out(&self, id: &str) -> Vec<&Link> {
        self.links.iter().filter(|l| l.source == id).collect()
    }
}
