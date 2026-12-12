// The model of a snapshot, line by line, as memory viz (the web viewer) builds it.
//
//     MEMORY_VIZ_DIR=../memory_viz node scripts/mem_dump.mjs SNAPSHOT
//
// Prints exactly what `torchcli mem dump SNAPSHOT` prints, from the web viewer's own
// src/lib, so scripts/mem_parity.py can compare the two. It imports nothing but
// those modules, which need no npm install.

import { existsSync, readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const dir = process.env.MEMORY_VIZ_DIR ??
  [join(here, '..', '..', 'memory_viz'), join(here, '..', '..', 'oomscope')].find((d) => existsSync(join(d, 'src', 'lib', 'snapshot.js')))
if (!dir) {
  console.error('cannot find memory viz: set MEMORY_VIZ_DIR to a checkout of github.com/kapilsh/memory_viz')
  process.exit(2)
}
const lib = (m) => import(pathToFileURL(resolve(dir, 'src', 'lib', `${m}.js`)).href)
const { decodeSnapshot } = await lib('decode')
const { parseSnapshot } = await lib('snapshot')
const { buildAllocModel, rasterize, slotColors, searchSlots, describe } = await lib('allocTimeline')
const { buildHistory, layoutAt } = await lib('history')
const { buildStructure } = await lib('structure')
const { blameFrame, frameLabel, displayStack } = await lib('frames')

const model = parseSnapshot(decodeSnapshot(readFileSync(process.argv[2])))
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n')
const n0 = (x) => (x === undefined ? null : x)

out({ devices: model.devices.map((d) => d.id), has_any_trace: model.hasAnyTrace })

const stats = (s) => ({
  reserved: s.reserved, allocated: s.allocated, active: s.active, requested: s.requested,
  internal_waste: s.internalWaste, external_free: s.externalFree, free_bytes: s.freeBytes,
  largest_free_block: s.largestFreeBlock, free_blocks: s.freeBlocks, active_blocks: s.activeBlocks,
  segment_count: s.segmentCount, small_segments: s.smallSegments, large_segments: s.largeSegments,
  expandable_segments: s.expandableSegments, fragmentation: s.fragmentation, utilisation: s.utilisation,
  free_sizes: s.freeSizes,
})

const timeline = (t) => ({
  has_trace: t.hasTrace, n: t.events.length,
  ooms: t.oomEvents.map((o) => [o.index, o.size, o.deviceFree, o.timeUs]),
  truncated: t.truncated,
  peak_allocated: n0(t.peakAllocated), peak_reserved: n0(t.peakReserved), duration_us: n0(t.durationUs),
  counts: Object.entries(t.counts ?? {}),
})

const steps = (n) => {
  const t = [-1]
  const step = Math.max(1, Math.floor(n / 50))
  for (let i = 0; i < n; i += step) { t.push(i) }
  t.push(n - 1)
  return t
}

for (const d of model.devices) {
  const index = new Map(d.timeline.events.map((e, i) => [e, i]))
  const idx = (e) => (e ? n0(index.get(e)) : null)
  for (const v of [d, ...d.pools]) {
    const id = [d.id, v.pool ? v.key : null]
    out({ view: id, stats: stats(v.stats) })
    out({ view: id, timeline: timeline(v.timeline) })
    out({
      view: id,
      blame: v.blame.map((g) => ({
        key: g.key, label: g.label, bytes: g.bytes, requested: g.requested, count: g.count, largest: g.largest,
        metadata: [...g.metadata], stack: displayStack(g.stack).map(frameLabel),
      })),
    })
    if (v.pool) {
      out({
        view: id,
        pool: {
          kind: v.kind, label: v.label, kind_label: v.kindLabel, name: v.name, origin: v.origin,
          evidence: v.evidence, metadata: v.metadata.map((m) => [m.text, m.n]),
          exact_trace: v.exactTrace, attribution_note: v.attributionNote,
        },
      })
    }
    for (const g of v.segments) {
      out({
        view: id,
        segment: [
          g.address, g.totalSize, g.allocatedSize, g.activeSize, g.requestedSize, g.stream, g.streamName, g.type,
          g.poolKey, g.isExpandable, g.unaccounted, g.allocIndex, g.metadata, idx(g.allocEvent),
          g.blocks.map((b) => [b.address, b.size, b.requestedSize, b.state, b.metadata,
            b.annotations.map((a) => [a.text, frameLabel(blameFrame(a.frames))]), idx(b.allocEvent)]),
        ],
      })
    }
    const tl = v.timeline
    if (tl.hasTrace) {
      const ev = tl.events
      const mb = buildAllocModel(ev, v.segments, 'blocks')
      const ms = buildAllocModel(ev, v.segments, 'segments')
      for (const m of [mb, ms]) {
        out({
          view: id,
          model: {
            mode: m.mode, count: m.count, base: m.base, peak: m.peak, totals: [...m.totals],
            slots: [...Array(m.count).keys()].map((k) => {
              const src = m.src[k]
              const what = src.block ? ['block', src.segment.address, src.block.index]
                : src.segment ? ['segment', src.segment.address]
                  : ['event', idx(src)]
              return [m.start[k], m.end[k], m.size[k], what]
            }),
          },
        })
      }
      const n = mb.n
      const y = Math.max(mb.peak, ms.peak, 1) * 1.05
      const z0 = Math.floor(n * 0.3)
      for (const [x0, x1, w, h] of [[0, n, 97, 31], [z0, z0 + Math.max(16, n * 0.1), 61, 23]]) {
        const r = rasterize(mb, { x0, x1, width: w, height: h, yMax: y, colors: slotColors(mb, 'alloc'), overlay: ms.totals })
        out({ view: id, raster: [x0, x1, w, h, [...r.ids], [...r.sample], [...r.stackTop], [...r.overlayMax]] })
      }
      for (const q of queries(d, mb, v)) {
        const r = searchSlots(mb, q)
        out({ view: id, search: [q, r ? [r.count, r.bytes, [...r.order]] : null] })
      }
      for (const slot of [0, Math.max(0, mb.count - 1), Math.floor(mb.count / 2)]) {
        if (slot < mb.count) {
          const b = describe(mb, slot)
          out({
            view: id,
            describe: [slot, b.size, b.address, b.stream, b.start, b.end, b.alive, b.startUs, b.endUs, b.from, b.metadata,
              b.frames.length, frameLabel(blameFrame(b.frames)), b.prov.compileContext, b.prov.internal, b.prov.forward.length,
              b.segment?.address ?? null],
          })
        }
      }
      const h = buildHistory(ev, v.segments)
      out({ view: id, history: [h.inconsistent, h.blocks.count, h.pieces.count] })
      for (const t of steps(h.n)) {
        const L = layoutAt(h, t)
        const st = L.stats
        out({
          view: id,
          layout: [t, [st.reserved, st.allocated, st.freeBytes, st.largestFree, st.freeBlocks, st.liveBlocks, st.segments], L.orphans,
            L.segments.map((g) => [g.address, g.totalSize, g.allocatedSize, g.activeSize, g.requestedSize, g.stream, g.type,
              g.poolKey, g.isExpandable, g.metadata, g.madeAt, idx(g.allocEvent), frameLabel(blameFrame(g.frames)),
              g.blocks.map((b) => (b.active
                ? [b.address, b.size, b.sizeExact, b.requestedSize, b.state, b.start, b.end, b.framesFromFree, b.metadata, idx(b.allocEvent)]
                : [b.address, b.size, null, 0, 'inactive', null, null, null, '', null]))])],
        })
      }
    }
    const g = buildStructure(v)
    out({
      view: id,
      structure: {
        nodes: g.nodes.map((x) => [x.id, x.col, x.kind, x.label, x.sub ?? null, x.live, x.free, x.value, x.segments.length]),
        links: g.links.map((l) => [l.id, l.live, l.free]),
      },
    })
  }
}

function queries(d, m, v) {
  const q = ['py', 'backward', 'pool']
  if (m.count > 0) {
    const mid = Math.floor(m.count / 2)
    const src = m.src[mid]
    const a = src.addr ?? src.block?.address ?? src.segment?.address
    if (a != null) {
      q.push(`0x${a.toString(16)}`)
      q.push(`0x${(a + Math.trunc(m.size[mid] / 2)).toString(16)}`)
      q.push(a.toString(16).slice(0, 8))
    }
  }
  const f = v.blame[0]?.frame
  if (f) {
    if (f.name) { q.push(f.name.toUpperCase()) }
    if (f.filename) { q.push(f.filename.split('/').pop()) }
  }
  return [...new Set(q)]
}
