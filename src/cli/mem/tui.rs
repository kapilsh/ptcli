//! The snapshot to look around in, as memory viz lays it out: the overview, every
//! allocation over the trace stacked (zoomed and panned with the keyboard or
//! the mouse), the segment map, who holds what, the allocator's state at any
//! event, and its structure.
//!
//! The timeline is drawn with the rasteriser memory viz draws with, two pixels
//! to a cell: a frame costs the cells on screen, not the allocations under them.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::crossterm::execute;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Tabs, Wrap};
use ratatui::{DefaultTerminal, Frame};
use torchcli::mem::Snapshot;
use torchcli::mem::analysis::View;
use torchcli::mem::format::{addr, bytes, count, duration, pct};
use torchcli::mem::frames;
use torchcli::mem::history::{self, History, Layout as HLayout};
use torchcli::mem::snapshot::{Act, Group, State};
use torchcli::mem::structure;
use torchcli::mem::timeline::{self, Mode, Model, Raster};

use super::{Out, act_label, ev_id};
use crate::cli::ui::{Ui, cut};

const TABS: [&str; 6] = ["Overview", "Timeline", "Segments", "Allocations", "History", "Structure"];
const OVERVIEW: usize = 0;
const TIMELINE: usize = 1;
const SEGMENTS: usize = 2;
const ALLOCS: usize = 3;
const HISTORY: usize = 4;
const STRUCTURE: usize = 5;

/// Tableau 10, the palette torch's memory_viz and memory viz colour bands with.
const PALETTE: [(u8, u8, u8); 10] = [
    (0x4e, 0x79, 0xa7),
    (0xf2, 0x8e, 0x2b),
    (0xe1, 0x57, 0x59),
    (0x76, 0xb7, 0xb2),
    (0x59, 0xa1, 0x4f),
    (0xed, 0xc9, 0x48),
    (0xb0, 0x7a, 0xa1),
    (0xff, 0x9d, 0xa7),
    (0x9c, 0x75, 0x5f),
    (0xba, 0xb0, 0xac),
];
const LIVE: Color = Color::Rgb(0xee, 0x4c, 0x2c);
const PENDING: Color = Color::Rgb(0xed, 0xc9, 0x48);
const FREE: Color = Color::Rgb(70, 70, 82);
const RESERVED: Color = Color::Rgb(0x4a, 0x90, 0xe2);
const DIMC: Color = Color::Rgb(120, 120, 135);
const MIN_SPAN: f64 = 16.0;

/// What is drawn for one view (a device, or one pool of it): rebuilt when the view changes.
struct Built {
    blocks: Option<Model>,
    segs: Option<Model>,
    history: Option<History>,
    overview: Vec<String>,
    structure: Vec<String>,
    /// Colour by source: a palette index per slot of the blocks model.
    by_source: Vec<u8>,
    by_seg_source: Vec<u8>,
}

struct App<'a> {
    s: &'a Snapshot,
    path: &'a Path,
    name: String,
    dev: usize,
    pool: Option<usize>,
    b: Built,
    tab: usize,
    message: String,
    help: bool,
    typing: Option<String>,
    frame: Rect,

    // timeline
    mode: Mode,
    by_src: bool,
    x0: f64,
    x1: f64,
    cur: (u16, u16),
    pinned: Option<usize>,
    query: String,
    hits: Option<timeline::Search>,
    hit_at: usize,
    plot: Rect,
    strip: Rect,
    raster: Option<(Raster, f64)>,
    /// The whole-trace strip, which only changes with the mode and the size.
    strip_cache: Option<((bool, u16, u16), Raster)>,
    drag: Option<(u16, f64)>,
    strip_drag: bool,
    hover: Option<(u16, u16)>,

    // segments
    seg_sel: usize,
    blk_sel: usize,
    seg_scroll: usize,
    seg_list: Rect,

    // allocations
    alloc_sel: usize,
    alloc_filter: String,

    // history
    hist_t: usize,
    hist_filter: usize,
    hist_list: Rect,
    hist_scroll: usize,
    hist_map_scroll: usize,
    layout: Option<(usize, HLayout)>,

    // overview and structure
    scroll: [usize; 6],
    last_click: Option<(Instant, u16, u16)>,
    tabs_area: Rect,
}

pub fn run(path: &Path, s: Snapshot, dev: usize, pool: Option<usize>) -> Result<()> {
    let name = path.file_name().map_or(path.display().to_string(), |n| n.to_string_lossy().into_owned());
    let mut app = App {
        s: &s,
        path,
        name,
        dev,
        pool,
        b: Built { blocks: None, segs: None, history: None, overview: vec![], structure: vec![], by_source: vec![], by_seg_source: vec![] },
        tab: OVERVIEW,
        message: String::new(),
        help: false,
        typing: None,
        frame: Rect::default(),
        mode: Mode::Blocks,
        by_src: false,
        x0: 0.0,
        x1: 1.0,
        cur: (0, 0),
        pinned: None,
        query: String::new(),
        hits: None,
        hit_at: 0,
        plot: Rect::default(),
        strip: Rect::default(),
        raster: None,
        strip_cache: None,
        drag: None,
        strip_drag: false,
        hover: None,
        seg_sel: 0,
        blk_sel: 0,
        seg_scroll: 0,
        seg_list: Rect::default(),
        alloc_sel: 0,
        alloc_filter: String::new(),
        hist_t: 0,
        hist_filter: 0,
        hist_list: Rect::default(),
        hist_scroll: 0,
        hist_map_scroll: 0,
        layout: None,
        scroll: [0; 6],
        last_click: None,
        tabs_area: Rect::default(),
    };
    app.rebuild();
    let mut terminal = ratatui::init();
    execute!(std::io::stdout(), EnableMouseCapture)?;
    let r = app.run(&mut terminal);
    execute!(std::io::stdout(), DisableMouseCapture)?;
    ratatui::restore();
    r
}

fn rgb(c: (u8, u8, u8)) -> Color {
    Color::Rgb(c.0, c.1, c.2)
}

fn grey(c: Color) -> Color {
    match c {
        Color::Rgb(r, g, b) => {
            let l = (r as u16 * 3 + g as u16 * 6 + b as u16) / 10;
            let l = (l / 3 + 40) as u8;
            Color::Rgb(l, l, l + 6)
        }
        c => c,
    }
}

impl<'a> App<'a> {
    fn view(&self) -> View<'a> {
        let d = &self.s.devices[self.dev];
        View { d, pool: self.pool.map(|p| &d.pools[p]) }
    }

    fn rebuild(&mut self) {
        let v = self.view();
        let s = self.s;
        let tl = v.timeline();
        let segs = v.segs();
        let (blocks, segm, history) = if tl.has_trace {
            (
                Some(timeline::build(v.d, &tl.events, &segs, Mode::Blocks)),
                Some(timeline::build(v.d, &tl.events, &segs, Mode::Segments)),
                Some(history::build(v.d, &tl.events, &segs)),
            )
        } else {
            (None, None, None)
        };
        let colours = |m: &Option<Model>| -> Vec<u8> {
            let Some(m) = m else { return vec![] };
            let mut idx: HashMap<String, usize> = HashMap::new();
            let mut of: HashMap<u32, u8> = HashMap::new();
            (0..m.count)
                .map(|k| {
                    let st = m.stack(v.d, k);
                    *of.entry(st).or_insert_with(|| {
                        let key = s.source_key(st);
                        let n = idx.len();
                        (*idx.entry(key).or_insert(n) % PALETTE.len()) as u8
                    })
                })
                .collect()
        };
        let plain = Out { ui: Ui { color: false, tty: true, width: 110 }, json: false };
        let mut ov = String::new();
        let _ = super::report::summary_view(&mut ov, &plain, self.path, s, v, 8);
        let g = structure::build(s, v.d, v.pool);
        let st = super::report::structure_text(&plain.ui, s, v, &g, usize::MAX);
        self.b = Built {
            by_source: colours(&blocks),
            by_seg_source: colours(&segm),
            blocks,
            segs: segm,
            history,
            overview: ov.lines().skip(1).map(str::to_owned).collect(),
            structure: st.lines().map(str::to_owned).collect(),
        };
        let n = tl.events.len().max(1) as f64;
        (self.x0, self.x1) = (0.0, n);
        self.pinned = None;
        self.hits = None;
        self.query.clear();
        self.seg_sel = 0;
        self.blk_sel = 0;
        self.seg_scroll = 0;
        self.alloc_sel = 0;
        self.hist_t = tl.ooms.last().map_or(tl.events.len().saturating_sub(1), |o| o.index);
        self.layout = None;
        self.strip_cache = None;
        self.scroll = [0; 6];
    }

    fn model(&self) -> Option<&Model> {
        match self.mode {
            Mode::Blocks => self.b.blocks.as_ref(),
            Mode::Segments => self.b.segs.as_ref(),
        }
    }
    fn run(&mut self, term: &mut DefaultTerminal) -> Result<()> {
        loop {
            term.draw(|f| self.draw(f))?;
            if !event::poll(Duration::from_millis(250))? {
                continue;
            }
            loop {
                match event::read()? {
                    Event::Key(k) if k.kind != KeyEventKind::Release => {
                        if self.key(k) {
                            return Ok(());
                        }
                    }
                    Event::Mouse(me) => self.mouse(me),
                    Event::FocusLost => self.hover = None,
                    _ => {}
                }
                if !event::poll(Duration::ZERO)? {
                    break;
                }
            }
        }
    }

    // ---- keys ------------------------------------------------------------------------

    /// True to quit.
    fn key(&mut self, key: KeyEvent) -> bool {
        self.message.clear();
        if let Some(q) = &mut self.typing {
            match key.code {
                KeyCode::Enter => {
                    let q = std::mem::take(q);
                    self.typing = None;
                    self.set_query(q);
                }
                KeyCode::Esc => self.typing = None,
                KeyCode::Backspace => {
                    q.pop();
                }
                KeyCode::Char(c) => q.push(c),
                _ => {}
            }
            return false;
        }
        if self.help {
            self.help = false;
            return false;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return true,
            KeyCode::Char('c') if ctrl => return true,
            KeyCode::Char('?') => self.help = true,
            KeyCode::Tab => self.tab = (self.tab + 1) % TABS.len(),
            KeyCode::BackTab => self.tab = (self.tab + TABS.len() - 1) % TABS.len(),
            KeyCode::Char(c @ '1'..='6') => self.tab = c as usize - '1' as usize,
            KeyCode::Char('p') => {
                let n = self.s.devices[self.dev].pools.len();
                if n == 0 {
                    self.message = "only the default pool on this device".into();
                } else {
                    self.pool = match self.pool {
                        None => Some(0),
                        Some(p) if p + 1 < n => Some(p + 1),
                        _ => None,
                    };
                    self.rebuild();
                    self.message = match self.view().pool {
                        Some(p) => format!("pool {} {}", p.key.tuple(), p.label),
                        None => "the whole device".into(),
                    };
                }
            }
            KeyCode::Char('D') => {
                if self.s.devices.len() > 1 {
                    self.dev = (self.dev + 1) % self.s.devices.len();
                    self.pool = None;
                    self.rebuild();
                    self.message = format!("cuda:{}", self.s.devices[self.dev].id);
                }
            }
            _ => match self.tab {
                TIMELINE => self.timeline_key(key),
                SEGMENTS => self.segments_key(key),
                ALLOCS => self.allocs_key(key),
                HISTORY => self.history_key(key),
                _ => self.scroll_key(key),
            },
        }
        false
    }

    fn scroll_key(&mut self, key: KeyEvent) {
        let s = &mut self.scroll[self.tab];
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => *s += 1,
            KeyCode::Up | KeyCode::Char('k') => *s = s.saturating_sub(1),
            KeyCode::PageDown | KeyCode::Char(' ') => *s += 20,
            KeyCode::PageUp => *s = s.saturating_sub(20),
            KeyCode::Home => *s = 0,
            _ => {}
        }
    }

    fn set_query(&mut self, q: String) {
        match self.tab {
            ALLOCS => {
                self.alloc_filter = q;
                self.alloc_sel = 0;
            }
            _ => {
                self.query = q;
                self.hits = match self.model() {
                    Some(m) => timeline::search(self.s, self.view().d, m, &self.query),
                    None => None,
                };
                self.hit_at = 0;
                match &self.hits {
                    Some(h) if h.count > 0 => {
                        self.message =
                            format!("{} allocations match, {} in all: n and N go through them", count(h.count as i64), bytes(h.bytes));
                        self.goto_hit(0);
                    }
                    Some(_) => self.message = format!("nothing matches '{}'", self.query),
                    None => {}
                }
            }
        }
    }

    fn goto_hit(&mut self, k: usize) {
        let Some(h) = &self.hits else { return };
        if h.order.is_empty() {
            return;
        }
        let k = k % h.order.len();
        self.hit_at = k;
        let slot = h.order[k];
        self.pinned = Some(slot);
        let Some(m) = self.model() else { return };
        let (a, b) = (m.start[slot].max(0) as f64, (m.end[slot] as f64).min(m.n as f64));
        let span = self.x1 - self.x0;
        if a < self.x0 || b > self.x1 {
            let mid = (a + b) / 2.0;
            self.set_view(mid - span / 2.0, mid + span / 2.0);
        }
    }

    fn n(&self) -> f64 {
        self.model().map_or(1.0, |m| m.n.max(1) as f64)
    }

    fn set_view(&mut self, x0: f64, x1: f64) {
        let n = self.n();
        let span = (x1 - x0).max(MIN_SPAN.min(n)).min(n);
        let lo = x0.max(0.0).min(n - span);
        (self.x0, self.x1) = (lo, lo + span);
    }

    fn zoom(&mut self, f: f64, at: f64) {
        let (a, b) = (at - (at - self.x0) * f, at + (self.x1 - at) * f);
        self.set_view(a, b);
    }

    fn cursor_event(&self) -> f64 {
        let w = self.plot.width.max(1) as f64;
        let c = self.cur.0.saturating_sub(self.plot.x) as f64;
        self.x0 + (c + 0.5) / w * (self.x1 - self.x0)
    }

    fn timeline_key(&mut self, key: KeyEvent) {
        if self.model().is_none() {
            return;
        }
        let span = self.x1 - self.x0;
        let at = self.cursor_event();
        match key.code {
            KeyCode::Char('w') | KeyCode::Char('+') | KeyCode::Char('=') => self.zoom(0.6, at),
            KeyCode::Char('s') | KeyCode::Char('-') => self.zoom(1.0 / 0.6, at),
            KeyCode::Char('a') => self.set_view(self.x0 - span * 0.25, self.x1 - span * 0.25),
            KeyCode::Char('d') => self.set_view(self.x0 + span * 0.25, self.x1 + span * 0.25),
            KeyCode::Char('0') => self.set_view(0.0, self.n()),
            KeyCode::Left => self.cur.0 = self.cur.0.saturating_sub(1).max(self.plot.x),
            KeyCode::Right => self.cur.0 = (self.cur.0 + 1).min(self.plot.x + self.plot.width.saturating_sub(1)),
            KeyCode::Up => self.cur.1 = self.cur.1.saturating_sub(1).max(self.plot.y),
            KeyCode::Down => self.cur.1 = (self.cur.1 + 1).min(self.plot.y + self.plot.height.saturating_sub(1)),
            KeyCode::Char('c') => {
                self.by_src = !self.by_src;
                self.message = if self.by_src { "coloured by source line".into() } else { "coloured by allocation".into() };
            }
            KeyCode::Char('v') => {
                self.mode = if self.mode == Mode::Blocks { Mode::Segments } else { Mode::Blocks };
                self.pinned = None;
                let q = self.query.clone();
                if !q.is_empty() {
                    self.set_query(q);
                }
                self.message = if self.mode == Mode::Blocks {
                    "allocations, reserved drawn over".into()
                } else {
                    "segments, allocated drawn under".into()
                };
            }
            KeyCode::Char('/') => self.typing = Some(self.query.clone()),
            KeyCode::Char('n') => self.goto_hit(self.hit_at + 1),
            KeyCode::Char('N') => {
                let n = self.hits.as_ref().map_or(1, |h| h.count.max(1));
                self.goto_hit(self.hit_at + n - 1)
            }
            KeyCode::Enter => self.pinned = self.under_cursor(self.cur.0, self.cur.1),
            KeyCode::Char('z') => {
                if let (Some(sl), Some(m)) = (self.pinned, self.model()) {
                    let (a, b) = (m.start[sl].max(0) as f64, (m.end[sl] as f64).min(m.n as f64));
                    let pad = ((b - a) * 0.1).max(2.0);
                    self.set_view(a - pad, b + pad);
                }
            }
            KeyCode::Char('h') => {
                // The pinned band's making (or the column's event) in History.
                let pos = match (self.pinned, self.model()) {
                    (Some(sl), Some(m)) if m.start[sl] >= 0 => m.start[sl] as usize,
                    _ => self.column_event(self.cur.0).unwrap_or(0),
                };
                self.hist_t = pos;
                self.layout = None;
                self.tab = HISTORY;
            }
            KeyCode::Char('o') => {
                if let Some(o) = self.view().timeline().ooms.last() {
                    let i = o.index as f64;
                    let span = (self.x1 - self.x0).min(self.n() / 4.0).max(MIN_SPAN);
                    self.set_view(i - span / 2.0, i + span / 2.0);
                } else {
                    self.message = "no OOM in this trace".into();
                }
            }
            _ => {}
        }
    }

    fn segments_key(&mut self, key: KeyEvent) {
        let n = self.view().segs().len();
        let nb = self.sel_segment().map_or(0, |g| g.blocks.len());
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => {
                self.seg_sel = (self.seg_sel + 1).min(n.saturating_sub(1));
                self.blk_sel = 0;
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.seg_sel = self.seg_sel.saturating_sub(1);
                self.blk_sel = 0;
            }
            KeyCode::PageDown => self.seg_sel = (self.seg_sel + 10).min(n.saturating_sub(1)),
            KeyCode::PageUp => self.seg_sel = self.seg_sel.saturating_sub(10),
            KeyCode::Right | KeyCode::Char('l') => self.blk_sel = (self.blk_sel + 1).min(nb.saturating_sub(1)),
            KeyCode::Left | KeyCode::Char('h') => self.blk_sel = self.blk_sel.saturating_sub(1),
            _ => {}
        }
    }

    fn alloc_rows(&self) -> Vec<&'a Group> {
        let s = self.s;
        let q = self.alloc_filter.trim().to_lowercase();
        self.view()
            .blame()
            .iter()
            .filter(|g| {
                q.is_empty()
                    || g.label.to_lowercase().contains(&q)
                    || g.metadata.iter().any(|(m, _)| s.s(*m).to_lowercase().contains(&q))
                    || frames::display(&s.stack(g.stack)).iter().any(|f| {
                        format!("{} {}", f.filename.as_deref().unwrap_or("undefined"), f.name.as_deref().unwrap_or("undefined"))
                            .to_lowercase()
                            .contains(&q)
                    })
            })
            .collect()
    }

    fn allocs_key(&mut self, key: KeyEvent) {
        let n = self.alloc_rows().len();
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => self.alloc_sel = (self.alloc_sel + 1).min(n.saturating_sub(1)),
            KeyCode::Up | KeyCode::Char('k') => self.alloc_sel = self.alloc_sel.saturating_sub(1),
            KeyCode::PageDown => self.alloc_sel = (self.alloc_sel + 10).min(n.saturating_sub(1)),
            KeyCode::PageUp => self.alloc_sel = self.alloc_sel.saturating_sub(10),
            KeyCode::Char('/') => self.typing = Some(self.alloc_filter.clone()),
            _ => {}
        }
    }

    /// The history list: every event, or one kind (filter 0 to 3).
    fn hist_ids(&self) -> Vec<usize> {
        let v = self.view();
        let tl = v.timeline();
        (0..tl.events.len())
            .filter(|&i| {
                let a = v.d.events[tl.events[i] as usize].action;
                match self.hist_filter {
                    1 => matches!(a, Act::Alloc | Act::FreeRequested | Act::FreeCompleted),
                    2 => matches!(a, Act::SegmentAlloc | Act::SegmentFree | Act::SegmentMap | Act::SegmentUnmap),
                    3 => matches!(a, Act::Oom | Act::Snapshot),
                    _ => true,
                }
            })
            .collect()
    }

    fn history_key(&mut self, key: KeyEvent) {
        let ids = self.hist_ids();
        if ids.is_empty() && !matches!(key.code, KeyCode::Char('t')) {
            return;
        }
        let pos = ids.partition_point(|&i| i <= self.hist_t).saturating_sub(1);
        let here = ids.get(pos) == Some(&self.hist_t);
        let go = |k: i64| ids[(k.max(0) as usize).min(ids.len() - 1)];
        let n = self.view().timeline().events.len();
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => self.hist_t = go(pos as i64 + 1),
            KeyCode::Up | KeyCode::Char('k') => self.hist_t = go(if here { pos as i64 - 1 } else { pos as i64 }),
            KeyCode::PageDown => self.hist_t = go(pos as i64 + 20),
            KeyCode::PageUp => self.hist_t = go(pos as i64 - 20),
            KeyCode::Home => self.hist_t = ids[0],
            KeyCode::End => self.hist_t = n - 1,
            KeyCode::Char('t') => {
                self.hist_filter = (self.hist_filter + 1) % 4;
                self.message = ["every event", "allocs and frees", "segment changes", "OOMs and snapshots"][self.hist_filter].into();
            }
            KeyCode::Char('o') => match self.view().timeline().ooms.last() {
                Some(o) => self.hist_t = o.index,
                None => self.message = "no OOM in this trace".into(),
            },
            KeyCode::Char('J') => self.hist_map_scroll += 1,
            KeyCode::Char('K') => self.hist_map_scroll = self.hist_map_scroll.saturating_sub(1),
            _ => {}
        }
        self.hist_map_scroll = if matches!(key.code, KeyCode::Char('J') | KeyCode::Char('K')) { self.hist_map_scroll } else { 0 };
    }

    // ---- mouse -------------------------------------------------------------------

    fn mouse(&mut self, me: MouseEvent) {
        let (x, y) = (me.column, me.row);
        let inside = |r: Rect| x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
        if let MouseEventKind::Down(MouseButton::Left) = me.kind
            && inside(self.tabs_area)
        {
            let mut at = self.tabs_area.x;
            for (i, t) in TABS.iter().enumerate() {
                let w = t.len() as u16 + 4;
                if x >= at && x < at + w {
                    self.tab = i;
                    return;
                }
                at += w + 1;
            }
            return;
        }
        match self.tab {
            TIMELINE => self.timeline_mouse(me, inside(self.plot), inside(self.strip)),
            SEGMENTS => {
                if let MouseEventKind::Down(MouseButton::Left) = me.kind
                    && inside(self.seg_list)
                {
                    let row = (y - self.seg_list.y) as usize / 2 + self.seg_scroll;
                    if row < self.view().segs().len() {
                        self.seg_sel = row;
                        // The block under the pointer, on the map line.
                        if (y - self.seg_list.y) % 2 == 1
                            && let Some(g) = self.sel_segment()
                        {
                            let w = self.seg_list.width.saturating_sub(2) as f64;
                            let off = (x.saturating_sub(self.seg_list.x + 2)) as f64 / w * g.total_size as f64;
                            self.blk_sel =
                                g.blocks.iter().position(|b| (b.offset as f64) <= off && off < (b.offset + b.size) as f64).unwrap_or(0);
                        } else {
                            self.blk_sel = 0;
                        }
                    }
                }
                match me.kind {
                    MouseEventKind::ScrollDown => self.seg_sel = (self.seg_sel + 1).min(self.view().segs().len().saturating_sub(1)),
                    MouseEventKind::ScrollUp => self.seg_sel = self.seg_sel.saturating_sub(1),
                    _ => {}
                }
            }
            HISTORY => {
                if let MouseEventKind::Down(MouseButton::Left) = me.kind
                    && inside(self.hist_list)
                {
                    let ids = self.hist_ids();
                    let k = (y - self.hist_list.y) as usize + self.hist_scroll;
                    if let Some(&i) = ids.get(k) {
                        self.hist_t = i;
                    }
                }
                match me.kind {
                    MouseEventKind::ScrollDown => self.history_key(KeyEvent::from(KeyCode::Down)),
                    MouseEventKind::ScrollUp => self.history_key(KeyEvent::from(KeyCode::Up)),
                    _ => {}
                }
            }
            ALLOCS => match me.kind {
                MouseEventKind::ScrollDown => self.allocs_key(KeyEvent::from(KeyCode::Down)),
                MouseEventKind::ScrollUp => self.allocs_key(KeyEvent::from(KeyCode::Up)),
                _ => {}
            },
            _ => match me.kind {
                MouseEventKind::ScrollDown => self.scroll[self.tab] += 3,
                MouseEventKind::ScrollUp => self.scroll[self.tab] = self.scroll[self.tab].saturating_sub(3),
                _ => {}
            },
        }
    }

    fn timeline_mouse(&mut self, me: MouseEvent, in_plot: bool, in_strip: bool) {
        let (x, y) = (me.column, me.row);
        let n = self.n();
        let strip_event = |a: &Self| (x.saturating_sub(a.strip.x) as f64 + 0.5) / a.strip.width.max(1) as f64 * n;
        match me.kind {
            MouseEventKind::Moved => {
                self.hover = if in_plot { Some((x, y)) } else { None };
                if in_plot {
                    self.cur = (x, y);
                }
            }
            MouseEventKind::Down(MouseButton::Left) if in_strip => {
                let e = strip_event(self);
                let span = self.x1 - self.x0;
                self.set_view(e - span / 2.0, e + span / 2.0);
                self.strip_drag = true;
            }
            MouseEventKind::Down(MouseButton::Left) if in_plot => {
                self.drag = Some((x, self.event_at(x)));
                self.cur = (x, y);
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if self.strip_drag {
                    let e = strip_event(self);
                    let span = self.x1 - self.x0;
                    self.set_view(e - span / 2.0, e + span / 2.0);
                }
                self.hover = None;
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.strip_drag = false;
                if let Some((x0, e0)) = self.drag.take() {
                    if x.abs_diff(x0) >= 2 {
                        let e1 = self.event_at(x);
                        self.set_view(e0.min(e1), e0.max(e1));
                    } else {
                        let now = Instant::now();
                        let double = self.last_click.is_some_and(|(t, a, b)| now - t < Duration::from_millis(400) && a == x && b == y);
                        self.last_click = Some((now, x, y));
                        self.pinned = self.under_cursor(x, y);
                        if double {
                            self.timeline_key(KeyEvent::from(KeyCode::Char('z')));
                        }
                    }
                }
            }
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown if in_plot => {
                let shift = me.modifiers.contains(KeyModifiers::SHIFT);
                let span = self.x1 - self.x0;
                let dir = if matches!(me.kind, MouseEventKind::ScrollUp) { -1.0 } else { 1.0 };
                if shift {
                    self.set_view(self.x0 + dir * span * 0.15, self.x1 + dir * span * 0.15);
                } else {
                    let at = self.event_at(x);
                    self.zoom(if dir < 0.0 { 0.75 } else { 1.0 / 0.75 }, at);
                }
            }
            _ => {}
        }
    }

    fn event_at(&self, x: u16) -> f64 {
        let w = self.plot.width.max(1) as f64;
        self.x0 + (x.saturating_sub(self.plot.x) as f64 + 0.5) / w * (self.x1 - self.x0)
    }

    /// The band under a cell (the lower of its two pixels if they differ, the top one otherwise).
    fn under_cursor(&self, x: u16, y: u16) -> Option<usize> {
        let (r, _) = self.raster.as_ref()?;
        if x < self.plot.x || y < self.plot.y || x >= self.plot.x + self.plot.width || y >= self.plot.y + self.plot.height {
            return None;
        }
        let c = (x - self.plot.x) as usize;
        let row = (y - self.plot.y) as usize * 2;
        let id = |row: usize| r.ids.get(row * r.width + c).copied().unwrap_or(0);
        let k = if id(row + 1) > 0 { id(row + 1) } else { id(row) };
        if k > 0 { Some(k as usize - 1) } else { None }
    }

    fn column_event(&self, x: u16) -> Option<usize> {
        let (r, _) = self.raster.as_ref()?;
        let c = x.checked_sub(self.plot.x)? as usize;
        r.sample.get(c).filter(|&&i| i >= 0).map(|&i| i as usize)
    }

    fn sel_segment(&self) -> Option<&'a torchcli::mem::snapshot::Segment> {
        let v = self.view();
        v.segs().get(self.seg_sel).map(|&k| &v.d.segments[k])
    }

    // ---- drawing -----------------------------------------------------------------

    fn draw(&mut self, f: &mut Frame) {
        self.frame = f.area();
        let [top, body, foot] = Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Length(1)]).areas(f.area());
        let titles: Vec<Line> = TABS.iter().enumerate().map(|(i, t)| Line::from(format!("{} {t}", i + 1))).collect();
        let tabs = Tabs::new(titles).select(self.tab).highlight_style(Style::new().bold().reversed()).divider("│");
        let tabs_w = TABS.iter().enumerate().map(|(i, t)| format!("{} {t}", i + 1).len() as u16 + 3).sum::<u16>();
        let [tl, tr] = Layout::horizontal([Constraint::Length(tabs_w.min(top.width)), Constraint::Min(0)]).areas(top);
        self.tabs_area = tl;
        f.render_widget(tabs, tl);
        let v = self.view();
        let what = match v.pool {
            Some(p) => format!("cuda:{} · {} {}", v.d.id, p.label, p.key.tuple()),
            None => format!("cuda:{}", v.d.id),
        };
        f.render_widget(Paragraph::new(format!("{} · {what}", self.name)).dim().right_aligned(), tr);
        match self.tab {
            OVERVIEW => self.draw_text(f, body, OVERVIEW),
            TIMELINE => self.draw_timeline(f, body),
            SEGMENTS => self.draw_segments(f, body),
            ALLOCS => self.draw_allocs(f, body),
            HISTORY => self.draw_history(f, body),
            _ => self.draw_text(f, body, STRUCTURE),
        }
        let pools = if v.d.pools.is_empty() { "" } else { "  p pool" };
        let devs = if self.s.devices.len() > 1 { "  D device" } else { "" };
        let keys = if let Some(q) = &self.typing {
            format!(
                "{}: {q}▏  Enter to apply · Esc to cancel",
                if self.tab == ALLOCS { "filter" } else { "search (address, file, function, metadata)" }
            )
        } else if !self.message.is_empty() {
            self.message.clone()
        } else {
            match self.tab {
                TIMELINE => format!(
                    "w/s zoom  a/d pan  0 all  drag zoom  click pin  z zoom to it  h history  / search  n/N  c colour  v segments  o OOM{pools}{devs}  ? help  q quit"
                ),
                SEGMENTS => format!("↑↓ segment  ←→ block  click a block{pools}{devs}  ? help  q quit"),
                ALLOCS => format!("↑↓ source  / filter{pools}{devs}  ? help  q quit"),
                HISTORY => {
                    format!("↑↓ event  PgUp/PgDn  Home/End  t kind  o OOM  J/K scroll the map  click an event{pools}{devs}  ? help  q quit")
                }
                _ => format!("↑↓ scroll  PgUp/PgDn{pools}{devs}  Tab next  ? help  q quit"),
            }
        };
        f.render_widget(Paragraph::new(keys).dim(), foot);
        if self.help {
            self.draw_help(f, body);
        }
    }

    fn draw_text(&mut self, f: &mut Frame, area: Rect, tab: usize) {
        let lines = if tab == OVERVIEW { &self.b.overview } else { &self.b.structure };
        let max = lines.len().saturating_sub(area.height as usize);
        self.scroll[tab] = self.scroll[tab].min(max);
        let shown: Vec<Line> = lines
            .iter()
            .skip(self.scroll[tab])
            .take(area.height as usize)
            .map(|l| {
                let t = l.trim_start();
                if l.starts_with("──") {
                    Line::from(l.clone()).fg(Color::Cyan).bold()
                } else if t.starts_with('▲') {
                    Line::from(l.clone()).fg(Color::Yellow)
                } else if t.starts_with('→') {
                    Line::from(l.clone()).fg(Color::Cyan)
                } else if t.starts_with('✓') {
                    Line::from(l.clone()).fg(Color::Green)
                } else {
                    Line::from(l.clone())
                }
            })
            .collect();
        f.render_widget(Paragraph::new(shown), area);
    }

    fn draw_timeline(&mut self, f: &mut Frame, area: Rect) {
        let v = self.view();
        let s = self.s;
        let st = v.stats();
        // The overview's six numbers, as many as fit.
        let parts = [
            format!("reserved {}", bytes(st.reserved)),
            format!("allocated {}", bytes(st.active)),
            format!("utilisation {}", pct(st.utilisation)),
            format!("free in segments {}", bytes(st.external_free)),
            format!("fragmentation {} (largest free {})", pct(st.fragmentation), bytes(st.largest_free_block)),
            format!("rounding {}", bytes(st.internal_waste)),
        ];
        let mut tiles = String::new();
        for p in parts {
            let next = if tiles.is_empty() { p } else { format!("{tiles} · {p}") };
            if next.chars().count() > area.width as usize {
                break;
            }
            tiles = next;
        }
        let (mm, oo) = match self.mode {
            Mode::Blocks => (self.b.blocks.as_ref(), self.b.segs.as_ref()),
            Mode::Segments => (self.b.segs.as_ref(), self.b.blocks.as_ref()),
        };
        let Some(m) = mm else {
            let msg = vec![
                Line::from(tiles),
                Line::from(""),
                Line::from("This snapshot has no trace: there is only its end state (Segments, Allocations)."),
                Line::from("To see memory over time, record history before the run:"),
                Line::from("    torch.cuda.memory._record_memory_history(max_entries=100_000)").fg(Color::Cyan),
            ];
            f.render_widget(Paragraph::new(msg), area);
            return;
        };
        let [head, strip, _gap, plot_area, axis, detail] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Length(2),
            Constraint::Length(1),
            Constraint::Min(6),
            Constraint::Length(1),
            Constraint::Length(7),
        ])
        .areas(area);
        let ov = oo.unwrap();
        let what = if self.mode == Mode::Blocks {
            "allocations, stacked as made · reserved drawn over"
        } else {
            "segments, stacked as mapped · allocated drawn under"
        };
        let peaks = format!(
            "{} events · peak live tensors {} · peak reserved {} · {what}{}",
            count(m.n as i64),
            bytes(self.b.blocks.as_ref().unwrap().peak),
            bytes(self.b.segs.as_ref().unwrap().peak),
            if self.by_src { " · coloured by source" } else { "" }
        );
        f.render_widget(Paragraph::new(vec![Line::from(tiles).dim(), Line::from(peaks)]), head);

        // The whole trace, as a strip, with the view marked.
        let ylab = 10u16;
        let sr = Rect { x: strip.x + ylab, width: strip.width.saturating_sub(ylab), ..strip };
        self.strip = sr;
        let y_all = (m.peak.max(ov.peak).max(1)) as f64 * 1.05;
        let key = (self.mode == Mode::Blocks, sr.width, sr.height);
        if self.strip_cache.as_ref().is_none_or(|c| c.0 != key) {
            let r = timeline::rasterize(m, 0.0, m.n as f64, sr.width as usize, sr.height as usize * 2, y_all, Some(&ov.totals));
            self.strip_cache = Some((key, r));
        }
        let srast = &self.strip_cache.as_ref().unwrap().1;
        let n = m.n as f64;
        let (va, vb) = ((self.x0 / n * sr.width as f64) as u16, ((self.x1 / n * sr.width as f64).ceil() as u16).max(1));
        let colours = colours_of(if self.mode == Mode::Blocks { &self.b.by_source } else { &self.b.by_seg_source }, self.by_src);
        draw_raster(f.buffer_mut(), sr, srast, &colours);
        for c in 0..sr.width {
            let inside = c >= va && c < vb;
            for r in 0..sr.height {
                let cell = &mut f.buffer_mut()[(sr.x + c, sr.y + r)];
                if !inside {
                    cell.set_fg(grey(cell.fg));
                    cell.set_bg(grey(cell.bg));
                }
            }
        }
        f.render_widget(Paragraph::new("    trace").dim(), Rect { width: ylab, ..strip });

        // The plot.
        let pr = Rect { x: plot_area.x + ylab, width: plot_area.width.saturating_sub(ylab), ..plot_area };
        let resized = self.plot != pr;
        self.plot = pr;
        if resized || self.cur.0 < pr.x || self.cur.0 >= pr.x + pr.width || self.cur.1 < pr.y || self.cur.1 >= pr.y + pr.height {
            self.cur = (pr.x + pr.width / 2, pr.y + pr.height.saturating_sub(1));
        }
        let (a, b) = (self.x0.floor() as i64, self.x1.ceil() as i64);
        let y_max = (timeline::range_max(&m.totals, a, b).max(timeline::range_max(&ov.totals, a, b)).max(1)) as f64 * 1.08;
        let r = timeline::rasterize(m, self.x0, self.x1, pr.width as usize, pr.height as usize * 2, y_max, Some(&ov.totals));
        let hits = self.hits.as_ref().map(|h| &h.hits);
        let pinned = self.pinned;
        draw_raster(f.buffer_mut(), pr, &r, &|id| {
            let c = colours(id);
            match (pinned, hits) {
                (Some(p), _) if p + 1 == id as usize => Color::Rgb(245, 245, 250),
                (_, Some(h)) if !h[id as usize - 1] => grey(c),
                _ => c,
            }
        });
        // The other series, as a line.
        for c in 0..pr.width as usize {
            if r.sample[c] < 0 {
                continue;
            }
            let o = r.overlay_max[c];
            let px = ((1.0 - o / y_max) * (pr.height as f64 * 2.0)).floor() as i64;
            if px >= 0 && (px as u16) < pr.height * 2 {
                let cell = &mut f.buffer_mut()[(pr.x + c as u16, pr.y + (px as u16) / 2)];
                cell.set_symbol(if px % 2 == 0 { "▔" } else { "▁" });
                cell.set_fg(if self.mode == Mode::Blocks { RESERVED } else { LIVE });
            }
        }
        // OOMs, and the cursor.
        let tlv = v.timeline();
        for o in &tlv.ooms {
            let i = o.index as f64;
            if i >= self.x0 && i < self.x1 {
                let c = ((i - self.x0) / (self.x1 - self.x0) * pr.width as f64) as u16;
                let cell = &mut f.buffer_mut()[(pr.x + c.min(pr.width - 1), pr.y)];
                cell.set_symbol("▼");
                cell.set_fg(Color::Red);
            }
        }
        let cell = &mut f.buffer_mut()[(self.cur.0, self.cur.1)];
        cell.set_symbol("┼");
        cell.set_fg(Color::White);
        let yl = |b: f64| format!("{:>9}", short(b as i64));
        f.render_widget(Paragraph::new(yl(y_max)).dim(), Rect { x: plot_area.x, y: pr.y, width: ylab, height: 1 });
        f.render_widget(Paragraph::new(yl(y_max / 2.0)).dim(), Rect { x: plot_area.x, y: pr.y + pr.height / 2, width: ylab, height: 1 });
        f.render_widget(
            Paragraph::new(format!("{:>9}", "0")).dim(),
            Rect { x: plot_area.x, y: pr.y + pr.height - 1, width: ylab, height: 1 },
        );
        let e0 = tlv.events.get(self.x0 as usize).copied().unwrap_or(0);
        let e1 = tlv.events.get((self.x1 as usize).saturating_sub(1)).copied().unwrap_or(0);
        let ax = format!("{:<w$}{}", ev_id(e0), ev_id(e1), w = (pr.width as usize).saturating_sub(ev_id(e1).len()));
        f.render_widget(Paragraph::new(ax).dim(), Rect { x: pr.x, width: pr.width, ..axis });
        self.raster = Some((r, y_max));

        // What is under the cursor, or pinned.
        let slot = self.pinned.or_else(|| self.under_cursor(self.cur.0, self.cur.1));
        let mut lines = vec![];
        if let Some(c) = self.column_event(self.cur.0)
            && let Some((r, _)) = &self.raster
        {
            let col = (self.cur.0 - pr.x) as usize;
            lines.push(
                Line::from(format!(
                    "{} · stack {} · {} {}",
                    ev_id(tlv.events[c]),
                    bytes(r.stack_top[col] as i64),
                    if self.mode == Mode::Blocks { "reserved" } else { "allocated" },
                    bytes(r.overlay_max[col] as i64)
                ))
                .dim(),
            );
        }
        if let Some(sl) = slot {
            let bd = timeline::describe(v.d, &tlv.events, m, sl);
            let t0 = tlv.events.iter().find_map(|&k| v.d.events[k as usize].time_us);
            let at = |us: Option<i64>| match (us, t0) {
                (Some(a), Some(t0)) => format!(" at {}", duration((a - t0) as f64)),
                _ => String::new(),
            };
            let made = if bd.start < 0 {
                "made before the trace".to_owned()
            } else {
                format!("made {}{}", ev_id(tlv.events[bd.start as usize]), at(bd.start_us))
            };
            let freed = if bd.alive {
                "alive at the snapshot".to_owned()
            } else {
                format!("freed {}{}", ev_id(tlv.events[bd.end as usize]), at(bd.end_us))
            };
            let life = match (bd.start_us, bd.end_us) {
                (Some(a), Some(b)) => format!(", {} later", duration((b - a) as f64)),
                _ => String::new(),
            };
            lines.push(Line::from(vec![
                Span::from(if pinned == Some(sl) { "pinned  " } else { "" }).bold(),
                Span::from(bytes(bd.size)).bold(),
                Span::from(format!(" · {} · {made} · {freed}{life}", bd.address.map_or(String::new(), addr))),
            ]));
            lines.push(Line::from(vec![Span::from("from ").dim(), Span::from(s.source_label(bd.stack)).bold()]));
            if bd.meta != 0 {
                lines.push(Line::from(vec![Span::from("user_metadata ").dim(), Span::from(s.s(bd.meta).to_owned()).fg(Color::Cyan)]));
            }
            let region = bd.prov.region(s);
            if !region.is_empty() {
                lines.push(Line::from(vec![Span::from("compiled region ").dim(), Span::from(region.to_owned()).fg(Color::Magenta)]));
            }
            for fr in frames::display(&s.stack(bd.stack)).iter().take(3) {
                lines.push(Line::from(format!("  {}", short_line(fr))).dim());
            }
        } else {
            lines.push(Line::from("Hover or move the cursor over a band to see it; click or Enter to pin it.").dim());
        }
        f.render_widget(Paragraph::new(lines).block(Block::bordered().border_style(Style::new().fg(DIMC))), detail);
    }

    fn draw_segments(&mut self, f: &mut Frame, area: Rect) {
        let v = self.view();
        let s = self.s;
        let segs = v.segs();
        let st = v.stats();
        let [head, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(4)]).areas(area);
        f.render_widget(
            Paragraph::new(format!(
                "{} segments · {} reserved · {} live · {} free in {} blocks, largest {}     █ live  ▒ pending free  · free",
                count(segs.len() as i64),
                bytes(st.reserved),
                bytes(st.active),
                bytes(st.external_free),
                count(st.free_blocks),
                bytes(st.largest_free_block)
            ))
            .dim(),
            head,
        );
        let [list, detail] = Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(body);
        self.seg_list = list;
        let per = 2usize;
        let rows = (list.height as usize / per).max(1);
        if self.seg_sel < self.seg_scroll {
            self.seg_scroll = self.seg_sel;
        } else if self.seg_sel >= self.seg_scroll + rows {
            self.seg_scroll = self.seg_sel + 1 - rows;
        }
        let mut lines = vec![];
        for (i, &k) in segs.iter().enumerate().skip(self.seg_scroll).take(rows) {
            let g = &v.d.segments[k];
            let sel = i == self.seg_sel;
            let pool =
                v.d.pools.iter().find(|p| p.key == g.pool && v.pool.is_none() && p.kind != torchcli::mem::snapshot::PoolKind::Default);
            let mut head = format!(
                "{} {} {} {}{}· {} live · {} free{}",
                addr(g.address),
                bytes(g.total_size),
                g.kind,
                if g.is_expandable { "expandable " } else { "" },
                pool.map_or(String::new(), |p| format!("{} {} ", p.label, p.key.tuple())),
                bytes(g.active_size),
                bytes(g.free()),
                if g.fragments() > 1 { format!(" in {} pieces", g.fragments()) } else { String::new() }
            );
            if g.stream != 0 {
                head.push_str(&format!(" · {}", g.stream_name));
            }
            let style = if sel { Style::new().bold().reversed() } else { Style::new() };
            lines.push(Line::from(Span::styled(format!(" {head}"), style)));
            let w = list.width.saturating_sub(2) as usize;
            let bl: Vec<(i64, i64, State)> = g.blocks.iter().map(|b| (b.offset, b.size, b.state)).collect();
            let mark = if sel { g.blocks.get(self.blk_sel).map(|b| (b.offset, b.size)) } else { None };
            lines.push(seg_line(g.total_size, &bl, w, mark));
        }
        f.render_widget(Paragraph::new(lines), list);

        let mut d = vec![];
        if let Some(g) = self.sel_segment()
            && let Some(b) = g.blocks.get(self.blk_sel)
        {
            let state = match b.state {
                State::Allocated => "allocated",
                State::PendingFree => "pending free",
                State::Inactive => "free",
                State::Other(x) => s.s(x),
            };
            d.push(Line::from(vec![
                Span::from(bytes(b.size)).bold(),
                Span::from(format!(" {state} · {} · block {} of {}", addr(b.address), b.index + 1, g.blocks.len())),
            ]));
            d.push(Line::from(format!("offset {} in a {} {} segment", bytes(b.offset), bytes(g.total_size), g.kind)).dim());
            if b.active {
                let waste = b.size - b.requested;
                d.push(Line::from(format!(
                    "the tensor asked for {}{}",
                    bytes(b.requested),
                    if waste > 0 { format!(" · {} lost to rounding", bytes(waste)) } else { String::new() }
                )));
                d.push(Line::from(vec![Span::from("allocated at ").dim(), Span::from(s.source_label(b.stack)).bold()]));
                if b.meta != 0 {
                    d.push(Line::from(vec![Span::from("user_metadata ").dim(), Span::from(s.s(b.meta).to_owned()).fg(Color::Cyan)]));
                }
                for (t, _) in &b.annotations {
                    d.push(Line::from(vec![Span::from("annotated ").dim(), Span::from(s.s(*t).to_owned()).fg(Color::Cyan)]));
                }
                let p = timeline::provenance_block(v.d, g_index(v, g), b.index);
                let region = p.region(s);
                if !region.is_empty() {
                    d.push(Line::from(vec![Span::from("compiled region ").dim(), Span::from(region.to_owned()).fg(Color::Magenta)]));
                }
                d.push(Line::from(""));
                d.extend(stack_lines(s, b.stack, detail.height as usize));
                let fwd = &s.fwd[p.forward as usize];
                if !fwd.is_empty() {
                    d.push(Line::from("forward-pass stack, where this tensor was made:").dim());
                    for l in fwd.concat().trim_end().lines() {
                        d.push(Line::from(format!("  {l}")).dim());
                    }
                }
            }
        }
        f.render_widget(Paragraph::new(d).wrap(Wrap { trim: false }).block(Block::bordered().border_style(Style::new().fg(DIMC))), detail);
    }

    fn draw_allocs(&mut self, f: &mut Frame, area: Rect) {
        let v = self.view();
        let s = self.s;
        let rows = self.alloc_rows();
        let total = v.stats().active;
        self.alloc_sel = self.alloc_sel.min(rows.len().saturating_sub(1));
        let [list, detail] = Layout::horizontal([Constraint::Percentage(58), Constraint::Percentage(42)]).areas(area);
        let h = list.height.saturating_sub(1) as usize;
        let first = self.alloc_sel.saturating_sub(h.saturating_sub(1));
        let mut lines = vec![
            Line::from(format!(
                "{:>10} {:>5} {:>6} {:>9}  source{}",
                "bytes",
                "share",
                "blocks",
                "largest",
                if self.alloc_filter.is_empty() { String::new() } else { format!("  (filter: {})", self.alloc_filter) }
            ))
            .dim(),
        ];
        let w = list.width as usize;
        for (i, g) in rows.iter().enumerate().skip(first).take(h) {
            let mut src = g.label.clone();
            if let Some((m, _)) = g.metadata.first() {
                src = format!("{src} [{}]", s.s(*m));
            }
            let t = format!(
                "{:>10} {:>5} {:>6} {:>9}  {}",
                bytes(g.bytes),
                pct(if total > 0 { g.bytes as f64 / total as f64 } else { 0.0 }),
                count(g.count),
                bytes(g.largest),
                src
            );
            let st = if i == self.alloc_sel { Style::new().reversed() } else { Style::new() };
            lines.push(Line::from(Span::styled(cut(&t, w), st)));
        }
        if rows.is_empty() {
            lines.push(Line::from("nothing alive matches").dim());
        }
        f.render_widget(Paragraph::new(lines), list);
        let mut d = vec![];
        if let Some(g) = rows.get(self.alloc_sel) {
            d.push(Line::from(g.label.clone()).bold());
            d.push(Line::from(format!(
                "{} in {} blocks · asked {} · largest {}",
                bytes(g.bytes),
                count(g.count),
                bytes(g.requested),
                bytes(g.largest)
            )));
            for (m, n) in &g.metadata {
                d.push(Line::from(vec![Span::from(s.s(*m).to_owned()).fg(Color::Cyan), Span::from(format!("  {}", bytes(*n))).dim()]));
            }
            d.push(Line::from(""));
            d.extend(stack_lines(s, g.stack, 60));
        }
        f.render_widget(Paragraph::new(d).wrap(Wrap { trim: false }).block(Block::bordered().border_style(Style::new().fg(DIMC))), detail);
    }

    fn draw_history(&mut self, f: &mut Frame, area: Rect) {
        let v = self.view();
        let s = self.s;
        let tl = v.timeline();
        let Some(h) = &self.b.history else {
            f.render_widget(Paragraph::new("This snapshot has no trace, so there is only its end state: see Segments."), area);
            return;
        };
        let n = tl.events.len();
        self.hist_t = self.hist_t.min(n - 1);
        if self.layout.as_ref().is_none_or(|l| l.0 != self.hist_t) {
            self.layout = Some((self.hist_t, history::layout_at(v.d, h, self.hist_t as i64)));
        }
        let l = &self.layout.as_ref().unwrap().1;
        let [list, main] = Layout::horizontal([Constraint::Length(44), Constraint::Min(30)]).areas(area);
        self.hist_list = list;
        let ids = self.hist_ids();
        let pos = ids.partition_point(|&i| i <= self.hist_t).saturating_sub(1);
        let hgt = list.height as usize;
        if pos < self.hist_scroll || pos >= self.hist_scroll + hgt {
            self.hist_scroll = pos.saturating_sub(hgt / 2);
        }
        let mut lines = vec![];
        for &i in ids.iter().skip(self.hist_scroll).take(hgt) {
            let k = tl.events[i];
            let e = &v.d.events[k as usize];
            let colour = match e.action {
                Act::Alloc => Color::Green,
                Act::Oom => Color::Red,
                Act::SegmentAlloc | Act::SegmentMap | Act::SegmentFree | Act::SegmentUnmap => RESERVED,
                _ => DIMC,
            };
            let t = format!(
                "{:>7} {:<9} {:>9} {}",
                ev_id(k),
                act_label(s, e.action),
                e.size.map_or(String::new(), bytes),
                if e.action == Act::Oom { String::new() } else { e.addr.map_or(String::new(), addr) }
            );
            let mut sp = Span::from(t).fg(colour);
            if i == self.hist_t {
                sp = sp.reversed();
            }
            lines.push(Line::from(sp));
        }
        f.render_widget(Paragraph::new(lines), list);

        let k = tl.events[self.hist_t];
        let e = &v.d.events[k as usize];
        let st = &l.stats;
        let mut card = vec![Line::from(vec![
            Span::from(format!("{} ", ev_id(k))).bold(),
            Span::from(act_label(s, e.action)).fg(if e.action == Act::Oom { Color::Red } else { Color::Cyan }).bold(),
            Span::from(format!(
                " {} {}{}",
                e.size.map_or(String::new(), bytes),
                if e.action == Act::Oom { String::new() } else { e.addr.map_or(String::new(), addr) },
                if self.hist_t == n - 1 { " · the snapshot" } else { "" }
            )),
        ])];
        if e.action == Act::Oom {
            card.push(Line::from(torchcli::mem::analysis::oom_reason(e.size0(), e.device_free, st)).fg(Color::Red));
        }
        if e.stack != 0 {
            card.push(Line::from(vec![Span::from("at ").dim(), Span::from(s.source_label(e.stack)).bold()]));
        }
        if e.meta != 0 {
            card.push(Line::from(vec![Span::from("user_metadata ").dim(), Span::from(s.s(e.meta).to_owned()).fg(Color::Cyan)]));
        }
        card.push(Line::from(format!(
            "{} reserved · {} live tensors · {} free in {} pieces, largest {} · {} segments · {} live blocks",
            bytes(st.reserved),
            bytes(st.allocated),
            bytes(st.free_bytes),
            count(st.free_blocks),
            bytes(st.largest_free),
            count(st.segments),
            count(st.live_blocks)
        )));
        if h.inconsistent > 0 {
            card.push(
                Line::from(format!("{} events could not be reconciled with the snapshot: some states are approximate", h.inconsistent))
                    .fg(Color::Yellow),
            );
        }
        let ch: u16 = card.iter().map(|l| (l.width() as u16).div_ceil(main.width.max(1)).max(1)).sum::<u16>() + 1;
        let [cr, mr] = Layout::vertical([Constraint::Length(ch), Constraint::Min(3)]).areas(main);
        f.render_widget(Paragraph::new(card).wrap(Wrap { trim: false }), cr);
        // The map then, the segment the event touched first.
        let mark = if matches!(e.action, Act::Oom | Act::Snapshot) { None } else { e.addr };
        let mut order: Vec<&history::LSegment> = l.segments.iter().collect();
        if let Some(mk) = mark {
            order.sort_by_key(|g| !(mk >= g.address && mk < g.address + g.total_size));
        }
        let mut lines = vec![];
        let w = mr.width.saturating_sub(2) as usize;
        for g in order.iter().skip(self.hist_map_scroll).take(mr.height as usize / 2) {
            let touched = mark.is_some_and(|mk| mk >= g.address && mk < g.address + g.total_size);
            let head = format!(
                " {} {} {}{} · {} live · {} free",
                addr(g.address),
                bytes(g.total_size),
                g.kind,
                if g.is_expandable { " expandable" } else { "" },
                bytes(g.active_size),
                bytes(g.total_size - g.active_size)
            );
            lines.push(if touched { Line::from(head).fg(Color::Yellow) } else { Line::from(head) });
            let bl: Vec<(i64, i64, State)> = g.blocks.iter().map(|b| (b.offset, b.size, b.state)).collect();
            let mk = mark.and_then(|mk| g.blocks.iter().find(|b| mk >= b.address && mk < b.address + b.size)).map(|b| (b.offset, b.size));
            lines.push(seg_line(g.total_size, &bl, w, mk));
        }
        if l.segments.is_empty() {
            lines.push(Line::from("Nothing reserved at this point.").dim());
        }
        f.render_widget(Paragraph::new(lines), mr);
    }

    fn draw_help(&self, f: &mut Frame, area: Rect) {
        let text = vec![
            Line::from("torchcli mem tui").bold(),
            Line::from(""),
            Line::from("1 Overview     the numbers at the snapshot, the pools, who holds it, and what looks wrong"),
            Line::from("2 Timeline     every allocation over the trace, stacked as made; reserved drawn over"),
            Line::from("3 Segments     the memory map: every segment drawn to scale; pick a block for its stack"),
            Line::from("4 Allocations  live memory by the line that allocated it"),
            Line::from("5 History      the allocator's state right after any event"),
            Line::from("6 Structure    device → pool → free list → segment → who holds it"),
            Line::from(""),
            Line::from("Timeline: w/s or the wheel zoom, a/d or shift+wheel pan, drag to zoom to a stretch, 0 shows all."),
            Line::from("  Hover a band for what it is; click (or Enter) pins it, double-click or z zooms to its life,"),
            Line::from("  h shows the allocator when it was made. / searches by address or by file, function or"),
            Line::from("  metadata (n, N go through the matches); c colours by source line; v shows segments; o the OOM."),
            Line::from("  The strip above is the whole trace; click it to move there."),
            Line::from(""),
            Line::from("p picks a pool (the whole device, then each), D a device. Tab and 1-6 change tabs. q quits."),
            Line::from(""),
            Line::from("Any key closes this.").dim(),
        ];
        let w = 104.min(area.width);
        let h = (text.len() as u16 + 2).min(area.height);
        let r = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
        f.render_widget(ratatui::widgets::Clear, r);
        f.render_widget(Paragraph::new(text).block(Block::bordered().padding(ratatui::widgets::Padding::horizontal(1))), r);
    }
}

/// The colour of each band: by allocation, as memory viz draws them, or by source line.
fn colours_of(by: &[u8], by_src: bool) -> impl Fn(i32) -> Color + '_ {
    move |id: i32| {
        let slot = id as usize - 1;
        let k = if by_src { by.get(slot).copied().unwrap_or(0) as usize } else { slot % PALETTE.len() };
        rgb(PALETTE[k])
    }
}

fn g_index(v: View, g: &torchcli::mem::snapshot::Segment) -> usize {
    v.d.segments.iter().position(|x| std::ptr::eq(x, g)).unwrap_or(0)
}

/// Bytes, short, for an axis: 1.5G, 300M, 12K.
fn short(n: i64) -> String {
    let a = n.abs() as f64;
    if a >= 1073741824.0 {
        format!("{:.1}G", n as f64 / 1073741824.0)
    } else if a >= 1048576.0 {
        format!("{}M", (n as f64 / 1048576.0).round())
    } else if a >= 1024.0 {
        format!("{}K", (n as f64 / 1024.0).round())
    } else {
        format!("{n}")
    }
}

/// A raster at two pixels a cell: the upper half-block in the top pixel's colour on the bottom's.
fn draw_raster(buf: &mut Buffer, area: Rect, r: &Raster, colour: &dyn Fn(i32) -> Color) {
    for row in 0..area.height as usize {
        for c in 0..area.width as usize {
            let (top, bot) = (r.ids[(row * 2) * r.width + c], r.ids[(row * 2 + 1) * r.width + c]);
            let cell = &mut buf[(area.x + c as u16, area.y + row as u16)];
            match (top > 0, bot > 0) {
                (false, false) => {
                    cell.set_symbol(" ");
                }
                (true, true) => {
                    cell.set_symbol("▀");
                    cell.set_fg(colour(top));
                    cell.set_bg(colour(bot));
                }
                (true, false) => {
                    cell.set_symbol("▀");
                    cell.set_fg(colour(top));
                }
                (false, true) => {
                    cell.set_symbol("▄");
                    cell.set_fg(colour(bot));
                }
            }
        }
    }
}

/// A segment drawn to scale across `w` cells, with one block marked.
fn seg_line(total: i64, blocks: &[(i64, i64, State)], w: usize, mark: Option<(i64, i64)>) -> Line<'static> {
    let mut spans = vec![Span::from(" ")];
    if total <= 0 || w == 0 {
        return Line::from(spans);
    }
    let cell = total as f64 / w as f64;
    for c in 0..w {
        let (lo, hi) = (c as f64 * cell, (c + 1) as f64 * cell);
        let (mut live, mut pend) = (0f64, 0f64);
        for &(off, size, st) in blocks {
            let (a, b) = (off as f64, (off + size) as f64);
            if b <= lo || a >= hi {
                continue;
            }
            let ov = b.min(hi) - a.max(lo);
            match st {
                State::Allocated => live += ov,
                State::PendingFree => pend += ov,
                _ => {}
            }
        }
        let marked = mark.is_some_and(|(a, s)| (a as f64) < hi && ((a + s) as f64) > lo);
        let (ch, col) = if live + pend == 0.0 {
            ("·", FREE)
        } else if pend > live {
            ("▒", PENDING)
        } else if live + pend >= cell * 0.5 {
            ("█", LIVE)
        } else {
            ("▌", LIVE)
        };
        let mut st = Style::new().fg(col);
        if marked {
            st = st.bg(Color::Rgb(60, 60, 90)).add_modifier(Modifier::BOLD);
            if ch == "·" {
                spans.push(Span::styled("░", st.fg(Color::White)));
                continue;
            }
            st = st.fg(Color::White);
        }
        spans.push(Span::styled(ch, st));
    }
    Line::from(spans)
}

/// A frame for a narrow panel: the path from the package on, or its last two parts.
fn short_line(f: &frames::Frame) -> String {
    let full = frames::line(f);
    let Some(file) = f.filename.as_deref().filter(|x| *x != "??" && !x.is_empty()) else { return full };
    let short = match file.rfind("-packages/") {
        Some(i) => file[i + 10..].to_owned(),
        None => {
            let parts: Vec<&str> = file.rsplit('/').take(2).collect();
            parts.into_iter().rev().collect::<Vec<_>>().join("/")
        }
    };
    full.replacen(file, &short, 1)
}

fn stack_lines(s: &Snapshot, stack: u32, limit: usize) -> Vec<Line<'static>> {
    let all = s.stack(stack);
    let fs = frames::display(&all);
    if fs.is_empty() {
        return vec![Line::from("no stack recorded").dim()];
    }
    let mut out = vec![Line::from("stack, innermost first").dim()];
    for f in fs.iter().take(limit) {
        let st = match frames::kind(f) {
            frames::Kind::User => Style::new(),
            _ => Style::new().fg(DIMC),
        };
        out.push(Line::from(Span::styled(short_line(f), st)));
        let fx = frames::fx_label(Some(f));
        if !fx.is_empty() {
            out.push(Line::from(format!("   ↳ FX {fx}")).fg(Color::Magenta));
        }
    }
    out
}
