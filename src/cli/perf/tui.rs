//! The timeline, in a terminal: every lane of every thread and stream, zoomed
//! and panned with the keyboard or the mouse, laid out as perfview lays it out
//! (CPU above, GPU below); every event in time order beside it (History); and
//! the tables. Enter on a table row goes to its longest event on the timeline.
//!
//! A frame costs what is on screen: each cell of each lane is a binary search
//! and a difference of running totals, however many events it covers.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::Result;
use ratatui::crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use ratatui::crossterm::execute;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell as TCell, Paragraph, Row as TRow, Table, TableState, Tabs, Wrap};
use ratatui::{DefaultTerminal, Frame};
use regex::Regex;
use torchcli::perf::Model;
use torchcli::perf::analysis::By;
use torchcli::perf::format::{count, pct, time};
use torchcli::perf::kinds::{GROUP_LABEL, KIND_LABEL, g, is_gpu_work, is_launch, k};
use torchcli::perf::model::{Row, TABLE_OPS, Windows, lower_bound};

const TABS: [&str; 5] = ["Timeline", "History", "Kernels", "Ops", "Blame"];
const TIMELINE: usize = 0;
const HISTORY: usize = 1;
/// The first of the tables; `tables[tab - TABLES]`.
const TABLES: usize = 2;
const LABEL_W: u16 = 26;

struct RowDef {
    track: usize,
    lane: u32,
    label: String,
    first_of_thread: bool,
    thread: u32,
    gpu: bool,
}

struct App<'a> {
    m: &'a Model,
    name: String,
    tab: usize,
    rows: Vec<RowDef>,
    python_open: bool,
    /// Threads folded to one lane, or unfolded, by hand; the rest as perfview has them.
    folds: HashMap<u32, bool>,
    view: (i64, i64),
    cursor: i64,
    row: usize,
    scroll: usize,
    gpu_scroll: usize,
    /// Which row is drawn on which line of the screen, for the mouse.
    screen: Vec<(u16, usize)>,
    kernels: Vec<Row>,
    ops: Vec<Row>,
    blame: Vec<torchcli::perf::analysis::Blame>,
    tables: [TableState; 3],
    search: Option<Regex>,
    typing: Option<String>,
    message: String,
    area: Rect, // where the lanes were drawn, for the mouse
    help: bool,
    /// The file as it was named, for the commands the menu copies.
    path: String,
    /// History: every event in time order, of one kind or all, and matching the search.
    hist_kind: Option<u8>,
    hist_cache: Option<(Option<u8>, String, Rc<Vec<u32>>)>,
    kind_counts: Vec<u64>,
    hist_scroll: usize,
    hist_last: usize,
    /// The event the history last chose, while the cursor is still on it.
    picked: Option<usize>,
    // Where things were drawn, for the mouse.
    tabs_area: Rect,
    hist_area: Rect,
    hist_list_y: u16,
    over_area: Rect,
    steps_area: Rect,
    labels_area: Rect,
    table_area: Rect,
    frame: Rect,
    overview: (u16, Vec<f64>),
    // The mouse.
    hover: Option<(u16, u16)>,
    drag: Option<(u16, i64, i64)>,
    over_drag: bool,
    last_click: Option<(u16, u16, Instant)>,
    menu: Option<Menu>,
    tip: Option<(u16, u16, Vec<Line<'static>>)>,
}

/// A right-click menu.
struct Menu {
    title: String,
    items: Vec<(String, Act)>,
    sel: usize,
    at: (u16, u16),
    area: Rect,
}

#[derive(Clone)]
enum Act {
    Zoom(usize),
    Go(usize),
    Highlight(String),
    ClearSearch,
    Copy(String),
    Fold(u32),
    Python,
    All,
}

/// The events of the history: all of them (the model's own list) or a filtered copy.
enum Ids<'a> {
    All(&'a [u32]),
    Some(Rc<Vec<u32>>),
}
impl Ids<'_> {
    fn get(&self) -> &[u32] {
        match self {
            Ids::All(x) => x,
            Ids::Some(x) => x,
        }
    }
}

pub fn run(path: &Path, m: Model) -> Result<()> {
    let all = Windows::all();
    let by = if m.tracks.iter().any(|t| t.group == g::PYTHON) { By::Source } else { By::Op };
    let mut ops = m.cpu_stats(TABLE_OPS, &all);
    ops.sort_by(|a, b| b.self_time.cmp(&a.self_time));
    let mut app = App {
        m: &m,
        name: path.file_name().map_or(path.display().to_string(), |n| n.to_string_lossy().into_owned()),
        tab: 0,
        rows: vec![],
        python_open: false,
        folds: HashMap::new(),
        view: (0, m.span),
        cursor: m.span / 2,
        row: 0,
        scroll: 0,
        gpu_scroll: 0,
        screen: vec![],
        kernels: m.kernel_stats(&all),
        ops,
        blame: m.blame(by, &all, false),
        tables: Default::default(),
        search: None,
        typing: None,
        message: String::new(),
        area: Rect::default(),
        help: false,
        path: super::arg(path),
        hist_kind: None,
        hist_cache: None,
        kind_counts: vec![],
        hist_scroll: 0,
        hist_last: usize::MAX,
        picked: None,
        tabs_area: Rect::default(),
        hist_area: Rect::default(),
        hist_list_y: 0,
        over_area: Rect::default(),
        steps_area: Rect::default(),
        labels_area: Rect::default(),
        table_area: Rect::default(),
        frame: Rect::default(),
        overview: (0, vec![]),
        hover: None,
        drag: None,
        over_drag: false,
        last_click: None,
        menu: None,
        tip: None,
    };
    for t in &mut app.tables {
        t.select(Some(0));
    }
    app.build_rows();
    // Start on a step, if there are any: the whole trace is mostly setup.
    if let Some(s) = m.steps().first() {
        app.zoom_to(s.start, s.end);
        app.cursor = s.start + (s.end - s.start) / 2;
    }
    let mut terminal = ratatui::init();
    execute!(std::io::stdout(), EnableMouseCapture)?;
    let r = app.run(&mut terminal);
    execute!(std::io::stdout(), DisableMouseCapture)?;
    ratatui::restore();
    r
}

fn kind_color(kind: u8) -> Color {
    match kind {
        k::KERNEL => Color::Rgb(76, 175, 80),
        k::MEMCPY | k::MEMSET => Color::Rgb(230, 180, 40),
        k::GPU_ANNOTATION | k::ANNOTATION => Color::Rgb(186, 104, 200),
        k::OP => Color::Rgb(66, 133, 244),
        k::RUNTIME | k::DRIVER => Color::Rgb(120, 144, 200),
        k::PYTHON => Color::Rgb(38, 166, 154),
        k::MODULE => Color::Rgb(0, 150, 170),
        k::SYNC => Color::Rgb(229, 115, 115),
        k::GRAPH_NODE => Color::Rgb(129, 199, 132),
        _ => Color::Rgb(140, 140, 140),
    }
}

fn shade(c: Color, f: f32) -> Color {
    match c {
        Color::Rgb(r, g, b) => Color::Rgb((r as f32 * f) as u8, (g as f32 * f) as u8, (b as f32 * f) as u8),
        c => c,
    }
}

/// Is the track's first lane nothing but ProfilerSteps? As perfview's `onlySteps`.
fn only_steps(m: &Model, ti: usize) -> bool {
    let t = &m.tracks[ti];
    if t.group != g::ANNOTATION && t.group != g::GPU_ANNOTATION {
        return false;
    }
    let (lo, hi) = m.lane(t.lane as usize);
    (lo..hi).all(|i| m.name_of(i).starts_with("ProfilerStep"))
}

/// How busy a thread is: its busiest track's first lane, as a share of the trace
/// (ranges left out). As perfview's `activity` in layout.js.
fn activity(m: &Model, tracks: &[usize]) -> f64 {
    let mut best = 0f64;
    for &i in tracks {
        let t = &m.tracks[i];
        if t.group == g::GPU_ANNOTATION || t.group == g::ANNOTATION {
            continue;
        }
        let (lo, hi) = (m.lane_start[t.lane as usize] as usize, m.lane_start[t.lane as usize + 1] as usize);
        best = best.max((m.cum[hi] - m.cum[lo]) as f64 / m.span.max(1) as f64);
    }
    best
}

impl<'a> App<'a> {
    fn build_rows(&mut self) {
        let m = self.m;
        let keep = self.rows.get(self.row).map(|r| (r.track, r.lane));
        // As perfview draws it (`blocks` in layout.js): the CPU on top, main thread
        // first, then autograd, the other threads, and the GPUs below, busiest first.
        let mut threads: Vec<u32> = m.tracks.iter().map(|t| t.thread).collect();
        threads.sort();
        threads.dedup();
        let mut blocks: Vec<(u32, Vec<usize>, f64)> = threads
            .into_iter()
            .map(|th| {
                let mut tracks: Vec<usize> = (0..m.tracks.len()).filter(|&i| m.tracks[i].thread == th).collect();
                tracks.sort_by_key(|&i| m.tracks[i].group);
                let act = activity(m, &tracks);
                (th, tracks, act)
            })
            .collect();
        let rank = |th: u32| {
            let t = &m.threads[th as usize];
            if t.main {
                0
            } else if t.label.starts_with("autograd") {
                1
            } else if t.gpu {
                3
            } else {
                2
            }
        };
        blocks.sort_by(|a, b| {
            let (ta, tb) = (&m.threads[a.0 as usize], &m.threads[b.0 as usize]);
            rank(a.0)
                .cmp(&rank(b.0))
                .then_with(|| if ta.gpu && tb.gpu { ta.device.cmp(&tb.device) } else { std::cmp::Ordering::Equal })
                .then_with(|| b.2.total_cmp(&a.2))
        });
        // A quiet thread (not the main one, busy under 1%) is folded to its fullest
        // lane; the first GPU never is, so a nearly idle GPU still shows.
        let top_gpu = blocks.iter().find(|b| m.threads[b.0 as usize].gpu).map(|b| b.0);
        let has_steps = !m.steps().is_empty();
        self.rows.clear();
        for (th, tracks, act) in blocks {
            let thread = &m.threads[th as usize];
            // Python's stack is hidden until asked for (p), as in perfview.
            let tracks: Vec<usize> = tracks.into_iter().filter(|&i| self.python_open || m.tracks[i].group != g::PYTHON).collect();
            if tracks.is_empty() {
                continue;
            }
            let quiet = !thread.main && act < 0.01 && Some(th) != top_gpu;
            if self.folds.get(&th).copied().unwrap_or(quiet) {
                let ti = *tracks.iter().max_by_key(|&&i| m.tracks[i].hi - m.tracks[i].lo).unwrap();
                let label = format!("{} (f)", thread.label);
                self.rows.push(RowDef { track: ti, lane: m.tracks[ti].lane, label, first_of_thread: true, thread: th, gpu: thread.gpu });
                continue;
            }
            let mut first = true;
            for ti in tracks {
                let t = &m.tracks[ti];
                // Steps have a row of their own; a lane of nothing else would say it again.
                let skip = (has_steps && only_steps(m, ti)) as u32;
                for l in skip..t.lanes {
                    let label = if first {
                        thread.label.clone()
                    } else if l == 0 {
                        format!("  {}", if t.group == g::GPU { "work" } else { GROUP_LABEL[t.group as usize] })
                    } else {
                        String::new()
                    };
                    let label = if first && t.group != g::GPU { format!("{label} · {}", GROUP_LABEL[t.group as usize]) } else { label };
                    self.rows.push(RowDef { track: ti, lane: t.lane + l, label, first_of_thread: first, thread: th, gpu: thread.gpu });
                    first = false;
                }
            }
        }
        if let Some(k) = keep {
            self.row = self
                .rows
                .iter()
                .position(|r| (r.track, r.lane) == k)
                .or_else(|| self.rows.iter().position(|r| r.track == k.0))
                .unwrap_or(0);
        }
    }

    fn zoom_to(&mut self, a: i64, b: i64) {
        let pad = ((b - a) / 20).max(50);
        self.view = (a - pad, b + pad);
        self.clamp();
    }

    fn clamp(&mut self) {
        let (mut a, mut b) = self.view;
        let w = (b - a).clamp(200, self.m.span.max(200) * 2);
        let mid = a + (b - a) / 2;
        a = mid - w / 2;
        b = a + w;
        let lo = -self.m.span / 20;
        let hi = self.m.span + self.m.span / 20;
        if a < lo {
            b += lo - a;
            a = lo;
        }
        if b > hi {
            a -= b - hi;
            b = hi;
        }
        self.view = (a, b);
        self.cursor = self.cursor.clamp(a, b);
    }

    fn zoom(&mut self, f: f64, at: i64) {
        let (a, b) = self.view;
        let na = at - ((at - a) as f64 * f) as i64;
        let nb = at + ((b - at) as f64 * f) as i64;
        self.view = (na, nb);
        self.clamp();
    }

    fn pan(&mut self, f: f64) {
        let d = ((self.view.1 - self.view.0) as f64 * f) as i64;
        self.view = (self.view.0 + d, self.view.1 + d);
        self.cursor += d;
        self.clamp();
    }

    fn lane(&self) -> Option<usize> {
        self.rows.get(self.row).map(|r| r.lane as usize)
    }

    /// The event under the cursor on the selected row, or the nearest one.
    fn under(&self) -> Option<usize> {
        self.pick(self.lane()?, self.cursor)
    }

    /// The event at time t on a lane, or the nearest one within a cell.
    fn pick(&self, l: usize, t: i64) -> Option<usize> {
        let m = self.m;
        if let Some(e) = m.event_at(l, t) {
            return Some(e);
        }
        let (lo, hi) = m.lane(l);
        let i = lower_bound(&m.ts, t, lo, hi);
        let cell = (self.view.1 - self.view.0) / self.area.width.max(1) as i64;
        let near = |e: usize| (m.ts[e] - t).abs().min((m.end(e) - t).abs()) <= cell;
        [i.checked_sub(1).filter(|&e| e >= lo), Some(i).filter(|&e| e < hi)].into_iter().flatten().find(|&e| near(e))
    }

    /// The time at a column of the lanes.
    fn time_at_col(&self, x: u16) -> i64 {
        let a = self.area;
        let x = x.clamp(a.x, a.x + a.width.saturating_sub(1)) - a.x;
        self.view.0 + ((self.view.1 - self.view.0) as i128 * x as i128 / a.width.max(1) as i128) as i64
    }

    /// Make the row of event i shown: open Python, or unfold its thread.
    fn show_row_of(&mut self, i: usize) -> Option<usize> {
        let m = self.m;
        let lane = m.lane_of(i) as u32;
        if !self.rows.iter().any(|r| r.lane == lane) {
            let ti = m.tracks.iter().position(|t| t.lo as usize <= i && i < t.hi as usize).unwrap();
            self.python_open |= m.tracks[ti].group == g::PYTHON;
            self.folds.insert(m.tracks[ti].thread, false);
            self.build_rows();
        }
        self.rows.iter().position(|r| r.lane == lane)
    }

    /// Choose event i without zooming: its row, the cursor on it, the view moved to it if it is off screen.
    fn see(&mut self, i: usize) {
        let m = self.m;
        if let Some(r) = self.show_row_of(i) {
            self.row = r;
        }
        self.cursor = m.ts[i] + m.dur[i] / 2;
        self.picked = Some(i);
        let w = self.view.1 - self.view.0;
        if self.cursor < self.view.0 || self.cursor > self.view.1 {
            self.view = (self.cursor - w / 2, self.cursor + w / 2);
            self.clamp();
        }
    }

    fn toggle_fold(&mut self, th: u32) {
        let mine: Vec<&RowDef> = self.rows.iter().filter(|r| r.thread == th).collect();
        let folded = mine.len() == 1 && mine[0].label.ends_with(" (f)");
        self.folds.insert(th, !folded);
        self.build_rows();
    }

    /// History's events: in time order, of the chosen kind, matching the search.
    fn hist_ids(&mut self) -> Ids<'a> {
        let m = self.m;
        let pattern = self.search.as_ref().map_or(String::new(), |r| r.as_str().to_owned());
        if self.hist_kind.is_none() && pattern.is_empty() {
            return Ids::All(&m.by_time);
        }
        if let Some((k, p, ids)) = &self.hist_cache
            && *k == self.hist_kind
            && *p == pattern
        {
            return Ids::Some(ids.clone());
        }
        let hit: Option<Vec<bool>> =
            self.search.as_ref().map(|re| m.names.iter().zip(m.short_names()).map(|(n, s)| re.is_match(n) || re.is_match(s)).collect());
        let ids: Vec<u32> = m
            .by_time
            .iter()
            .copied()
            .filter(|&i| {
                self.hist_kind.is_none_or(|k| m.kind[i as usize] == k) && hit.as_ref().is_none_or(|h| h[m.name[i as usize] as usize])
            })
            .collect();
        let ids = Rc::new(ids);
        self.hist_cache = Some((self.hist_kind, pattern, ids.clone()));
        Ids::Some(ids)
    }

    /// Where the history is: at the chosen event, or else at the cursor.
    fn hist_pos(&self, ids: &[u32]) -> usize {
        let m = self.m;
        let at = self.picked.filter(|&p| self.cursor == m.ts[p] + m.dur[p] / 2).or_else(|| self.under());
        let t = at.map_or(self.cursor, |e| m.ts[e]);
        let lo = ids.partition_point(|&i| m.ts[i as usize] < t);
        if let Some(e) = at {
            for (n, &i) in ids.iter().enumerate().skip(lo) {
                if m.ts[i as usize] > t {
                    break;
                }
                if i as usize == e {
                    return n;
                }
            }
        }
        lo.min(ids.len().saturating_sub(1))
    }

    /// The next kind of event to list in the history, of those in the trace.
    fn next_kind(&mut self) {
        if self.kind_counts.is_empty() {
            self.kind_counts = vec![0; KIND_LABEL.len()];
            for &k in &self.m.kind {
                self.kind_counts[k as usize] += 1;
            }
        }
        let from = self.hist_kind.map_or(0, |k| k as usize + 1);
        self.hist_kind = (from..KIND_LABEL.len()).find(|&k| self.kind_counts[k] > 0).map(|k| k as u8);
        self.hist_last = usize::MAX;
    }

    fn history_key(&mut self, key: KeyEvent) -> bool {
        let page = self.hist_area.height.saturating_sub(4).max(1) as i64;
        let d: i64 = match key.code {
            KeyCode::Up | KeyCode::Char('k') => -1,
            KeyCode::Down | KeyCode::Char('j') => 1,
            KeyCode::PageUp => -page,
            KeyCode::PageDown => page,
            KeyCode::Home => i64::MIN / 2,
            KeyCode::End => i64::MAX / 2,
            KeyCode::Char('t') => {
                self.next_kind();
                return true;
            }
            _ => return false,
        };
        let ids = self.hist_ids();
        let ids = ids.get();
        if ids.is_empty() {
            return true;
        }
        let n = (self.hist_pos(ids) as i64).saturating_add(d).clamp(0, ids.len() as i64 - 1) as usize;
        let e = ids[n] as usize;
        self.see(e);
        true
    }

    /// The menu for event e (if any) on a thread's row, at a place on the screen.
    fn open_menu(&mut self, at: (u16, u16), e: Option<usize>, thread: Option<u32>) {
        let m = self.m;
        let mut items: Vec<(String, Act)> = vec![];
        let title = e.map_or_else(|| "timeline".to_owned(), |e| format!("#{e} {}", m.short(e)));
        if let Some(e) = e {
            items.push(("Zoom to it".into(), Act::Zoom(e)));
            if is_gpu_work(m.kind[e]) || m.kind[e] == k::GPU_ANNOTATION {
                if let Some(l) = m.launch_of(e) {
                    items.push((format!("Go to its launch: {}", m.short(l)), Act::Go(l)));
                }
            } else if let Some(&w) = m.work_of(e).first() {
                items.push((format!("Go to the GPU work it launched ({})", count(m.work_of(e).len() as u64)), Act::Go(w)));
            }
            if let Some(&p) = m.parents(e).last() {
                items.push((format!("Zoom to what it is in: {}", m.short(p)), Act::Zoom(p)));
            }
            items.push((format!("Highlight every {}", m.short(e)), Act::Highlight(format!("^{}$", regex::escape(m.name_of(e))))));
            items.push((format!("Copy: torchcli perf show … {e}"), Act::Copy(format!("torchcli perf show {} {e}", self.path))));
            items.push(("Copy its name".into(), Act::Copy(m.name_of(e).to_owned())));
        }
        if self.search.is_some() {
            items.push(("Clear the highlight".into(), Act::ClearSearch));
        }
        if let Some(th) = thread {
            let folded = self.rows.iter().filter(|r| r.thread == th).count() == 1;
            let label = &m.threads[th as usize].label;
            items.push((format!("{} {label}", if folded { "Unfold" } else { "Fold" }), Act::Fold(th)));
        }
        items.push((format!("{} the Python stack", if self.python_open { "Hide" } else { "Show" }), Act::Python));
        items.push(("Zoom out to the whole trace".into(), Act::All));
        self.menu = Some(Menu { title, items, sel: 0, at, area: Rect::default() });
    }

    fn act(&mut self, a: Act) {
        let m = self.m;
        match a {
            Act::Zoom(e) => self.go(e),
            Act::Go(t) => {
                let w = self.view.1 - self.view.0;
                self.go(t);
                self.view = (m.ts[t] - w / 2, m.ts[t] + w / 2);
                self.clamp();
            }
            Act::Highlight(re) => {
                if let Ok(re) = regex::RegexBuilder::new(&re).case_insensitive(true).build() {
                    self.search = Some(re);
                    self.message = "highlighted · n and N go through them · the history lists only them".into();
                }
            }
            Act::ClearSearch => self.search = None,
            Act::Copy(text) => {
                copy(&text);
                self.message = format!("copied (if the terminal allows OSC 52): {text}");
            }
            Act::Fold(th) => self.toggle_fold(th),
            Act::Python => {
                self.python_open = !self.python_open;
                self.build_rows();
            }
            Act::All => {
                self.view = (0, m.span);
                self.clamp();
            }
        }
    }

    fn table_len(&self) -> usize {
        [self.kernels.len(), self.ops.len(), self.blame.len()][self.tab - TABLES]
    }

    /// The longest event of the chosen table row, on the timeline.
    fn table_go(&mut self) {
        let sel = self.tables[self.tab - TABLES].selected().unwrap_or(0);
        let e = match self.tab {
            2 => self.kernels.get(sel).map(|r| r.longest),
            3 => self.ops.get(sel).map(|r| r.longest),
            _ => self.blame.get(sel).and_then(|b| b.example),
        };
        if let Some(e) = e {
            self.go(e)
        }
    }

    fn mouse(&mut self, me: MouseEvent) {
        let (x, y) = (me.column, me.row);
        let inside = |r: Rect| x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
        self.hover = Some((x, y));
        let left_down = matches!(me.kind, MouseEventKind::Down(MouseButton::Left));
        if let Some(menu) = &mut self.menu {
            let a = menu.area;
            let item = (inside(a) && y > a.y && y + 1 < a.y + a.height).then(|| (y - a.y - 1) as usize).filter(|&i| i < menu.items.len());
            match me.kind {
                MouseEventKind::Moved | MouseEventKind::Drag(_) => {
                    if let Some(i) = item {
                        menu.sel = i;
                    }
                }
                MouseEventKind::Down(_) => {
                    let act = item.filter(|_| left_down).map(|i| menu.items[i].1.clone());
                    self.menu = None;
                    if let Some(a) = act {
                        self.act(a);
                    }
                }
                _ => {}
            }
            return;
        }
        let double = left_down && {
            let d = self.last_click.is_some_and(|(cx, cy, at)| cx == x && cy == y && at.elapsed() < Duration::from_millis(400));
            self.last_click = if d { None } else { Some((x, y, Instant::now())) };
            d
        };
        if left_down && inside(self.tabs_area) {
            let mut pos = self.tabs_area.x;
            for (i, t) in TABS.iter().enumerate() {
                let w = format!("{} {t}", i + 1).chars().count() as u16 + 2;
                if x >= pos && x < pos + w {
                    self.tab = i;
                }
                pos += w + 1;
            }
            return;
        }
        if self.tab >= TABLES {
            let n = self.table_len();
            let st = &mut self.tables[self.tab - TABLES];
            let sel = st.selected().unwrap_or(0);
            match me.kind {
                MouseEventKind::ScrollDown => st.select(Some((sel + 3).min(n.saturating_sub(1)))),
                MouseEventKind::ScrollUp => st.select(Some(sel.saturating_sub(3))),
                MouseEventKind::Down(MouseButton::Left) if inside(self.table_area) && y >= self.table_area.y + 2 => {
                    let i = st.offset() + (y - self.table_area.y - 2) as usize;
                    if i < n {
                        st.select(Some(i));
                        if double {
                            self.table_go();
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        if self.tab == HISTORY && inside(self.hist_area) {
            match me.kind {
                MouseEventKind::ScrollUp => self.hist_scroll = self.hist_scroll.saturating_sub(3),
                MouseEventKind::ScrollDown => self.hist_scroll += 3,
                MouseEventKind::Down(MouseButton::Left) if y >= self.hist_list_y => {
                    let n = self.hist_scroll + (y - self.hist_list_y) as usize;
                    let ids = self.hist_ids();
                    if let Some(&e) = ids.get().get(n) {
                        self.hist_last = n;
                        if double { self.go(e as usize) } else { self.see(e as usize) }
                    }
                }
                MouseEventKind::Down(MouseButton::Right) if y >= self.hist_list_y => {
                    let n = self.hist_scroll + (y - self.hist_list_y) as usize;
                    let ids = self.hist_ids();
                    if let Some(&e) = ids.get().get(n) {
                        self.hist_last = n;
                        self.see(e as usize);
                        let th = self.m.track_of(e as usize).thread;
                        self.open_menu((x, y), Some(e as usize), Some(th));
                    }
                }
                MouseEventKind::Down(MouseButton::Left) if y == self.hist_list_y.saturating_sub(1) => self.next_kind(),
                _ => {}
            }
            return;
        }
        // The overview: the whole trace; click or drag to move the view there.
        if inside(self.over_area) || (self.over_drag && matches!(me.kind, MouseEventKind::Drag(MouseButton::Left))) {
            match me.kind {
                MouseEventKind::Down(MouseButton::Left) | MouseEventKind::Drag(MouseButton::Left) => {
                    self.over_drag = true;
                    let o = self.over_area;
                    let cx = x.clamp(o.x, o.x + o.width.saturating_sub(1)) - o.x;
                    let t = (self.m.span as i128 * (2 * cx as i128 + 1) / (2 * o.width.max(1) as i128)) as i64;
                    let w = self.view.1 - self.view.0;
                    self.view = (t - w / 2, t + w / 2);
                    self.clamp();
                    self.cursor = t.clamp(self.view.0, self.view.1);
                }
                MouseEventKind::Up(_) => self.over_drag = false,
                _ => {}
            }
            return;
        }
        if matches!(me.kind, MouseEventKind::Up(_)) {
            self.over_drag = false;
        }
        let shift = me.modifiers.contains(KeyModifiers::SHIFT);
        let on_lanes = inside(self.area) || inside(self.steps_area);
        let screen_row = |me_y: u16, screen: &[(u16, usize)]| screen.iter().find(|s| s.0 == me_y).map(|s| s.1);
        let t = self.time_at_col(x);
        match me.kind {
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown if inside(self.labels_area) => {
                let down = matches!(me.kind, MouseEventKind::ScrollDown);
                self.row = if down { (self.row + 3).min(self.rows.len().saturating_sub(1)) } else { self.row.saturating_sub(3) };
            }
            MouseEventKind::ScrollUp if on_lanes => {
                if shift {
                    self.pan(-0.15)
                } else {
                    self.zoom(0.8, t)
                }
            }
            MouseEventKind::ScrollDown if on_lanes => {
                if shift {
                    self.pan(0.15)
                } else {
                    self.zoom(1.25, t)
                }
            }
            MouseEventKind::ScrollLeft => self.pan(-0.15),
            MouseEventKind::ScrollRight => self.pan(0.15),
            MouseEventKind::Down(MouseButton::Left) if inside(self.steps_area) => {
                if let Some(s) = self.m.steps().iter().find(|s| s.start <= t && t < s.end) {
                    let (a, b) = (s.start, s.end);
                    self.zoom_to(a, b);
                    self.cursor = a + (b - a) / 2;
                }
            }
            MouseEventKind::Down(MouseButton::Left) if inside(self.area) => {
                self.cursor = t;
                if let Some(k) = screen_row(y, &self.screen) {
                    self.row = k;
                }
                self.drag = Some((x, t, t));
                if double && let Some(e) = self.under() {
                    let (a, b) = (self.m.ts[e], self.m.end(e));
                    self.zoom_to(a, b);
                    self.drag = None;
                }
            }
            MouseEventKind::Down(MouseButton::Left) if inside(self.labels_area) => {
                if let Some(k) = screen_row(y, &self.screen) {
                    self.row = k;
                    if double {
                        let th = self.rows[k].thread;
                        self.toggle_fold(th);
                    }
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(d) = &mut self.drag {
                    d.2 = t;
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some((x0, a, b)) = self.drag.take()
                    && x0.abs_diff(x) >= 2
                {
                    let (lo, hi) = (a.min(b), a.max(b));
                    self.view = (lo, hi);
                    self.clamp();
                    self.cursor = lo + (hi - lo) / 2;
                }
            }
            MouseEventKind::Down(MouseButton::Right) if on_lanes || inside(self.labels_area) => {
                let mut e = None;
                let mut thread = None;
                if inside(self.steps_area) {
                    e = self.m.steps().iter().find(|s| s.start <= t && t < s.end).map(|s| s.i);
                } else if let Some(k) = screen_row(y, &self.screen) {
                    self.row = k;
                    thread = Some(self.rows[k].thread);
                    if inside(self.area) {
                        self.cursor = t;
                        e = self.under();
                    }
                }
                self.open_menu((x, y), e, thread);
            }
            _ => {}
        }
    }

    /// Put the timeline on event i: its row, zoomed so it is a fifth of the view.
    fn go(&mut self, i: usize) {
        let m = self.m;
        if let Some(r) = self.show_row_of(i) {
            self.row = r;
        }
        let d = m.dur[i].max(1000);
        self.view = (m.ts[i] - d * 2, m.end(i) + d * 2);
        self.clamp();
        self.cursor = m.ts[i] + m.dur[i] / 2;
        self.picked = Some(i);
        if self.tab >= TABLES {
            self.tab = TIMELINE;
        }
    }

    fn jump(&mut self, forward: bool) {
        // The next event on this row, or the next match of the search anywhere.
        let m = self.m;
        if let Some(re) = &self.search {
            let hits = |i: usize| re.is_match(m.name_of(i)) || re.is_match(m.short_id(m.name[i]));
            let mut best: Option<usize> = None;
            for r in &self.rows {
                let (lo, hi) = m.lane(r.lane as usize);
                let i = lower_bound(&m.ts, self.cursor + forward as i64, lo, hi);
                let found = if forward { (i..hi).find(|&e| hits(e)) } else { (lo..i).rev().find(|&e| hits(e) && m.ts[e] < self.cursor) };
                if let Some(e) = found
                    && best.is_none_or(|b| if forward { m.ts[e] < m.ts[b] } else { m.ts[e] > m.ts[b] })
                {
                    best = Some(e);
                }
            }
            match best {
                Some(e) => {
                    let keep = self.view.1 - self.view.0;
                    self.go(e);
                    if keep > m.dur[e] * 5 {
                        self.view = (m.ts[e] - keep / 2, m.ts[e] + keep / 2);
                        self.clamp();
                    }
                }
                None => self.message = "no more matches".into(),
            }
            return;
        }
        let Some(l) = self.lane() else { return };
        let (lo, hi) = m.lane(l);
        let i = lower_bound(&m.ts, self.cursor + 1, lo, hi);
        let e = if forward { Some(i).filter(|&e| e < hi) } else { (lo..i).rev().find(|&e| m.end(e) < self.cursor) };
        if let Some(e) = e {
            self.cursor = m.ts[e] + m.dur[e] / 2;
            let w = self.view.1 - self.view.0;
            if self.cursor < self.view.0 || self.cursor > self.view.1 {
                self.view = (self.cursor - w / 2, self.cursor + w / 2);
                self.clamp();
            }
        }
    }

    fn run(&mut self, term: &mut DefaultTerminal) -> Result<()> {
        loop {
            term.draw(|f| self.draw(f))?;
            if !event::poll(Duration::from_millis(250))? {
                continue;
            }
            // Take every event waiting before drawing again: a moving mouse sends many.
            loop {
                match event::read()? {
                    Event::Key(key) if key.kind != KeyEventKind::Release => {
                        self.hover = None;
                        if self.key(key) {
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

    /// True to quit.
    fn key(&mut self, key: KeyEvent) -> bool {
        self.message.clear();
        if let Some(s) = &mut self.typing {
            match key.code {
                KeyCode::Enter => {
                    let q = std::mem::take(s);
                    self.typing = None;
                    if q.is_empty() {
                        self.search = None;
                    } else {
                        match regex::RegexBuilder::new(&q).case_insensitive(true).build() {
                            Ok(re) => {
                                self.search = Some(re);
                                self.jump(true);
                            }
                            Err(_) => self.message = format!("not a regex: {q}"),
                        }
                    }
                }
                KeyCode::Esc => self.typing = None,
                KeyCode::Backspace => {
                    s.pop();
                }
                KeyCode::Char(c) => s.push(c),
                _ => {}
            }
            return false;
        }
        if self.help {
            self.help = false;
            return false;
        }
        if let Some(menu) = &mut self.menu {
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => menu.sel = menu.sel.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => menu.sel = (menu.sel + 1).min(menu.items.len() - 1),
                KeyCode::Enter => {
                    let a = menu.items[menu.sel].1.clone();
                    self.menu = None;
                    self.act(a);
                }
                _ => self.menu = None,
            }
            return false;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return true,
            KeyCode::Char('c') if ctrl => return true,
            KeyCode::Char('?') => self.help = true,
            KeyCode::Tab => self.tab = (self.tab + 1) % TABS.len(),
            KeyCode::BackTab => self.tab = (self.tab + TABS.len() - 1) % TABS.len(),
            KeyCode::Char(c @ '1'..='5') => self.tab = c as usize - '1' as usize,
            _ if self.tab >= TABLES => self.table_key(key),
            _ if self.tab == HISTORY && self.history_key(key) => {}
            _ => self.timeline_key(key),
        }
        false
    }

    fn table_key(&mut self, key: KeyEvent) {
        let n = self.table_len();
        let st = &mut self.tables[self.tab - TABLES];
        let sel = st.selected().unwrap_or(0);
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => st.select(Some((sel + 1).min(n.saturating_sub(1)))),
            KeyCode::Up | KeyCode::Char('k') => st.select(Some(sel.saturating_sub(1))),
            KeyCode::PageDown => st.select(Some((sel + 20).min(n.saturating_sub(1)))),
            KeyCode::PageUp => st.select(Some(sel.saturating_sub(20))),
            KeyCode::Enter => self.table_go(),
            _ => {}
        }
    }

    fn timeline_key(&mut self, key: KeyEvent) {
        let cell = ((self.view.1 - self.view.0) / self.area.width.max(1) as i64).max(1);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        match key.code {
            KeyCode::Left | KeyCode::Char('h') => {
                self.cursor -= cell * if shift { 10 } else { 1 };
                if self.cursor < self.view.0 {
                    self.pan(-0.25)
                }
            }
            KeyCode::Right | KeyCode::Char('l') => {
                self.cursor += cell * if shift { 10 } else { 1 };
                if self.cursor > self.view.1 {
                    self.pan(0.25)
                }
            }
            KeyCode::Char('a') => self.pan(-0.4),
            KeyCode::Char('d') => self.pan(0.4),
            KeyCode::Up | KeyCode::Char('k') => self.row = self.row.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.row = (self.row + 1).min(self.rows.len().saturating_sub(1)),
            KeyCode::PageUp => self.row = self.row.saturating_sub(10),
            KeyCode::PageDown => self.row = (self.row + 10).min(self.rows.len().saturating_sub(1)),
            KeyCode::Char('w' | '+' | '=') => self.zoom(0.6, self.cursor),
            KeyCode::Char('s' | '-') => self.zoom(1.6, self.cursor),
            KeyCode::Char('0') => {
                self.view = (0, self.m.span);
                self.clamp();
            }
            KeyCode::Char('z') | KeyCode::Enter => {
                if let Some(e) = self.under() {
                    let (a, b) = (self.m.ts[e], self.m.end(e));
                    self.zoom_to(a, b);
                }
            }
            KeyCode::Char('n') => self.jump(true),
            KeyCode::Char('N') => self.jump(false),
            KeyCode::Char('/') => self.typing = Some(String::new()),
            KeyCode::Char('f') => {
                if let Some(r) = self.rows.get(self.row) {
                    let th = r.thread;
                    self.toggle_fold(th);
                }
            }
            KeyCode::Char('m') => {
                // The right-click menu, from the keyboard: at the cursor.
                let y = self.screen.iter().find(|s| s.1 == self.row).map_or(self.area.y, |s| s.0);
                let w = (self.view.1 - self.view.0).max(1);
                let x = self.area.x + ((self.cursor - self.view.0) as i128 * self.area.width as i128 / w as i128) as u16;
                let (e, th) = (self.under(), self.rows.get(self.row).map(|r| r.thread));
                self.open_menu((x, y), e, th);
            }
            KeyCode::Char('p') => {
                self.python_open = !self.python_open;
                self.build_rows();
            }
            KeyCode::Char(c @ ('[' | ']')) => {
                let steps = self.m.steps();
                let at = self.cursor;
                let s = if c == ']' { steps.iter().find(|s| s.start > at) } else { steps.iter().rev().find(|s| s.end < at) };
                match s.or(if c == ']' { steps.last() } else { steps.first() }) {
                    Some(s) => {
                        let (a, b) = (s.start, s.end);
                        self.zoom_to(a, b);
                        self.cursor = a + (b - a) / 2;
                    }
                    None => self.message = "no ProfilerSteps in this trace".into(),
                }
            }
            KeyCode::Char('g') => {
                // To what launched this, or what it launched.
                let Some(e) = self.under() else { return };
                let m = self.m;
                let to =
                    if is_gpu_work(m.kind[e]) || m.kind[e] == k::GPU_ANNOTATION { m.launch_of(e) } else { m.work_of(e).first().copied() };
                match to {
                    Some(t) => {
                        let w = self.view.1 - self.view.0;
                        self.go(t);
                        self.view = (m.ts[t] - w / 2, m.ts[t] + w / 2);
                        self.clamp();
                    }
                    None => self.message = "no link from this event".into(),
                }
            }
            _ => {}
        }
    }

    fn draw(&mut self, f: &mut Frame) {
        self.frame = f.area();
        self.tip = None;
        let [top, body, foot] = Layout::vertical([Constraint::Length(1), Constraint::Min(5), Constraint::Length(1)]).areas(f.area());
        let titles: Vec<Line> = TABS.iter().enumerate().map(|(i, t)| Line::from(format!("{} {t}", i + 1))).collect();
        let tabs = Tabs::new(titles).select(self.tab).highlight_style(Style::new().bold().reversed()).divider("│");
        let [tl, tr] = Layout::horizontal([Constraint::Min(30), Constraint::Length(60.min(top.width / 2))]).areas(top);
        self.tabs_area = tl;
        f.render_widget(tabs, tl);
        let m = self.m;
        let info = format!("{} · {} · {} events", self.name, time(m.span), count(m.n as u64));
        f.render_widget(Paragraph::new(info).dim().right_aligned(), tr);
        match self.tab {
            TIMELINE | HISTORY => self.draw_timeline(f, body),
            t => self.draw_table(f, body, t),
        }
        let keys = if let Some(s) = &self.typing {
            format!("search (regex): {s}▏  Enter to find · Esc to cancel")
        } else if !self.message.is_empty() {
            self.message.clone()
        } else if self.tab == HISTORY {
            "↑↓ events in time order  t kind  / search  w/s zoom  a/d pan  z zoom to it  g launch/work  m menu  ? help  q quit".into()
        } else if self.tab == TIMELINE {
            "←→ cursor  ↑↓ row  w/s zoom  a/d pan  z zoom  g launch/work  [ ] steps  / search  m menu  p python  f fold  ? help  q quit"
                .into()
        } else {
            "↑↓ select  Enter (or double-click) show on the timeline  Tab next tab  q quit".into()
        };
        f.render_widget(Paragraph::new(keys).dim(), foot);
        if self.help {
            self.draw_help(f, body);
        } else if self.menu.is_some() {
            self.draw_menu(f);
        } else if let Some((x, y, lines)) = self.tip.take() {
            self.draw_tip(f, x, y, lines);
        }
    }

    fn draw_menu(&mut self, f: &mut Frame) {
        let fr = self.frame;
        let Some(menu) = &mut self.menu else { return };
        let w =
            (menu.items.iter().map(|i| i.0.chars().count()).max().unwrap_or(10).max(menu.title.chars().count()) as u16 + 4).min(fr.width);
        let h = (menu.items.len() as u16 + 2).min(fr.height);
        let x = (menu.at.0 + 1).min(fr.width.saturating_sub(w));
        let y = menu.at.1.min(fr.height.saturating_sub(h));
        menu.area = Rect { x, y, width: w, height: h };
        let lines: Vec<Line> = menu
            .items
            .iter()
            .enumerate()
            .map(|(i, (t, _))| {
                let t = format!(" {:<width$}", t, width = w as usize - 3);
                if i == menu.sel { Line::from(t).reversed() } else { Line::from(t) }
            })
            .collect();
        let title = format!(" {} ", crate::cli::ui::cut(&menu.title, w as usize - 4));
        f.render_widget(ratatui::widgets::Clear, menu.area);
        f.render_widget(
            Paragraph::new(lines).block(Block::bordered().title(title).border_style(Style::new().fg(Color::Rgb(150, 150, 180)))),
            menu.area,
        );
    }

    fn draw_tip(&self, f: &mut Frame, hx: u16, hy: u16, lines: Vec<Line<'static>>) {
        let fr = self.frame;
        let w = (lines.iter().map(|l| l.width()).max().unwrap_or(0) as u16 + 4).min(fr.width);
        let h = (lines.len() as u16 + 2).min(fr.height);
        let x = if hx + 2 + w <= fr.width { hx + 2 } else { hx.saturating_sub(w + 1) };
        let y = if hy + 1 + h < fr.height { hy + 1 } else { hy.saturating_sub(h) };
        let r = Rect { x, y, width: w, height: h };
        f.render_widget(ratatui::widgets::Clear, r);
        let block = Block::bordered().border_style(Style::new().fg(Color::Rgb(90, 90, 110))).style(Style::new().bg(Color::Rgb(28, 28, 36)));
        f.render_widget(Paragraph::new(lines).block(block.padding(ratatui::widgets::Padding::horizontal(1))), r);
    }

    /// What a tooltip says about one event.
    fn event_tip(&self, e: usize) -> Vec<Line<'static>> {
        let m = self.m;
        let cut = |s: &str| crate::cli::ui::cut(s, 70);
        let th = &m.threads[m.track_of(e).thread as usize];
        let mut lines = vec![
            Line::from(Span::styled(cut(&m.short(e)), Style::new().bold().fg(kind_color(m.kind[e])))),
            Line::from(format!("{} · {}", KIND_LABEL[m.kind[e] as usize], th.label)).dim(),
            Line::from(format!("{} at {} · self {}", time(m.dur[e]), time(m.ts[e]), time(m.self_time[e]))),
        ];
        if m.short(e) != *m.name_of(e) {
            lines.push(Line::from(cut(m.name_of(e))).dim());
        }
        if is_gpu_work(m.kind[e]) {
            if let Some(l) = m.launch_of(e) {
                lines.push(Line::from(format!("launched {} earlier by {}", time(m.ts[e] - m.ts[l]), m.short(l))));
                let src = m
                    .user_frame(l, false)
                    .map(|f| m.name_of(f).to_owned())
                    .or_else(|| m.forward_of(l).and_then(|fw| m.user_frame(fw, false)).map(|f| format!("{} (backward)", m.name_of(f))));
                if let Some(s) = src {
                    lines.push(Line::from(cut(&format!("from {s}"))).fg(Color::Rgb(38, 166, 154)));
                }
            }
        } else if m.kind[e] != k::MEMORY {
            let work = m.work_of(e);
            if !work.is_empty() {
                let t: i64 = work.iter().map(|&w| m.dur[w]).sum();
                lines.push(Line::from(format!("launched {} GPU events, {}", count(work.len() as u64), time(t))));
            }
            if is_launch(m.kind[e]) && m.is_wait(e) {
                lines.push(Line::from("blocks the CPU until the GPU catches up").fg(Color::Rgb(229, 115, 115)));
            }
        }
        lines.push(Line::from("double-click to zoom · right-click for more").dim());
        lines
    }

    fn draw_history(&mut self, f: &mut Frame, area: Rect) {
        let m = self.m;
        self.hist_area = area;
        let ids = self.hist_ids();
        let ids = ids.get();
        let block = Block::new().borders(Borders::RIGHT).border_style(Style::new().dim());
        let inner = block.inner(area);
        f.render_widget(block, area);
        let buf = f.buffer_mut();
        let what = self.hist_kind.map_or("Every event".to_owned(), |k| KIND_LABEL[k as usize].to_owned());
        let mut head = format!("{what} ▾ (t)");
        if let Some(re) = &self.search {
            head += &format!("  /{}/", re.as_str());
        }
        let n = count(ids.len() as u64);
        let nw = n.chars().count() as u16;
        buf.set_string(inner.x, inner.y, crate::cli::ui::cut(&head, inner.width.saturating_sub(nw + 1) as usize), Style::new().bold());
        buf.set_string(inner.x + inner.width.saturating_sub(nw), inner.y, &n, Style::new().dim());
        let list_y = inner.y + 1;
        self.hist_list_y = list_y;
        let h = inner.height.saturating_sub(1) as usize;
        if ids.is_empty() {
            buf.set_string(inner.x, list_y, "No events match.", Style::new().dim());
            return;
        }
        let pos = self.hist_pos(ids);
        if pos != self.hist_last {
            // The list follows the timeline, as far as it has to.
            if pos < self.hist_scroll || pos >= self.hist_scroll + h {
                self.hist_scroll = pos.saturating_sub(h / 2);
            }
            self.hist_last = pos;
        }
        self.hist_scroll = self.hist_scroll.min(ids.len().saturating_sub(h));
        let chosen = ids[pos] as usize;
        let at = self.picked.filter(|&p| self.cursor == m.ts[p] + m.dur[p] / 2).or_else(|| self.under());
        let hover_row = self.hover.filter(|&(x, y)| x >= inner.x && x < inner.x + inner.width && y >= list_y && y < list_y + h as u16);
        for (r, n) in (self.hist_scroll..ids.len()).take(h).enumerate() {
            let i = ids[n] as usize;
            let y = list_y + r as u16;
            let lit = m.ts[i] >= self.view.0 && m.ts[i] < self.view.1;
            let sel = i == chosen && at == Some(i);
            let style = if sel {
                // Chosen, as on the timeline.
                Style::new().bg(Color::Rgb(236, 236, 236)).fg(Color::Rgb(12, 12, 16)).bold()
            } else if lit {
                Style::new()
            } else {
                Style::new().dim()
            };
            let t = format!("{:>10.3} ms", m.ts[i] as f64 / 1e6);
            let d = if m.dur[i] > 0 { time(m.dur[i]) } else { String::new() };
            let dw = d.chars().count();
            let name_w = (inner.width as usize).saturating_sub(t.len() + 4 + dw);
            buf.set_string(inner.x, y, " ".repeat(inner.width as usize), style);
            buf.set_string(inner.x, y, &t, style);
            buf.set_string(inner.x + t.len() as u16 + 1, y, "■", style.fg(kind_color(m.kind[i])));
            buf.set_string(inner.x + t.len() as u16 + 3, y, crate::cli::ui::cut(&m.short(i), name_w), style);
            buf.set_string(inner.x + inner.width - dw as u16, y, &d, style);
            if hover_row.is_some_and(|(_, hy)| hy == y) {
                let (hx, hy) = hover_row.unwrap();
                self.tip = Some((hx, hy, self.event_tip(i)));
            }
        }
    }

    fn draw_help(&self, f: &mut Frame, area: Rect) {
        let text = vec![
            Line::from("Timeline".bold()),
            Line::from("  ← → (h l)   move the cursor; Shift for 10×; the view follows"),
            Line::from("  ↑ ↓ (k j)   choose a row: a lane of a thread or stream"),
            Line::from("  w s + -     zoom in and out at the cursor (or scroll the mouse)"),
            Line::from("  a d         pan"),
            Line::from("  z Enter     zoom to the event under the cursor"),
            Line::from("  g           go to what launched it (GPU work), or the first work it launched"),
            Line::from("  [ ]         previous and next ProfilerStep"),
            Line::from("  / n N       search names (a regex), next and previous match"),
            Line::from("  p           show or hide the Python stack (with_stack=True)"),
            Line::from("  f           fold the thread to one lane, or unfold it"),
            Line::from("  m           the menu of the event under the cursor (as a right-click)"),
            Line::from("  0           the whole trace"),
            Line::from(""),
            Line::from("Mouse".bold()),
            Line::from("  hover       what is under it · click: cursor and row · double-click: zoom to it"),
            Line::from("  drag        zoom to the stretch dragged over · right-click: a menu"),
            Line::from("  wheel       zoom (Shift: pan) · over the labels: rows · on the strip at the top: go there"),
            Line::from(""),
            Line::from("History (2)".bold()),
            Line::from("  every event in time order, beside the timeline; ↑ ↓ go through them, t picks a kind,"),
            Line::from("  / lists only what matches. Lit rows are in view."),
            Line::from(""),
            Line::from("Tables".bold()),
            Line::from("  1-5 Tab     switch; ↑ ↓ choose a row; Enter shows its longest event on the timeline"),
            Line::from(""),
            Line::from("Colour is the kind of work: kernels green, copies yellow, ops blue, CUDA calls slate,".dim()),
            Line::from("Python teal, ranges purple, syncs red. Shading in a cell is how full it is.".dim()),
        ];
        let w = 96.min(area.width);
        let h = (text.len() as u16 + 2).min(area.height);
        let r = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h };
        f.render_widget(ratatui::widgets::Clear, r);
        f.render_widget(Paragraph::new(text).block(Block::bordered().title(" keys ")), r);
    }

    fn draw_timeline(&mut self, f: &mut Frame, area: Rect) {
        let area = if self.tab == HISTORY {
            let hw = (area.width / 3).clamp(36, 60);
            let [h, rest] = Layout::horizontal([Constraint::Length(hw), Constraint::Min(20)]).areas(area);
            self.draw_history(f, h);
            rest
        } else {
            self.hist_area = Rect::default();
            area
        };
        let m = self.m;
        let detail_h = 9.min(area.height / 3);
        let has_steps = !m.steps().is_empty();
        let [over, ruler, steps_row, lanes_area, detail] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(has_steps as u16),
            Constraint::Min(3),
            Constraint::Length(detail_h),
        ])
        .areas(area);
        let [over_label, over] = Layout::horizontal([Constraint::Length(LABEL_W), Constraint::Min(10)]).areas(over);
        let [_, ruler] = Layout::horizontal([Constraint::Length(LABEL_W), Constraint::Min(10)]).areas(ruler);
        let [steps_label, steps_row] = Layout::horizontal([Constraint::Length(LABEL_W), Constraint::Min(10)]).areas(steps_row);
        let [labels, lanes] = Layout::horizontal([Constraint::Length(LABEL_W), Constraint::Min(10)]).areas(lanes_area);
        self.area = lanes;
        self.labels_area = labels;
        self.over_area = over;
        self.steps_area = steps_row;
        let (a, b) = self.view;
        let w = lanes.width.max(1) as i64;
        let span = (b - a).max(1);
        let col = |t: i64| ((t - a) as i128 * w as i128 / span as i128) as i64;
        let time_at = |x: i64| a + (span as i128 * x as i128 / w as i128) as i64;

        // The whole trace in one line: how busy the GPUs were, and where the view is.
        if self.overview.0 != over.width {
            let devs = m.devices();
            let ow = over.width.max(1) as i64;
            let bins = (0..ow)
                .map(|x| {
                    let (t0, t1) = (m.span * x / ow, (m.span * (x + 1) / ow).max(m.span * x / ow + 1));
                    if devs.is_empty() {
                        0.0
                    } else {
                        devs.iter().map(|d| d.busy_in(t0, t1)).sum::<i64>() as f64 / ((t1 - t0) as f64 * devs.len() as f64)
                    }
                })
                .collect();
            self.overview = (over.width, bins);
        }
        let buf = f.buffer_mut();
        let has_gpu = !m.devices().is_empty();
        buf.set_string(over_label.x, over_label.y, if has_gpu { "GPU busy, whole trace" } else { "whole trace" }, Style::new().dim());
        {
            let ow = over.width.max(1) as i64;
            const BARS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
            for x in 0..over.width {
                let (t0, t1) = (m.span * x as i64 / ow, m.span * (x as i64 + 1) / ow);
                let seen = t1 > a && t0 < b;
                let fill = self.overview.1.get(x as usize).copied().unwrap_or(0.0);
                let ch = if has_gpu { BARS[(fill.clamp(0.0, 1.0) * 8.0).round() as usize] } else { '─' };
                let ch = if ch == ' ' { '▁' } else { ch };
                let fg = if !has_gpu || fill == 0.0 { Color::Rgb(70, 70, 80) } else { kind_color(k::KERNEL) };
                let bg = if seen { Color::Rgb(58, 58, 84) } else { Color::Reset };
                if let Some(c) = buf.cell_mut((over.x + x, over.y)) {
                    c.set_char(ch).set_fg(fg).set_bg(bg);
                }
            }
        }

        // ProfilerSteps, a row of their own, as in perfview.
        if has_steps {
            buf.set_string(steps_label.x, steps_label.y, "steps", Style::new().dim());
            for (n, st) in m.steps().iter().enumerate().filter(|(_, st)| st.end > a && st.start < b) {
                let (x0, x1) = (col(st.start).max(0), col(st.end).min(w));
                let x1 = x1.max(x0 + 1);
                let bg = if n % 2 == 0 { kind_color(k::ANNOTATION) } else { shade(kind_color(k::ANNOTATION), 0.8) };
                let text: Vec<char> = format!("▏#{} {}", st.step, time(st.end - st.start)).chars().collect();
                for x in x0..x1 {
                    let ch = text.get((x - x0) as usize).copied().unwrap_or(' ');
                    let ch = if x1 - x0 < 3 { ' ' } else { ch };
                    if let Some(c) = buf.cell_mut(((steps_row.x as i64 + x) as u16, steps_row.y)) {
                        c.set_char(ch).set_fg(Color::Rgb(15, 15, 20)).set_bg(bg);
                    }
                }
            }
        }

        // The ruler.
        let step = nice(span / (w / 14).max(1));
        let mut t = (a.div_euclid(step) + 1) * step;
        while t < b {
            let x = col(t);
            let s = format!("│{}", tick(t, step, b.abs().max(a.abs())));
            for (k, ch) in s.chars().enumerate() {
                let xx = ruler.x as i64 + x + k as i64;
                if xx < (ruler.x + ruler.width) as i64
                    && let Some(c) = buf.cell_mut((xx as u16, ruler.y))
                {
                    c.set_char(ch).set_style(Style::new().dim());
                }
            }
            t += step;
        }

        // The CPU on top, the GPU below it, as perfview draws them. The GPU keeps its
        // place at the bottom of the pane; the CPU's rows scroll above it.
        let h = lanes.height as usize;
        let split = self.rows.iter().position(|r| r.gpu).unwrap_or(self.rows.len());
        let (n_cpu, n_gpu) = (split, self.rows.len() - split);
        let gpu_h = if n_cpu == 0 {
            h
        } else if n_gpu == 0 {
            0
        } else {
            n_gpu.min(h.saturating_sub(1) / 2).max(n_gpu.min(h.saturating_sub(1).saturating_sub(n_cpu)))
        };
        let cpu_h = if n_gpu == 0 { h } else { h.saturating_sub(gpu_h + (n_cpu > 0) as usize) };
        let keep_in = |scroll: &mut usize, row: usize, first: usize, len: usize, h: usize| {
            let r = row.clamp(first, first + len.saturating_sub(1)) - first;
            if r < *scroll {
                *scroll = r;
            }
            if h > 0 && r >= *scroll + h {
                *scroll = r + 1 - h;
            }
            *scroll = (*scroll).min(len.saturating_sub(h));
        };
        keep_in(&mut self.scroll, if self.row < split { self.row } else { 0 }, 0, n_cpu, cpu_h);
        keep_in(&mut self.gpu_scroll, if self.row >= split { self.row } else { split }, split, n_gpu, gpu_h);
        let mut screen: Vec<(u16, usize)> = vec![];
        for (i, k) in (self.scroll..n_cpu).take(cpu_h).enumerate() {
            screen.push((lanes.y + i as u16, k));
        }
        let gpu_top = lanes.y + (h - gpu_h) as u16;
        for (i, k) in (split + self.gpu_scroll..self.rows.len()).take(gpu_h).enumerate() {
            screen.push((gpu_top + i as u16, k));
        }
        if n_cpu > 0 && n_gpu > 0 {
            // A heavier line where the GPU begins.
            let y = gpu_top - 1;
            let hidden_cpu = n_cpu.saturating_sub(self.scroll + cpu_h);
            let hidden_gpu = n_gpu.saturating_sub(self.gpu_scroll + gpu_h);
            let width = (labels.width + lanes.width) as usize;
            buf.set_string(labels.x, y, "━".repeat(width), Style::new().fg(Color::Rgb(110, 110, 130)));
            let mut tag = "━━ GPU ".to_owned();
            if hidden_gpu > 0 {
                tag += &format!("· {hidden_gpu} more rows below ");
            }
            buf.set_string(labels.x, y, &tag, Style::new().fg(Color::Rgb(170, 170, 190)).bold());
            if hidden_cpu > 0 {
                let note = format!(" ▲ {hidden_cpu} more CPU rows: ↓ to scroll ━━");
                let x = labels.x + width.saturating_sub(note.chars().count()) as u16;
                buf.set_string(x, y, &note, Style::new().fg(Color::Rgb(140, 140, 160)));
            }
        }
        self.screen = screen.clone();
        let cursor_x = col(self.cursor);
        for (y, k) in screen {
            let r = &self.rows[k];
            let chosen = k == self.row;
            let label_style = if chosen {
                Style::new().reversed()
            } else if r.first_of_thread {
                Style::new().bold()
            } else {
                Style::new().dim()
            };
            let label = crate::cli::ui::cut(&r.label, LABEL_W as usize - 1);
            buf.set_string(labels.x, y, format!("{label:<width$}", width = LABEL_W as usize - 1), label_style);
            if r.first_of_thread && k > 0 && k != split {
                // A faint rule between threads.
                for x in 0..lanes.width {
                    if let Some(c) = buf.cell_mut((lanes.x + x, y)) {
                        c.set_style(Style::new().underlined());
                    }
                }
            }
            let (lo, hi) = m.lane(r.lane as usize);
            let row_bg = if chosen { Color::Rgb(40, 40, 52) } else { Color::Reset };
            let mut x = 0i64;
            while x < w {
                let (ca, cb) = (time_at(x), time_at(x + 1).max(time_at(x) + 1));
                // What is in this cell: one event covering it, or many small ones.
                let i0 = lower_bound(&m.ts, ca, lo, hi);
                let i1 = lower_bound(&m.ts, cb, lo, hi);
                let prev = (i0 > lo && m.end(i0 - 1) > ca).then(|| i0 - 1);
                let mut busy = 0i64;
                if let Some(p) = prev {
                    busy += m.end(p).min(cb) - ca;
                }
                if i1 > i0 {
                    busy += m.cum[i1] - m.cum[i0] - (m.end(i1 - 1) - cb).max(0);
                }
                let rep = prev.filter(|&p| m.end(p) >= cb).or(if i1 > i0 { Some(i0) } else { prev });
                let style_cell = |c: &mut ratatui::buffer::Cell, ch: char, fg: Color, bg: Color| {
                    c.set_char(ch).set_fg(fg).set_bg(bg);
                };
                let Some(e) = rep else {
                    if let Some(c) = buf.cell_mut(((lanes.x as i64 + x) as u16, y)) {
                        style_cell(c, ' ', Color::Reset, row_bg);
                    }
                    x += 1;
                    continue;
                };
                let hit = self.search.as_ref().is_some_and(|re| re.is_match(m.name_of(e)) || re.is_match(m.short_id(m.name[e])));
                let base = if hit { Color::Rgb(255, 120, 60) } else { kind_color(m.kind[e]) };
                if m.ts[e] <= ca && m.end(e) >= cb {
                    // A box: as many cells as the event covers, its name inside.
                    let run_end = col(m.end(e)).min(w).max(x + 1);
                    let start = x;
                    let bg = if e % 2 == 0 { base } else { shade(base, 0.82) };
                    let name = m.short(e);
                    let text: Vec<char> = if run_end - start >= 3 { name.chars().collect() } else { vec![] };
                    while x < run_end {
                        let k = (x - start) as usize;
                        let ch = if m.ts[e] >= ca && k == 0 && run_end - start > 1 {
                            '▏'
                        } else {
                            text.get(k.wrapping_sub(1)).copied().unwrap_or(' ')
                        };
                        let ch = if k == 0 && run_end - start >= 3 { '▏' } else { ch };
                        if let Some(c) = buf.cell_mut(((lanes.x as i64 + x) as u16, y)) {
                            style_cell(c, ch, Color::Rgb(15, 15, 20), bg);
                        }
                        x += 1;
                    }
                } else {
                    let fill = busy as f64 / (cb - ca) as f64;
                    let ch = if fill > 0.8 {
                        '█'
                    } else if fill > 0.5 {
                        '▓'
                    } else if fill > 0.2 {
                        '▒'
                    } else {
                        '░'
                    };
                    if let Some(c) = buf.cell_mut(((lanes.x as i64 + x) as u16, y)) {
                        style_cell(c, ch, base, row_bg);
                    }
                    x += 1;
                }
            }
        }
        // The chosen event stands out, as perfview outlines it, and what it is linked to
        // is lit: what launched it or what it launched, and its forward or backward half.
        const CHOSEN: Color = Color::Rgb(236, 236, 236);
        const LINKED: Color = Color::Rgb(150, 150, 165);
        if let Some(e) = self.under() {
            let mut marks: Vec<(usize, Color)> = vec![];
            if is_gpu_work(m.kind[e]) || m.kind[e] == k::GPU_ANNOTATION {
                marks.extend(m.launch_of(e).map(|l| (l, LINKED)));
            } else {
                marks.extend(m.work_of(e).into_iter().filter(|&x| m.end(x) >= a && m.ts[x] <= b).map(|x| (x, LINKED)));
            }
            marks.extend(m.partner_of(e).map(|p| (p, LINKED)));
            marks.push((e, CHOSEN));
            for (x, color) in marks {
                if m.end(x) < a || m.ts[x] > b {
                    continue;
                }
                let lane = m.lane_of(x) as u32;
                let Some(&(y, _)) = self.screen.iter().find(|s| self.rows[s.1].lane == lane) else { continue };
                let c0 = col(m.ts[x]).clamp(0, w - 1);
                let c1 = col(m.end(x) - 1).clamp(c0, w - 1);
                for cx in c0..=c1 {
                    if let Some(c) = buf.cell_mut((lanes.x + cx as u16, y)) {
                        c.set_bg(color).set_fg(Color::Rgb(12, 12, 16));
                        if color == CHOSEN {
                            c.modifier.insert(Modifier::BOLD);
                        }
                    }
                }
            }
        }
        // A stretch being dragged over: its edges, and how long it is.
        if let Some((x0, d0, d1)) = self.drag
            && self.hover.is_some_and(|(hx, _)| hx.abs_diff(x0) >= 2)
        {
            let (lo, hi) = (d0.min(d1), d0.max(d1));
            let (c0, c1) = (col(lo).clamp(0, w - 1), col(hi).clamp(0, w - 1));
            for x in c0..=c1 {
                let cx = lanes.x + x as u16;
                if let Some(c) = buf.cell_mut((cx, ruler.y)) {
                    c.set_char(' ').set_bg(Color::Rgb(70, 70, 120));
                }
                for y in steps_row.y.min(lanes.y)..lanes.y + lanes.height {
                    if let Some(c) = buf.cell_mut((cx, y)) {
                        if x == c0 || x == c1 {
                            c.set_char('┊').set_fg(Color::Rgb(170, 170, 230));
                        } else if c.bg == Color::Reset {
                            c.set_bg(Color::Rgb(34, 34, 52));
                        }
                    }
                }
            }
            let label = format!(" {} ", time(hi - lo));
            let lx = lanes.x as i64 + (c0 + c1) / 2 - label.chars().count() as i64 / 2;
            let lx = lx.clamp(lanes.x as i64, (lanes.x + lanes.width) as i64 - label.chars().count() as i64).max(0) as u16;
            buf.set_string(lx, ruler.y, &label, Style::new().bold().fg(Color::White).bg(Color::Rgb(70, 70, 120)));
        }
        // The cursor: one line through the steps and every lane, across the gaps between them.
        if (0..w).contains(&cursor_x) {
            let cx = lanes.x + cursor_x as u16;
            let yellow = Color::Rgb(200, 200, 90);
            let from = if has_steps { steps_row.y } else { lanes.y };
            for y in from..lanes.y + lanes.height {
                if let Some(c) = buf.cell_mut((cx, y)) {
                    match c.symbol() {
                        " " => {
                            c.set_char('│').set_fg(yellow);
                        }
                        "━" => {
                            c.set_char('┿').set_fg(yellow);
                        }
                        "┊" => {}
                        _ => {
                            // Over an event the line stays a line: yellow, or dark on the chosen one.
                            let on_light = matches!(c.bg, Color::Rgb(r, _, _) if r > 200);
                            c.set_char('│').set_fg(if on_light { Color::Rgb(120, 100, 0) } else { yellow });
                        }
                    }
                }
            }
            if let Some(c) = buf.cell_mut((cx, ruler.y)) {
                c.set_char('▼').set_fg(yellow);
            }
        }
        self.draw_detail(f, detail);
        if self.drag.is_none() && self.menu.is_none() {
            self.tip = self.tip.take().or_else(|| self.hover_tip(&split));
        }
    }

    /// What the mouse is over on the timeline, for a tooltip.
    fn hover_tip(&self, split: &usize) -> Option<(u16, u16, Vec<Line<'static>>)> {
        let (x, y) = self.hover?;
        let m = self.m;
        let inside = |r: Rect| x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
        let t = self.time_at_col(x);
        if inside(self.over_area) {
            let o = self.over_area;
            let t = m.span * (x - o.x) as i64 / o.width.max(1) as i64;
            let fill = self.overview.1.get((x - o.x) as usize).copied().unwrap_or(0.0);
            let mut lines = vec![Line::from(format!("at {}", time(t)))];
            if !m.devices().is_empty() {
                lines.push(Line::from(format!("GPU busy {} around here", pct(fill))));
            }
            lines.push(Line::from("click or drag to move the view here").dim());
            return Some((x, y, lines));
        }
        if inside(self.steps_area) {
            let st = m.steps().iter().find(|s| s.start <= t && t < s.end)?;
            let mut lines = self.event_tip(st.i);
            lines.pop();
            lines.push(Line::from("click to zoom to the step · right-click for more").dim());
            return Some((x, y, lines));
        }
        let k = self.screen.iter().find(|s| s.0 == y)?.1;
        let r = &self.rows[k];
        if inside(self.labels_area) {
            let th = &m.threads[r.thread as usize];
            let t = &m.tracks[r.track];
            let what = if t.group == g::GPU { "GPU work" } else { GROUP_LABEL[t.group as usize] };
            let shown: Vec<u32> = self.rows.iter().filter(|x| x.track == r.track).map(|x| x.lane).collect();
            let nth = shown.iter().position(|&l| l == r.lane).unwrap_or(0) + 1;
            let side = if k >= *split { "GPU" } else { "CPU" };
            return Some((
                x,
                y,
                vec![
                    Line::from(th.label.clone()).bold(),
                    Line::from(format!("{side} · {what} · lane {nth} of {}", shown.len())).dim(),
                    Line::from("double-click or f folds the thread · right-click for more").dim(),
                ],
            ));
        }
        if !inside(self.area) {
            return None;
        }
        // One event, or a cell of many small ones.
        let l = r.lane as usize;
        let (lo, hi) = m.lane(l);
        let cx = x - self.area.x;
        let (ca, cb) = (self.time_at_col(self.area.x + cx), self.time_at_col(self.area.x + cx + 1).max(t + 1));
        let i0 = lower_bound(&m.ts, ca, lo, hi);
        let i1 = lower_bound(&m.ts, cb, lo, hi);
        let prev = (i0 > lo && m.end(i0 - 1) > ca).then(|| i0 - 1);
        let n = (i1 - i0) + prev.is_some() as usize;
        if let Some(p) = prev.filter(|&p| m.end(p) >= cb) {
            return Some((x, y, self.event_tip(p)));
        }
        match n {
            0 => None,
            1 => Some((x, y, self.event_tip(prev.unwrap_or(i0)))),
            _ => {
                let mut busy = prev.map_or(0, |p| m.end(p).min(cb) - ca);
                busy += m.cum[i1] - m.cum[i0] - (m.end(i1 - 1) - cb).max(0);
                let mut names: Vec<String> = vec![];
                for e in prev.into_iter().chain(i0..i1) {
                    let s = m.short(e);
                    if !names.contains(&s) {
                        names.push(s);
                    }
                    if names.len() > 3 {
                        break;
                    }
                }
                let more = if names.len() > 3 {
                    names.truncate(3);
                    ", …"
                } else {
                    ""
                };
                Some((
                    x,
                    y,
                    vec![
                        Line::from(format!("{} events in this cell", count(n as u64))).bold(),
                        Line::from(format!("busy {} of {}", pct(busy as f64 / (cb - ca) as f64), time(cb - ca))),
                        Line::from(crate::cli::ui::cut(&format!("{}{more}", names.join(", ")), 70)).dim(),
                        Line::from("scroll or drag to zoom in").dim(),
                    ],
                ))
            }
        }
    }

    fn draw_detail(&self, f: &mut Frame, area: Rect) {
        let m = self.m;
        let mut lines: Vec<Line> = vec![];
        let at = format!("cursor {} · view {} wide", time(self.cursor), time(self.view.1 - self.view.0));
        match self.under() {
            None => lines.push(Line::from(format!("nothing here on this row · n jumps to the next event · {at}").dim())),
            Some(e) => {
                let th = &m.threads[m.track_of(e).thread as usize];
                lines.push(Line::from(vec![
                    Span::styled(format!("#{e} "), Style::new().dim()),
                    Span::styled(m.short(e), Style::new().bold().fg(kind_color(m.kind[e]))),
                    Span::styled(format!("  {} · {}", KIND_LABEL[m.kind[e] as usize], th.label), Style::new().dim()),
                ]));
                lines.push(Line::from(format!("{} at {} · self {} · {at}", time(m.dur[e]), time(m.ts[e]), time(m.self_time[e]))));
                if m.short(e) != *m.name_of(e) {
                    lines.push(Line::from(m.name_of(e).to_owned()).dim());
                }
                let chain: Vec<String> = m.parents(e).iter().map(|&p| m.short(p)).collect();
                if !chain.is_empty() {
                    lines.push(Line::from(format!("in {}", chain.join(" › "))));
                }
                if is_gpu_work(m.kind[e]) {
                    if let Some(l) = m.launch_of(e) {
                        let ops: Vec<String> = m.parents(l).iter().filter(|&&p| m.kind[p] == k::OP).map(|&p| m.short(p)).collect();
                        lines.push(Line::from(format!(
                            "launched by #{l} {} {} earlier, in {}",
                            m.short(l),
                            time(m.ts[e] - m.ts[l]),
                            ops.join(" › ")
                        )));
                        let src = m.user_frame(l, false).map(|f| m.name_of(f).to_owned()).or_else(|| {
                            m.forward_of(l).and_then(|fw| m.user_frame(fw, false)).map(|f| format!("{} (backward)", m.name_of(f)))
                        });
                        if let Some(s) = src {
                            lines.push(Line::from(format!("from {s}")).fg(Color::Rgb(38, 166, 154)));
                        }
                    }
                } else if m.kind[e] != k::MEMORY {
                    let work = m.work_of(e);
                    if !work.is_empty() {
                        let t: i64 = work.iter().map(|&w| m.dur[w]).sum();
                        lines.push(Line::from(format!(
                            "launched {} GPU events, {} of GPU time (g goes to the first)",
                            count(work.len() as u64),
                            time(t)
                        )));
                    }
                    if is_launch(m.kind[e]) && m.is_wait(e) {
                        lines.push(Line::from("blocks the CPU until the GPU catches up").fg(Color::Rgb(229, 115, 115)));
                    }
                    if let Some(f) = m.user_frame(e, false) {
                        lines.push(Line::from(format!("from {}", m.name_of(f))).fg(Color::Rgb(38, 166, 154)));
                    }
                }
            }
        }
        let p = Paragraph::new(lines).wrap(Wrap { trim: true }).block(Block::new().borders(Borders::TOP).border_style(Style::new().dim()));
        f.render_widget(p, area);
    }

    fn draw_table(&mut self, f: &mut Frame, area: Rect, tab: usize) {
        let m = self.m;
        self.table_area = area;
        let total: i64 = self.kernels.iter().map(|r| r.total).sum::<i64>().max(1);
        let (head, rows, widths): (Vec<&str>, Vec<TRow>, Vec<Constraint>) = match tab {
            2 => (
                vec!["time", "share", "calls", "avg", "max", "name"],
                self.kernels
                    .iter()
                    .map(|r| {
                        TRow::new(vec![
                            TCell::from(time(r.total)).green(),
                            TCell::from(pct(r.total as f64 / total as f64)),
                            TCell::from(count(r.count)),
                            TCell::from(time(r.total / r.count.max(1) as i64)),
                            TCell::from(time(r.max)),
                            TCell::from(m.short_id(r.id).to_owned()),
                        ])
                    })
                    .collect(),
                vec![
                    Constraint::Length(9),
                    Constraint::Length(6),
                    Constraint::Length(7),
                    Constraint::Length(9),
                    Constraint::Length(9),
                    Constraint::Min(20),
                ],
            ),
            3 => (
                vec!["self", "total", "calls", "GPU", "name"],
                self.ops
                    .iter()
                    .map(|r| {
                        TRow::new(vec![
                            TCell::from(time(r.self_time)).blue(),
                            TCell::from(time(r.total)),
                            TCell::from(count(r.count)),
                            TCell::from(time(r.gpu)),
                            TCell::from(m.names[r.id as usize].clone()),
                        ])
                    })
                    .collect(),
                vec![Constraint::Length(9), Constraint::Length(9), Constraint::Length(7), Constraint::Length(9), Constraint::Min(20)],
            ),
            _ => (
                vec!["GPU time", "share", "kernels", "from", "mostly"],
                self.blame
                    .iter()
                    .map(|b| {
                        TRow::new(vec![
                            TCell::from(time(b.gpu)).green(),
                            TCell::from(pct(b.gpu as f64 / total as f64)),
                            TCell::from(count(b.count)),
                            TCell::from(b.key.clone()).cyan(),
                            TCell::from(b.kernels.first().map_or(String::new(), |(id, _, _)| m.short_id(*id).to_owned())).dim(),
                        ])
                    })
                    .collect(),
                vec![Constraint::Length(9), Constraint::Length(6), Constraint::Length(8), Constraint::Percentage(45), Constraint::Min(20)],
            ),
        };
        let title = match tab {
            2 => " GPU kernels, copies and memsets by total time ",
            3 => " CPU ops by self time ",
            _ => " GPU time by what asked for it ",
        };
        let t = Table::new(rows, widths)
            .header(TRow::new(head).style(Style::new().dim()))
            .row_highlight_style(Style::new().reversed())
            .block(Block::bordered().title(title).border_style(Style::new().dim()));
        f.render_stateful_widget(t, area, &mut self.tables[tab - TABLES]);
        // The whole name of the row under the mouse: the table cuts long ones.
        if let Some((x, y)) = self.hover
            && y >= area.y + 2
            && y + 1 < area.y + area.height
            && x > area.x
            && x + 1 < area.x + area.width
        {
            let i = self.tables[tab - TABLES].offset() + (y - area.y - 2) as usize;
            let lines: Option<Vec<Line<'static>>> = match tab {
                2 => self.kernels.get(i).map(|r| vec![Line::from(crate::cli::ui::cut(&m.names[r.id as usize], 90)).bold()]),
                3 => self.ops.get(i).map(|r| vec![Line::from(crate::cli::ui::cut(&m.names[r.id as usize], 90)).bold()]),
                _ => self.blame.get(i).map(|b| {
                    let mut l = vec![Line::from(b.key.clone()).bold()];
                    for (id, t, n) in b.kernels.iter().take(5) {
                        l.push(Line::from(format!("{:>9}  {:>6}×  {}", time(*t), count(*n), crate::cli::ui::cut(m.short_id(*id), 60))));
                    }
                    l
                }),
            };
            if let Some(mut lines) = lines {
                lines.push(Line::from("double-click or Enter: its longest event on the timeline").dim());
                self.tip = Some((x, y, lines));
            }
        }
    }
}

/// A round step near `x` ns: 1, 2 or 5 times a power of ten.
/// Put text on the terminal's clipboard (OSC 52), where the terminal allows it.
fn copy(text: &str) {
    use std::io::Write;
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in text.as_bytes().chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            out.push(if k <= c.len() { B64[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
        }
    }
    let mut o = std::io::stdout();
    let _ = write!(o, "\x1b]52;c;{out}\x07");
    let _ = o.flush();
}

fn nice(x: i64) -> i64 {
    let x = x.max(1);
    let p = 10i64.pow((x as f64).log10().floor() as u32);
    [1, 2, 5, 10].iter().map(|m| m * p).find(|&s| s >= x).unwrap_or(10 * p)
}

fn tick(t: i64, step: i64, far: i64) -> String {
    // The unit suits the size of the times, the decimals the step between ticks.
    let (div, unit) = if far >= 10_000_000_000 {
        (1e9, "s")
    } else if far >= 1_000_000 {
        (1e6, "ms")
    } else if far >= 1000 {
        (1e3, "µs")
    } else {
        (1.0, "ns")
    };
    let decimals = (div / step.max(1) as f64).log10().ceil().max(0.0) as usize;
    format!("{:.*}{unit}", decimals, t as f64 / div)
}
