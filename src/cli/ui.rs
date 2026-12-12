//! Text for a terminal, or for a program reading it. On a terminal: colour,
//! bars, and names cut to fit. Piped: none of that, every name whole, so an
//! agent or a grep sees all of it and no escape codes.

use std::fmt::Write as _;
use std::io::IsTerminal;

#[derive(Clone, Copy, PartialEq, Eq, Debug, clap::ValueEnum)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

#[derive(Clone, Copy)]
pub struct Ui {
    pub color: bool,
    pub tty: bool,
    pub width: usize,
}

pub const BOLD: &str = "1";
pub const DIM: &str = "2";
pub const RED: &str = "31";
pub const GREEN: &str = "32";
pub const YELLOW: &str = "33";
pub const BLUE: &str = "34";
pub const MAGENTA: &str = "35";
pub const CYAN: &str = "36";

impl Ui {
    pub fn new(choice: ColorChoice) -> Ui {
        let tty = std::io::stdout().is_terminal();
        let color = match choice {
            ColorChoice::Always => true,
            ColorChoice::Never => false,
            ColorChoice::Auto => {
                tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty()) && std::env::var("TERM").map_or(true, |t| t != "dumb")
            }
        };
        let width = if tty { terminal_size::terminal_size().map_or(120, |(w, _)| w.0 as usize) } else { usize::MAX };
        Ui { color, tty, width }
    }

    pub fn paint(&self, code: &str, s: &str) -> String {
        if self.color && !code.is_empty() && !s.is_empty() { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_owned() }
    }
    pub fn bold(&self, s: &str) -> String {
        self.paint(BOLD, s)
    }
    pub fn dim(&self, s: &str) -> String {
        self.paint(DIM, s)
    }

    /// A section heading: "── Pools ─────── 3 pools".
    pub fn heading(&self, title: &str, note: &str) -> String {
        if !self.tty {
            return if note.is_empty() { format!("## {title}") } else { format!("## {title} ({note})") };
        }
        let used = title.chars().count() + note.chars().count() + 6;
        let rule = "─".repeat(self.width.min(100).saturating_sub(used).max(2));
        format!("{} {} {} {}", self.dim("──"), self.paint("1;36", title), self.dim(&rule), self.dim(note))
    }

    /// Text indented, and on a terminal broken between words to fit; piped, one line.
    pub fn wrap(&self, text: &str, indent: usize) -> String {
        let pad = " ".repeat(indent);
        if !self.tty {
            return format!("{pad}{text}");
        }
        let room = self.width.saturating_sub(indent + 1).max(20);
        let mut out = String::new();
        let mut line = String::new();
        for word in text.split(' ') {
            if !line.is_empty() && line.chars().count() + 1 + word.chars().count() > room {
                out.push_str(&pad);
                out.push_str(&line);
                out.push('\n');
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        out.push_str(&pad);
        out.push_str(&line);
        out
    }

    /// A bar for a share of 0..1, `w` cells wide; empty when piped.
    pub fn bar(&self, share: f64, w: usize, code: &str) -> String {
        if !self.tty {
            return String::new();
        }
        const PARTS: [&str; 8] = ["", "▏", "▎", "▍", "▌", "▋", "▊", "▉"];
        let eighths = (share.clamp(0.0, 1.0) * (w * 8) as f64).round() as usize;
        let mut s = "█".repeat(eighths / 8);
        s.push_str(PARTS[eighths % 8]);
        let filled = s.chars().count();
        let rest = " ".repeat(w.saturating_sub(filled));
        format!("{}{}", self.paint(code, &s), self.paint("2", &rest.replace(' ', "·")))
    }
}

pub fn width(s: &str) -> usize {
    // Escape codes take no room.
    let mut n = 0;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            esc = c != 'm';
        } else if c == '\x1b' {
            esc = true;
        } else {
            n += 1;
        }
    }
    n
}

pub fn cut(s: &str, w: usize) -> String {
    if width(s) <= w {
        return s.to_owned();
    }
    if w == 0 {
        return String::new();
    }
    // Keep escape codes whole, and close any colour left open.
    let mut out = String::new();
    let (mut n, mut esc, mut painted) = (0, false, false);
    for c in s.chars() {
        if esc {
            out.push(c);
            esc = c != 'm';
            continue;
        }
        if c == '\x1b' {
            out.push(c);
            esc = true;
            painted = true;
            continue;
        }
        if n == w - 1 {
            break;
        }
        out.push(c);
        n += 1;
    }
    out.push('…');
    if painted {
        out.push_str("\x1b[0m");
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
}

pub struct Col {
    pub head: &'static str,
    pub align: Align,
}

pub const fn left(head: &'static str) -> Col {
    Col { head, align: Align::Left }
}
pub const fn right(head: &'static str) -> Col {
    Col { head, align: Align::Right }
}

/// A cell: its text, and the colour to paint it.
pub struct Cell(pub String, pub &'static str);

impl From<String> for Cell {
    fn from(s: String) -> Self {
        Cell(s, "")
    }
}
impl From<&str> for Cell {
    fn from(s: &str) -> Self {
        Cell(s.to_owned(), "")
    }
}

pub struct Table {
    pub cols: Vec<Col>,
    pub rows: Vec<Vec<Cell>>,
}

impl Table {
    pub fn new(cols: Vec<Col>) -> Self {
        Table { cols, rows: vec![] }
    }
    pub fn row(&mut self, cells: Vec<Cell>) {
        self.rows.push(cells)
    }

    /// The last column takes what room is left, and is cut to it on a terminal.
    pub fn render(&self, ui: &Ui, indent: usize) -> String {
        let n = self.cols.len();
        let mut w: Vec<usize> = self.cols.iter().map(|c| c.head.chars().count()).collect();
        for r in &self.rows {
            for (i, c) in r.iter().enumerate().take(n) {
                w[i] = w[i].max(width(&c.0));
            }
        }
        let fixed: usize = w[..n - 1].iter().sum::<usize>() + 2 * (n - 1) + indent;
        if ui.tty {
            w[n - 1] = w[n - 1].min(ui.width.saturating_sub(fixed + 1).max(12));
        }
        let mut out = String::new();
        let line = |out: &mut String, cells: Vec<(String, &str)>| {
            out.push_str(&" ".repeat(indent));
            for (i, (text, code)) in cells.iter().enumerate() {
                let last = i == n - 1;
                let text = if last && ui.tty { cut(text, w[i]) } else { text.clone() };
                let pad = w[i].saturating_sub(width(&text));
                let painted = ui.paint(code, &text);
                match self.cols[i].align {
                    Align::Right => {
                        out.push_str(&" ".repeat(pad));
                        out.push_str(&painted);
                    }
                    Align::Left => {
                        out.push_str(&painted);
                        if !last {
                            out.push_str(&" ".repeat(pad));
                        }
                    }
                }
                if !last {
                    out.push_str("  ");
                }
            }
            let trimmed = out.trim_end_matches(' ').len();
            out.truncate(trimmed);
            out.push('\n');
        };
        line(&mut out, self.cols.iter().map(|c| (c.head.to_owned(), DIM)).collect());
        for r in &self.rows {
            line(&mut out, r.iter().map(|c| (c.0.clone(), c.1)).collect());
        }
        out
    }
}

/// Lines of "key  value", aligned.
pub fn pairs(ui: &Ui, rows: &[(&str, String)], indent: usize) -> String {
    let w = rows.iter().map(|r| r.0.chars().count()).max().unwrap_or(0);
    let mut out = String::new();
    for (k, v) in rows {
        let _ = writeln!(out, "{}{}{}  {}", " ".repeat(indent), ui.dim(k), " ".repeat(w - k.chars().count()), v);
    }
    out
}

/// A strip of cells, one per stretch of something, each a block character as
/// tall as its value: the shape of a series in one line.
pub fn spark(vals: &[f64], max: f64) -> String {
    const LEVELS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    vals.iter().map(|&v| if max <= 0.0 { ' ' } else { LEVELS[((v / max).clamp(0.0, 1.0) * 8.0).round() as usize] }).collect()
}

/// Cut to fit on a terminal; whole when piped.
pub fn clip(ui: &Ui, s: &str, w: usize) -> String {
    if ui.tty { cut(s, w) } else { s.to_owned() }
}
