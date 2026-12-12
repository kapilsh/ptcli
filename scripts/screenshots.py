# /// script
# requires-python = ">=3.10"
# dependencies = ["pyte", "pillow"]
# ///
"""Make the README's pictures: run torchcli on the samples in a pseudo-terminal and
draw what the terminal shows.

    cargo build --release && uv run scripts/screenshots.py

Writes docs/*.png. Needs DejaVu Sans Mono (fonts-dejavu). The files are the
public samples in tests/fixtures, so nothing private is in the pictures.
"""

import os
import pty
import select
import struct
import sys
import termios
import time
import fcntl
from copy import deepcopy

import pyte
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
EXE = os.path.abspath(os.environ.get("TORCHCLI", os.path.join(ROOT, "target", "release", "torchcli")))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
OUT = os.path.join(ROOT, "docs")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

BG, FG = (22, 22, 29), (212, 212, 216)
ANSI = {
    "black": (40, 40, 48), "red": (229, 115, 115), "green": (129, 199, 132), "brown": (230, 180, 40),
    "yellow": (230, 200, 90), "blue": (100, 150, 240), "magenta": (186, 104, 200), "cyan": (38, 166, 154),
    "white": (220, 220, 220),
}


def color(c, default):
    if c == "default":
        return default
    if c in ANSI:
        return ANSI[c]
    if c.startswith("bright"):
        return ANSI.get(c[6:], default)
    try:
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return default


def run(group, argv, steps=(), cols=132, rows=38, settle=1.5):
    """Run torchcli, beside the samples of its group (perf or mem), in a pty of this size, send the steps, return the screen."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(os.path.join(FIXTURES, group))
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("NO_COLOR", None)
        os.execv(EXE, [EXE, *argv])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
    screen = pyte.Screen(cols, rows)
    stream = pyte.ByteStream(screen)

    def pump(t):
        end = time.time() + t
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                try:
                    stream.feed(os.read(fd, 1 << 16))
                except OSError:
                    return

    def mouse(btn, x, y, up=False):
        return f"\x1b[<{btn};{x};{y}{'m' if up else 'M'}".encode()

    pump(settle)
    for step in steps:
        kind, _, arg = step.partition(":")
        a = [int(v) for v in arg.split(",")] if kind in ("move", "click", "right") else None
        if kind == "key":
            os.write(fd, {"Down": b"\x1b[B", "Up": b"\x1b[A", "Right": b"\x1b[C", "Left": b"\x1b[D", "Enter": b"\r"}.get(arg, arg.encode()))
        elif kind == "move":
            os.write(fd, mouse(35, *a))
        elif kind == "click":
            os.write(fd, mouse(0, *a) + mouse(0, *a, up=True))
        elif kind == "right":
            os.write(fd, mouse(2, *a) + mouse(2, *a, up=True))
        pump(0.4)
    shot = deepcopy(screen)  # before q: with a menu open, q only closes it
    try:
        os.write(fd, b"q")
    except OSError:
        pass
    pump(0.3)
    return shot


def draw(screen, path, lines=None, scale=2):
    size = 13 * scale
    font, bold = ImageFont.truetype(FONT, size), ImageFont.truetype(BOLD, size)
    cw, ch = round(font.getlength("M")), round(size * 1.3)
    rows = lines if lines is not None else screen.lines
    pad = 12 * scale
    img = Image.new("RGB", (screen.columns * cw + 2 * pad, rows * ch + 2 * pad), BG)
    d = ImageDraw.Draw(img)
    for y in range(rows):
        line = screen.buffer[y]
        for x in range(screen.columns):
            c = line[x]
            fg, bg = color(c.fg, FG), color(c.bg, BG)
            if c.reverse:
                fg, bg = bg, fg
            x0, y0 = pad + x * cw, pad + y * ch
            if bg != BG:
                d.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=bg)
            t = c.data
            if t in (" ", ""):
                continue
            # Blocks and lines are drawn, not set in type, so they join up.
            eighths = "▁▂▃▄▅▆▇█"
            if t in eighths:
                h = ch * (eighths.index(t) + 1) // 8
                d.rectangle([x0, y0 + ch - h, x0 + cw - 1, y0 + ch - 1], fill=fg)
            elif t in "░▒▓":
                f = {"░": 0.3, "▒": 0.55, "▓": 0.8}[t]
                mix = tuple(round(b + (a - b) * f) for a, b in zip(fg, bg))
                d.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=mix)
            elif t == "▀":
                d.rectangle([x0, y0, x0 + cw - 1, y0 + ch // 2 - 1], fill=fg)
            elif t == "▔":
                d.rectangle([x0, y0, x0 + cw - 1, y0 + max(scale, ch // 8) - 1], fill=fg)
            elif t == "▌":
                d.rectangle([x0, y0, x0 + cw // 2 - 1, y0 + ch - 1], fill=fg)
            elif t == "▏":
                d.rectangle([x0, y0, x0 + max(1, cw // 8) - 1, y0 + ch - 1], fill=fg)
            elif t in "│┊":
                for yy in range(y0, y0 + ch, 1 if t == "│" else 3 * scale):
                    d.line([x0 + cw // 2, yy, x0 + cw // 2, min(yy + (ch if t == "│" else scale), y0 + ch - 1)], fill=fg, width=scale)
            elif t in "─━":
                w = scale * (2 if t == "━" else 1)
                d.rectangle([x0, y0 + ch // 2 - w // 2, x0 + cw - 1, y0 + ch // 2 + (w + 1) // 2 - 1], fill=fg)
            elif t == "┿":
                d.rectangle([x0, y0 + ch // 2 - scale, x0 + cw - 1, y0 + ch // 2 + scale - 1], fill=color(line[x - 1].fg, FG) if x else fg)
                d.line([x0 + cw // 2, y0, x0 + cw // 2, y0 + ch - 1], fill=fg, width=scale)
            else:
                d.text((x0, y0 + (ch - size) // 2 - scale), t, font=bold if c.bold else font, fill=fg)
    img.save(path, optimize=True)
    print(f"{os.path.relpath(path, ROOT)}  {img.width}×{img.height}")


def used(screen):
    """Rows down to the last one with anything on it."""
    n = 0
    for y in range(screen.lines):
        if "".join(c.data for c in screen.buffer[y].values()).strip():
            n = y + 1
    return n


def main():
    os.makedirs(OUT, exist_ok=True)
    s = run("perf", ["sync.json.gz", "--top", "4"], cols=118, rows=60)
    draw(s, os.path.join(OUT, "perf-summary.png"), used(s))
    s = run("perf", ["diff", "kineto.json.gz", "compiled.json.gz", "--top", "5"], cols=118, rows=40)
    draw(s, os.path.join(OUT, "perf-diff.png"), used(s))
    # The timeline: a kernel chosen from the Kernels tab, its launch lit, and a tooltip.
    pick = ["key:3", "key:Enter", "key:s", "key:s", "key:s"]
    s = run("perf", ["tui", "starved.json.gz"], pick + ["move:68,28"])
    draw(s, os.path.join(OUT, "perf-tui-timeline.png"))
    s = run("perf", ["tui", "starved.json.gz"], pick + ["right:68,28"])
    draw(s, os.path.join(OUT, "perf-tui-menu.png"))
    s = run("perf", ["tui", "starved.json.gz"], pick + ["key:2"])
    draw(s, os.path.join(OUT, "perf-tui-history.png"))

    s = run("mem", ["12-cuda-graphs.pickle", "--top", "5"], cols=118, rows=70)
    draw(s, os.path.join(OUT, "mem-summary.png"), used(s))
    s = run("mem", ["timeline", "07-leak.pickle", "--top", "6"], cols=118, rows=40)
    draw(s, os.path.join(OUT, "mem-timeline.png"), used(s))
    s = run("mem", ["history", "04-oom.pickle", "--limit", "5"], cols=118, rows=40)
    draw(s, os.path.join(OUT, "mem-history.png"), used(s))
    # The timeline in the TUI: the leak's staircase, one band under the pointer.
    s = run("mem", ["tui", "07-leak.pickle"], ["key:2", "move:70,30"], cols=140, rows=44)
    draw(s, os.path.join(OUT, "mem-tui-timeline.png"))
    s = run("mem", ["tui", "03-fragmented.pickle"], ["key:3", "key:Down", "key:Right"], cols=140, rows=40)
    draw(s, os.path.join(OUT, "mem-tui-segments.png"))
    s = run("mem", ["tui", "04-oom.pickle"], ["key:5"], cols=140, rows=40)
    draw(s, os.path.join(OUT, "mem-tui-history.png"))


if __name__ == "__main__":
    sys.exit(main())
