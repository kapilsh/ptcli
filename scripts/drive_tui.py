# /// script
# requires-python = ">=3.10"
# dependencies = ["pyte"]
# ///
"""Drive `torchcli tui` in a pseudo-terminal, with keys and the mouse, and print the screen.

    uv run scripts/drive_tui.py FILE "move:110,32;show;right:110,32;key:Down;key:Enter;show"

Steps, split by ";": key:K (a character, or Down Up Left Right PageUp PageDown Enter Esc Tab), move:X,Y, click:X,Y,
dbl:X,Y, right:X,Y, drag:X1,Y1,X2,Y2, hold:X1,Y1,X2,Y2 (a drag not let go),
wheel:up|down,X,Y, sleep:SECONDS, colors:Y (background colours along line Y), show.
X and Y count from 1, as terminals send them. The screen is 150 by 42. tmux cannot
send mouse events to a program, which is why this exists.
"""
import os, pty, sys, time, select, fcntl, termios, struct
import pyte

W, H = 150, 42
exe = os.environ.get("TORCHCLI", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "release", "torchcli"))
pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "xterm-256color"
    os.execv(exe, [exe, "tui", sys.argv[1]])
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", H, W, 0, 0))
screen = pyte.Screen(W, H)
stream = pyte.ByteStream(screen)

def pump(t=0.35):
    end = time.time() + t
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                stream.feed(os.read(fd, 1 << 16))
            except OSError:
                return

def send(b):
    os.write(fd, b)
    pump()

def mouse(btn, x, y, up=False):
    return f"\x1b[<{btn};{x};{y}{'m' if up else 'M'}".encode()

pump(1.5)
for step in sys.argv[2].split(";"):
    kind, _, arg = step.partition(":")
    a = [int(v) if v.lstrip('-').isdigit() else v for v in arg.split(",")] if arg else []
    if kind == "key":
        send({"Down": b"\x1b[B", "Up": b"\x1b[A", "Right": b"\x1b[C", "Left": b"\x1b[D", "Enter": b"\r", "Esc": b"\x1b", "Tab": b"\t", "PageDown": b"\x1b[6~", "PageUp": b"\x1b[5~"}.get(arg, arg.encode()))
    elif kind == "move":
        send(mouse(35, *a))
    elif kind == "click":
        send(mouse(0, *a)); send(mouse(0, *a, up=True))
    elif kind == "dbl":
        send(mouse(0, *a) + mouse(0, *a, up=True) + mouse(0, *a) + mouse(0, *a, up=True))
    elif kind == "right":
        send(mouse(2, *a)); send(mouse(2, *a, up=True))
    elif kind == "drag":
        x1, y1, x2, y2 = a
        send(mouse(0, x1, y1))
        for x in range(x1, x2 + 1, max(1, (x2 - x1) // 5)):
            os.write(fd, mouse(32, x, y2))
        send(mouse(32, x2, y2))
        send(mouse(0, x2, y2, up=True))
    elif kind == "hold":  # a drag left held: hold:X1,Y1,X2,Y2
        x1, y1, x2, y2 = a
        send(mouse(0, x1, y1) + mouse(32, x2, y2))
    elif kind == "wheel":
        send(mouse(64 if a[0] == "up" else 65, a[1], a[2]))
    elif kind == "sleep":
        pump(float(arg))
    elif kind == "colors":  # colors:Y: the background colours along line Y, as runs
        row, runs = screen.buffer[a[0] - 1], []
        for x in range(W):
            bg = row[x].bg
            if runs and runs[-1][0] == bg:
                runs[-1][2] += 1
            else:
                runs.append([bg, x + 1, 1])
        print(f"line {a[0]}: " + "  ".join(f"x{x}+{n}:{bg}" for bg, x, n in runs if bg != "default"))
    elif kind == "show":
        print("\n".join(line.rstrip() for line in screen.display))
        print("=" * 60)
os.write(fd, b"q")
pump(0.3)
