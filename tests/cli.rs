//! What the two halves share: working out which one a file is for, what may be left
//! out of a command line, what a suggested command does in a shell, and every
//! `torchcli perf` command on every trace. (tests/mem_cli.rs does that for `mem`.)

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::Value;

const EXE: &str = env!("CARGO_BIN_EXE_torchcli");

fn fixture(f: &str) -> String {
    format!("{}/tests/fixtures/{f}", env!("CARGO_MANIFEST_DIR"))
}

fn fixtures(dir: &str, keep: impl Fn(&str) -> bool) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(fixture(dir))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| keep(n))
        .map(|n| fixture(&format!("{dir}/{n}")))
        .collect();
    v.sort();
    assert!(v.len() >= 10, "fixtures missing in {dir}");
    v
}

fn traces() -> Vec<String> {
    fixtures("perf", |n| n.ends_with(".gz"))
}

fn snapshots() -> Vec<String> {
    fixtures("mem", |n| n.ends_with(".pickle") && !n.starts_with("types_"))
}

fn run(args: &[&str]) -> (i32, String, String) {
    text(Command::new(EXE).args(args).output().unwrap())
}

fn text(o: Output) -> (i32, String, String) {
    (o.status.code().unwrap_or(-1), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
}

fn ok(args: &[&str]) -> String {
    let (code, out, err) = run(args);
    assert_eq!(code, 0, "{args:?}: {err}");
    assert!(!out.is_empty(), "{args:?}: printed nothing");
    out
}

fn fails(args: &[&str]) -> String {
    let (code, out, err) = run(args);
    assert_eq!(code, 2, "{args:?}: {out}{err}");
    assert!(!err.contains("panicked"), "{args:?}: {err}");
    err
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("torchcli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn the_file_says_which_half_reads_it() {
    for (group, files) in [("perf", traces()), ("mem", snapshots())] {
        for f in &files {
            let want = ok(&[group, "summary", f]);
            assert_eq!(ok(&[f]), want);
            assert_eq!(ok(&["summary", f]), want);
            assert_eq!(ok(&[group, f]), want);
            assert_eq!(ok(&["info", f]), ok(&[group, "info", f]));
        }
    }
    // JSON, which either can be.
    let j = fixture("mem/snapshot_shape.json");
    assert_eq!(ok(&[&j]), ok(&["mem", "summary", &j]));
}

#[test]
fn options_go_anywhere() {
    let f = fixture("perf/sync.json.gz");
    let want = ok(&["perf", "summary", &f, "--top", "2", "--json"]);
    for args in [
        &[&f, "--top", "2", "--json"][..],
        &["--json", &f, "--top", "2"],
        &["--color", "never", "--json", &f, "--top", "2"],
        &["--color", "never", "perf", "--json", &f, "--top=2"],
        &["perf", "--color", "never", "--json", &f, "--top=2"],
    ] {
        assert_eq!(ok(args), want, "{args:?}");
    }
    // A name to look for that is also a file here does not decide it.
    let dir = tmp("grep");
    std::fs::write(dir.join("conv"), "hello").unwrap();
    let o = Command::new(EXE).current_dir(&dir).args(["events", "--grep", "conv", &f]).output().unwrap();
    assert_eq!(text(o).1, ok(&["perf", "events", "--grep", "conv", &f]));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Standard input and a FIFO can be read once, and both telling what is in them and
/// reading them have to.
#[test]
fn streams_are_told_apart_and_then_read_whole() {
    let dir = tmp("stream");
    let info = |s: &str| {
        let mut v: Value = serde_json::from_str(s).unwrap();
        v["file"] = Value::Null; // the one thing that differs
        v
    };
    for (group, f) in [("perf", "perf/starved.json.gz"), ("perf", "perf/cuspy.pftrace.gz"), ("mem", "mem/04-oom.pickle")] {
        let bytes = std::fs::read(fixture(f)).unwrap();
        let whole = info(&ok(&[group, "info", &fixture(f), "--json"]));
        let mut c = Command::new(EXE).args(["info", "-", "--json"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        c.stdin.take().unwrap().write_all(&bytes).unwrap();
        assert!(info(&text(c.wait_with_output().unwrap()).1) == whole, "{f} on standard input");
        #[cfg(unix)]
        {
            let fifo = dir.join(Path::new(f).file_name().unwrap());
            assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
            let c = Command::new(EXE).args(["info", fifo.to_str().unwrap(), "--json"]).stdout(Stdio::piped()).spawn().unwrap();
            std::fs::write(&fifo, &bytes).unwrap();
            assert!(info(&text(c.wait_with_output().unwrap()).1) == whole, "{f} through a FIFO");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn what_cannot_be_read_gets_a_sentence() {
    let dir = tmp("bad");
    let file = |name: &str, bytes: &[u8]| {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_str().unwrap().to_owned()
    };
    let (trace, snap) = (fixture("perf/sync.json.gz"), fixture("mem/04-oom.pickle"));
    for (args, want) in [
        (&["mem", "segments", &trace][..], "read it with `torchcli perf`"),
        (&["mem", &trace], "read it with `torchcli perf`"),
        (&["perf", "kernels", &snap], "read it with `torchcli mem`"),
        (&["perf", "diff", &trace, &snap], "read it with `torchcli mem`"),
        (&[&file("empty", b"")], "the file is empty"),
        (&[&file("a.zip", b"PK\x03\x04....")], "extract the file inside"),
        (&[&file("cut.gz", &[0x1f, 0x8b, 8, 0])], "gzip stream is damaged"),
        (&[&file("cut.zst", &[0x28, 0xb5, 0x2f, 0xfd, 4])], "zstd stream is damaged"),
        (&[&file("hello.json", b"{\"hello\": 1}")], "does not say whether"),
        (&["perf", &file("other.json", b"{\"hello\": 1}")], "not a profiler trace"),
        (&["mem", &file("other.json", b"{\"hello\": 1}")], "not a memory snapshot"),
        (&["missing.json"], "missing.json: no such file"),
        (&["perf", "missing.json"], "missing.json: cannot open it"),
        (&["mem", "info", "missing.pickle"], "missing.pickle: cannot open it"),
        (&["mem", "info", dir.to_str().unwrap()], "a directory"),
        (&["frobnicate"], "neither a command nor a file"),
        (&["events"], "`torchcli perf events` or `torchcli mem events`"),
    ] {
        let err = fails(args);
        assert!(err.contains(want), "{args:?}: {err}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn help_lists_every_command() {
    let top = ok(&["--help"]);
    for c in ["kernels", "gaps", "diff", "segments", "pools", "timeline"] {
        assert!(top.contains(&format!("\n  {c} ")), "{c} is not in --help:\n{top}");
    }
    assert!(!top.contains("dump"));
    assert_eq!(ok(&["kernels", "--help"]), ok(&["perf", "kernels", "--help"]));
    assert_eq!(ok(&["segments", "--help"]), ok(&["mem", "segments", "--help"]));
    ok(&["help", "perf"]);
    ok(&["--version"]);
}

#[test]
fn every_trace_command_on_every_trace() {
    let commands: &[&[&str]] = &[
        &["summary"],
        &["kernels"],
        &["kernels", "--grep", "conv", "--full"],
        &["ops"],
        &["ops", "--by", "python", "--sort", "self"],
        &["blame"],
        &["blame", "--by", "op", "--all-frames"],
        &["gaps"],
        &["steps"],
        &["events", "--longest", "--kind", "gpu"],
        &["show", "0", "1"],
        &["info"],
    ];
    for f in traces() {
        for c in commands {
            let mut args = vec!["perf", c[0], &f];
            args.extend(&c[1..]);
            assert!(!ok(&args).contains('\x1b'), "{args:?}: escape codes when piped");
            args.push("--json");
            serde_json::from_str::<Value>(&ok(&args)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }
    let (a, b) = (fixture("perf/kineto.json.gz"), fixture("perf/compiled.json.gz"));
    ok(&["diff", &a, &b]);
    serde_json::from_str::<Value>(&ok(&["diff", &a, &b, "--json"])).unwrap();
}

/// People and agents paste what "→" says into a shell. It has to run there as it is
/// written, also when the file's name needs quotes.
#[cfg(unix)]
#[test]
fn every_suggested_command_runs_in_a_shell() {
    let dir = tmp("next dir");
    let path = format!("{}:{}", Path::new(EXE).parent().unwrap().display(), std::env::var("PATH").unwrap());
    let mut seen = std::collections::BTreeSet::new();
    let mut try_all = |args: &[&str]| {
        for line in ok(args).lines().filter_map(|l| l.trim().strip_prefix("→ ")) {
            for c in line.split(" · ") {
                assert!(c.starts_with("torchcli perf ") || c.starts_with("torchcli mem "), "{args:?} suggests: {c}");
                let (code, out, err) = text(Command::new("sh").args(["-c", c]).env("PATH", &path).output().unwrap());
                assert!(code == 0 && !out.is_empty(), "{args:?} suggests: {c}\n{err}");
                seen.insert(c.split(' ').skip(1).take(2).collect::<Vec<_>>().join(" "));
            }
        }
    };
    for f in traces().iter().chain(&snapshots()) {
        let to = dir.join(format!("it's {}", Path::new(f).file_name().unwrap().to_str().unwrap()));
        std::fs::copy(f, &to).unwrap();
        let to = to.to_str().unwrap();
        try_all(&[to]);
        if f.contains("04-oom") {
            try_all(&["timeline", to]);
            try_all(&["events", to]);
        }
        let j: Value = serde_json::from_str(&ok(&[to, "--json"])).unwrap();
        let views = j["views"].as_array().map_or(std::slice::from_ref(&j), |v| v);
        for f in views.iter().flat_map(|v| v["findings"].as_array().unwrap()) {
            assert!(f["next"].as_str().unwrap().starts_with("torchcli "), "{f}");
        }
    }
    for want in ["perf gaps", "perf events", "perf show", "perf kernels", "mem history", "mem segments", "mem pools", "mem show"] {
        assert!(seen.contains(want), "nothing suggested `{want}`: {seen:?}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// `| head` closes the pipe early. That ends the program, without a word.
#[cfg(unix)]
#[test]
fn a_reader_that_stops_early_is_not_an_error() {
    for args in [["events", "perf/sync.json.gz"], ["events", "mem/04-oom.pickle"]] {
        let mut c = Command::new(EXE)
            .args([args[0], &fixture(args[1]), "--limit", "100000", "--json"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(c.stdout.take());
        let (_, _, err) = text(c.wait_with_output().unwrap());
        assert_eq!(err, "", "{args:?}");
    }
}
