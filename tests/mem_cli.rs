//! Every `torchcli mem` command on every fixture, piped and as JSON: it must succeed, print
//! no escape codes when piped, and its JSON must parse and agree with the model
//! (which tests/mem_witness.rs and scripts/mem_parity.py hold to torch and memory viz).
//! Bad input must give a sentence and exit 2, never a panic.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_torchcli"))
}

fn fixture(f: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mem").join(f)
}

fn snapshots() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(fixture(""))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let n = p.file_name().unwrap().to_string_lossy();
            n.ends_with(".pickle") && !n.starts_with("types_")
        })
        .collect();
    v.sort();
    v
}

fn run(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(exe()).arg("mem").args(args).output().unwrap();
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn json(args: &[&str]) -> Value {
    let mut a = args.to_vec();
    a.push("--json");
    let (code, out, err) = run(&a);
    assert_eq!(code, 0, "{args:?}: {err}");
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("{args:?}: not JSON ({e}): {}", &out[..out.len().min(300)]))
}

const COMMANDS: &[&[&str]] = &[
    &["summary"],
    &["allocations"],
    &["allocations", "--stack", "--grep", "py"],
    &["segments", "--blocks"],
    &["segments", "--fragmented", "--sort", "free"],
    &["pools"],
    &["structure"],
    &["info"],
];

const TRACE_COMMANDS: &[&[&str]] = &[
    &["timeline"],
    &["timeline", "--at", "end"],
    &["history"],
    &["history", "--at", "#0", "--blocks"],
    &["events", "--largest"],
    &["events", "--action", "alloc", "--min", "1MiB"],
    &["search", "py"],
];

#[test]
fn every_command_on_every_snapshot() {
    for f in snapshots() {
        let f = f.to_str().unwrap();
        let has_trace = json(&["info", f])["devices"].as_array().unwrap().iter().any(|d| d["events"].as_u64().unwrap() > 0);
        for c in COMMANDS.iter().chain(if has_trace { TRACE_COMMANDS } else { &[] }) {
            let mut args = vec![c[0], f];
            args.extend(&c[1..]);
            let (code, out, err) = run(&args);
            assert_eq!(code, 0, "{args:?}: {err}");
            assert!(!out.contains('\x1b'), "{args:?}: escape codes when piped");
            assert!(!out.is_empty(), "{args:?}: printed nothing");
            json(&args);
        }
    }
}

#[test]
fn a_bare_file_is_the_summary() {
    let f = fixture("02-training-adam.pickle");
    let f = f.to_str().unwrap();
    assert_eq!(run(&[f]).1, run(&["summary", f]).1);
}

#[test]
fn the_summary_json_is_the_model() {
    for f in snapshots() {
        let s = torchcli::mem::load(&f).unwrap();
        let j = json(&["summary", f.to_str().unwrap()]);
        for (d, v) in s.devices.iter().zip(j["views"].as_array().unwrap()) {
            let a = &v["at_snapshot"];
            assert_eq!(a["reserved"], d.stats.reserved, "{}", f.display());
            assert_eq!(a["allocated"], d.stats.active);
            assert_eq!(a["requested"], d.stats.requested);
            assert_eq!(a["largest_free_block"], d.stats.largest_free_block);
            assert_eq!(v["sources"].as_array().unwrap().len(), d.blame.len().min(8));
            if let Some(g) = d.blame.first() {
                assert_eq!(v["sources"][0]["bytes"], g.bytes);
            }
        }
    }
}

#[test]
fn every_device_and_pool_can_be_picked() {
    for f in snapshots() {
        let s = torchcli::mem::load(&f).unwrap();
        let fs = f.to_str().unwrap();
        for d in &s.devices {
            let dev = d.id.to_string();
            let j = json(&["allocations", fs, "--device", &dev]);
            assert_eq!(j["allocated"], d.stats.active);
            for p in &d.pools {
                let key = p.key.to_string();
                let j = json(&["allocations", fs, "--device", &dev, "--pool", &key]);
                assert_eq!(j["allocated"], p.stats.active, "{} pool {key}", f.display());
                if p.timeline.has_trace {
                    json(&["timeline", fs, "--device", &dev, "--pool", &key]);
                    json(&["history", fs, "--device", &dev, "--pool", &key]);
                }
            }
        }
    }
    // By name and by kind.
    let f = fixture("16-named-pools.pickle");
    assert_eq!(json(&["pools", f.to_str().unwrap(), "--pool", "kv-cache"])["pools"][0]["pool"], "0,2");
    let f = fixture("w-graphs.pickle");
    let (code, _, err) = run(&["pools", f.to_str().unwrap(), "--pool", "graph"]);
    assert_eq!(code, 2, "two graph pools: ambiguous");
    assert!(err.contains("give its id"), "{err}");
}

#[test]
fn show_explains_an_address_and_an_event() {
    let f = fixture("04-oom.pickle");
    let f = f.to_str().unwrap();
    let s = torchcli::mem::load(std::path::Path::new(f)).unwrap();
    let d = &s.devices[0];
    let b = d.segments.iter().flat_map(|g| &g.blocks).find(|b| b.active).unwrap();
    let inside = format!("{:#x}", b.address + b.size / 2);
    let j = json(&["show", f, &inside]);
    assert_eq!(j["shown"][0]["block"]["size"], b.size);
    assert_eq!(j["shown"][0]["block"]["requested"], b.requested);
    let oom = d.timeline.ooms.last().unwrap().event;
    let j = json(&["show", f, &format!("#{oom}")]);
    assert_eq!(j["shown"][0]["action"], "oom");
    assert!(j["shown"][0]["why"].as_str().unwrap().contains("the cache held only"));
}

#[test]
fn history_defaults_to_the_last_oom() {
    let f = fixture("04-oom.pickle");
    let j = json(&["history", f.to_str().unwrap()]);
    assert_eq!(j["event"]["action"], "oom");
    assert_eq!(j["at"], 2209);
}

#[test]
fn gzip_zstd_json_and_stdin_read_the_same() {
    let f = fixture("02-training-adam.pickle");
    let raw = std::fs::read(&f).unwrap();
    let dir = std::env::temp_dir().join(format!("torchcli-mem-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gz = dir.join("snap.pickle.gz");
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut e, &raw).unwrap();
    std::fs::write(&gz, e.finish().unwrap()).unwrap();
    let zst = dir.join("snap.pickle.zst");
    std::fs::write(&zst, zstd::encode_all(&raw[..], 1).unwrap()).unwrap();
    let want = json(&["allocations", f.to_str().unwrap()]);
    assert_eq!(json(&["allocations", gz.to_str().unwrap()]), want);
    assert_eq!(json(&["allocations", zst.to_str().unwrap()]), want);
    let mut c = Command::new(exe())
        .args(["mem", "allocations", "-", "--json"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    std::io::Write::write_all(c.stdin.as_mut().unwrap(), &raw).unwrap();
    let o = c.wait_with_output().unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&o.stdout).unwrap(), want);
    let j = fixture("snapshot_shape.json");
    let p = fixture("snapshot_shape.pickle");
    assert_eq!(json(&["segments", j.to_str().unwrap()]), json(&["segments", p.to_str().unwrap()]));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bad_input_is_a_sentence_not_a_panic() {
    let dir = std::env::temp_dir().join(format!("torchcli-mem-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cases: &[(&str, &[u8], &str)] = &[
        ("empty.pickle", b"", "empty"),
        ("list.json", b"{\"a\": 1}", "not a memory snapshot"),
        ("broken.json", b"{\"segments\": [", "does not parse"),
        ("nan.json", b"{\"segments\": [], \"x\": NaN}", "NaN or Infinity"),
        ("truncated.pickle", &[0x80, 4, 0x95, 0, 0, 0, 0, 0, 0, 0, 0, 0x7d], "truncated pickle"),
        ("text.txt", b"hello", "neither JSON nor a pickle"),
    ];
    for (name, bytes, want) in cases {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        let (code, _, err) = run(&["summary", p.to_str().unwrap()]);
        assert_eq!(code, 2, "{name}");
        assert!(err.contains(want), "{name}: {err}");
        assert!(!err.contains("panicked"), "{name}: {err}");
    }
    if let Ok(o) = Command::new("python3")
        .args(["-c", "import pickle,sys,collections; sys.stdout.buffer.write(pickle.dumps(collections.OrderedDict([('segments',[])])))"])
        .output()
    {
        let p = dir.join("evil.pickle");
        std::fs::write(&p, o.stdout).unwrap();
        let (code, _, err) = run(&["summary", p.to_str().unwrap()]);
        assert_eq!(code, 2);
        assert!(err.contains("builds a Python object"), "{err}");
    }
    let f = fixture("05-no-trace.pickle");
    let (code, _, err) = run(&["history", f.to_str().unwrap()]);
    assert_eq!(code, 2);
    assert!(err.contains("no trace"), "{err}");
    let f = fixture("02-training-adam.pickle");
    let (code, _, err) = run(&["show", f.to_str().unwrap(), "#99999999"]);
    assert_eq!(code, 2);
    assert!(err.contains("no event"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}
