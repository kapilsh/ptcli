//! Is it right? Everything here is checked against somebody else's answer:
//! PyTorch's key_averages(), the links Kineto wrote in the file, the other
//! file cuspy wrote of the same capture, or a plain JSON parse of the trace.
//! (scripts/perf_verify.py does the same with Perfetto's engine.)

#![allow(clippy::type_complexity)]

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::PathBuf;

use serde_json::{Value, json};
use torchcli::perf::Model;
use torchcli::perf::analysis::By;
use torchcli::perf::kinds::{g, k};
use torchcli::perf::model::{TABLE_OPS, TABLE_RANGES, Windows};

fn path(f: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/perf").join(f)
}
fn open(f: &str) -> Model {
    torchcli::perf::load(&path(f)).unwrap()
}
fn raw(f: &str) -> Value {
    let mut s = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path(f)).unwrap()).read_to_end(&mut s).unwrap();
    serde_json::from_slice(&s).unwrap()
}
fn json_model(v: Value) -> Model {
    torchcli::perf::load_bytes(serde_json::to_vec(&v).unwrap()).unwrap()
}
fn x(cat: &str, name: &str, ts: f64, dur: f64, args: Value, pid: i64, tid: i64) -> Value {
    json!({"ph": "X", "cat": cat, "name": name, "pid": pid, "tid": tid, "ts": ts, "dur": dur, "args": args})
}

const JSON: &[&str] = &[
    "kineto.json.gz",
    "starved.json.gz",
    "ddp-rank0.json.gz",
    "cuspy.json.gz",
    "graphs.json.gz",
    "features.json.gz",
    "compiled.json.gz",
    "sync.json.gz",
];

/// µs summed over calls: PyTorch adds doubles, this adds nanoseconds.
fn close(a: i64, b: f64, what: &str) {
    assert!((a as f64 / 1000.0 - b).abs() <= 0.5, "{what}: {}, PyTorch says {b}", a as f64 / 1000.0)
}

#[test]
fn the_tables_are_pytorchs_key_averages() {
    let m = open("kineto.json.gz");
    let refs: Vec<Value> = serde_json::from_slice(&std::fs::read(path("kineto.averages.json")).unwrap()).unwrap();
    let mut want: HashMap<String, Value> = HashMap::new();
    for r in refs {
        // A range has a row for each side; the CPU's is the one with CPU time.
        let key = r["key"].as_str().unwrap().to_owned();
        if !want.contains_key(&key) || r["cpu_time_total"].as_f64().unwrap() != 0.0 {
            want.insert(key, r);
        }
    }
    let all = Windows::all();
    let mut n = 0;
    for r in m.cpu_stats(TABLE_OPS, &all).into_iter().chain(m.cpu_stats(TABLE_RANGES, &all)) {
        let name = &m.names[r.id as usize];
        if name.starts_with("ProfilerStep") {
            continue; // PyTorch adds the steps together
        }
        let q = &want[name];
        assert_eq!(r.count, q["count"].as_u64().unwrap(), "{name}");
        close(r.total, q["cpu_time_total"].as_f64().unwrap(), name);
        let annotation = q["is_user_annotation"].as_bool().unwrap();
        if !annotation {
            close(r.self_time, q["self_cpu_time_total"].as_f64().unwrap(), &format!("{name}, self"));
        }
        // aten::arange calls itself, and PyTorch counts what is under it at both levels.
        let twice = if name == "aten::arange" { 2 } else { 1 };
        close(r.gpu * twice, q["device_time_total"].as_f64().unwrap(), &format!("{name}, GPU"));
        // PyTorch gives a range the memory of every thread that ran meanwhile, but
        // the GPU time of its own thread only. Here both are its own thread's.
        if !annotation {
            assert_eq!(r.mem * twice as f64, q["device_memory_usage"].as_f64().unwrap(), "{name}");
            assert_eq!(r.cpu_mem, q["cpu_memory_usage"].as_f64().unwrap(), "{name}");
        }
        n += 1;
    }
    for r in m.kernel_stats(&all) {
        let q = &want[&m.names[r.id as usize]];
        assert_eq!(r.count, q["count"].as_u64().unwrap());
        close(r.total, q["self_device_time_total"].as_f64().unwrap(), &m.names[r.id as usize]);
        n += 1;
    }
    assert!(n > 150, "{n} rows compared");
}

#[test]
fn every_record_is_shown_somewhere() {
    for f in JSON {
        let (m, raw) = (open(f), raw(f));
        let events = raw["traceEvents"].as_array().unwrap();
        let tallied: u64 = m.tally.iter().map(|(_, n)| n).sum();
        assert_eq!(tallied, events.len() as u64, "{f}");
        assert!(m.tally.iter().all(|(w, _)| !w.starts_with('"')), "{f}: {:?}", m.tally);
        for (key, v) in raw.as_object().unwrap() {
            if key != "traceEvents" {
                assert_eq!(m.meta.get(key), Some(v), "{f}: {key}");
            }
        }
    }
    for f in ["cuspy.pftrace.gz", "graphs.pftrace.gz", "megakernel.pftrace.gz", "overlap.pftrace.gz"] {
        let m = open(f);
        let tallied: u64 = m.tally.iter().map(|(_, n)| n).sum();
        let samples: usize = m.counters.iter().map(|c| c.ts.len()).sum();
        assert_eq!(tallied as usize, m.n + m.marks.len() + samples, "{f}");
        assert!(m.tally.iter().all(|(w, _)| !w.starts_with('"')), "{f}: {:?}", m.tally);
    }
}

#[test]
fn links_go_where_the_profiler_drew_them() {
    for f in JSON {
        let (m, raw) = (open(f), raw(f));
        let ev = raw["traceEvents"].as_array().unwrap();
        let ns = |v: &Value| (v.as_f64().unwrap() * 1000.0).round() as i64;
        let t0 = ev
            .iter()
            .filter(|e| (e["ph"] == "X" && e["cat"] != "Trace") || e["cat"] == "cpu_instant_event")
            .map(|e| ns(&e["ts"]))
            .min()
            .unwrap();
        // Our event for a raw one: same name, start and length, to the nanosecond.
        let mut at: HashMap<&str, Vec<usize>> = HashMap::new();
        for i in 0..m.n {
            at.entry(m.name_of(i)).or_default().push(i);
        }
        let ours = |e: &Value| -> Option<usize> {
            let (ts, dur) = (ns(&e["ts"]) - t0, ns(&e["dur"]));
            at.get(e["name"].as_str().unwrap())?.iter().copied().find(|&i| (m.ts[i] - ts).abs() <= 2 && (m.dur[i] - dur).abs() <= 1)
        };
        let mut starts: HashMap<String, Vec<&Value>> = HashMap::new();
        for e in ev.iter().filter(|e| e["ph"] == "X" && e["cat"] != "Trace") {
            starts.entry(format!("{}/{}/{}", e["pid"], e["tid"], e["ts"])).or_default().push(e);
        }
        let mut flows: indexmap::IndexMap<String, (String, Vec<Vec<&Value>>, Vec<Vec<&Value>>)> = Default::default();
        for e in ev {
            let cat = e["cat"].as_str().unwrap_or("");
            if (cat != "ac2g" && cat != "fwdbwd") || e["id"].as_f64().unwrap_or(0.0) >= 1099511627776.0 {
                continue; // the rest join graph nodes
            }
            let fl = flows.entry(format!("{cat}/{}", e["id"])).or_insert((cat.to_owned(), vec![], vec![]));
            let at = starts.get(&format!("{}/{}/{}", e["pid"], e["tid"], e["ts"])).cloned().unwrap_or_default();
            if e["ph"] == "s" {
                fl.1.push(at)
            } else if e["ph"] == "f" {
                fl.2.push(at)
            }
        }
        let (mut n, mut wrong) = (0, vec![]);
        for (cat, s, ends) in flows.values() {
            for end in ends {
                // Calls that started no work end a flow nobody began.
                if s.is_empty() || end.iter().all(|e| matches!(e["cat"].as_str(), Some("cuda_runtime" | "cuda_driver"))) {
                    continue;
                }
                n += 1;
                let from: HashSet<Option<usize>> = s[0].iter().map(|e| ours(e)).collect();
                let link = |i: usize| if cat == "ac2g" { m.launch_of(i) } else { m.partner_of(i) };
                if !end.iter().filter_map(|e| ours(e)).any(|i| link(i).is_some_and(|l| from.contains(&Some(l)))) {
                    wrong.push(end.iter().map(|e| e["name"].clone()).collect::<Vec<_>>());
                }
            }
        }
        let floor = if f.contains("graphs") {
            70
        } else if f.contains("features") {
            60
        } else {
            200
        };
        assert!(n > floor, "{f}: only {n} links");
        assert!(wrong.is_empty(), "{f}: {} of {n} wrong, e.g. {:?}", wrong.len(), &wrong[..wrong.len().min(3)]);
    }
}

/// Lanes by what they are, since the two formats number threads differently.
fn lanes(m: &Model) -> HashMap<String, (usize, usize)> {
    let mut out = HashMap::new();
    for t in &m.tracks {
        for l in 0..t.lanes {
            out.insert(format!("{} {} {l}", m.threads[t.thread as usize].label, t.group), m.lane((t.lane + l) as usize));
        }
    }
    out
}

#[test]
fn cuspys_pftrace_and_json_of_one_capture_read_the_same() {
    let (a, b) = (open("cuspy.pftrace.gz"), open("cuspy.json.gz"));
    assert_eq!(a.n, b.n);
    let kinds = |m: &Model| (0..15).map(|kd| m.kind.iter().filter(|&&x| x == kd).count()).collect::<Vec<_>>();
    assert_eq!(kinds(&a), kinds(&b));
    let (la, lb) = (lanes(&a), lanes(&b));
    let mut ka: Vec<_> = la.keys().collect();
    let mut kb: Vec<_> = lb.keys().collect();
    ka.sort();
    kb.sort();
    assert_eq!(ka, kb);
    for (key, &(lo, hi)) in &la {
        let (p, q) = lb[key];
        assert_eq!(hi - lo, q - p, "{key}");
        for i in 0..hi - lo {
            let (x, y) = (lo + i, p + i);
            assert_eq!(a.name_of(x), b.name_of(y), "{key}");
            // Exact: the JSON's microseconds are read as the doubles they were printed from.
            assert_eq!((a.ts[x], a.dur[x]), (b.ts[y], b.dur[y]), "{key}: {}", a.name_of(x));
        }
    }
    assert!((a.wall_start.unwrap() - b.wall_start.unwrap()).abs() < 1000);
}

#[test]
fn every_kernel_leads_back_to_the_op_that_launched_it() {
    for f in ["cuspy.pftrace.gz", "cuspy.json.gz", "kineto.json.gz"] {
        let m = open(f);
        let mut n = 0;
        for t in m.tracks.iter().filter(|t| t.group == g::GPU) {
            for i in t.lo as usize..t.hi as usize {
                let l = m.launch_of(i).unwrap_or_else(|| panic!("{f}: {} has no launch", m.short(i)));
                assert!(!m.parents(l).is_empty(), "{f}: {} was launched from no op", m.short(i));
                assert!(m.ts[i] >= m.ts[l]);
                n += 1;
            }
        }
        assert!(n > 500);
        assert_eq!(m.steps().len(), 3);
    }
}

#[test]
fn kernels_cuspy_lost_the_thread_of_go_under_the_ops_kineto_names() {
    // The same model recorded by both. Kineto numbers the op behind each kernel;
    // cuspy does not, and the tool works it out (assemble.rs, adopt_orphans).
    let raw = raw("kineto.json.gz");
    let ev = raw["traceEvents"].as_array().unwrap();
    let op: HashMap<i64, &str> = ev
        .iter()
        .filter(|e| e["cat"] == "cpu_op")
        .map(|e| (e["args"]["External id"].as_i64().unwrap(), e["name"].as_str().unwrap()))
        .collect();
    let mut kineto: Vec<String> = ev
        .iter()
        .filter(|e| e["cat"] == "kernel")
        .map(|e| format!("{} -> {}", op[&e["args"]["External id"].as_i64().unwrap()], e["name"].as_str().unwrap()))
        .collect();
    let m = open("cuspy.json.gz");
    let mut cuspy = vec![];
    for i in 0..m.n {
        if m.kind[i] != k::KERNEL {
            continue;
        }
        let from = *m.parents(m.launch_of(i).unwrap()).iter().rfind(|&&p| m.kind[p] == k::OP).unwrap();
        cuspy.push(format!("{} -> {}", m.name_of(from), m.name_of(i)));
    }
    assert_eq!(cuspy.len(), 540);
    kineto.sort();
    cuspy.sort();
    assert_eq!(cuspy, kineto);
}

#[test]
fn the_order_of_a_cuda_graph_is_the_one_in_both_of_cuspys_files() {
    let edges = |f: &str| {
        let m = open(f);
        let node = |i: usize| {
            let a = m.args_of(i);
            format!("{}/{}", a["correlation"], a.get("graph node id").cloned().unwrap_or(json!(0)))
        };
        let mut out = vec![];
        for i in 0..m.n {
            for &j in m.ran_after(i) {
                assert!(m.ran_before(j as usize).contains(&(i as u32)));
                out.push(format!("{} -> {}", node(j as usize), node(i)));
            }
        }
        out.sort();
        out
    };
    let a = edges("graphs.pftrace.gz");
    assert_eq!(a, edges("graphs.json.gz"));
    let raw = raw("graphs.json.gz");
    let want = raw["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["ph"] == "f" && e["id"].as_f64().unwrap_or(0.0) >= 1099511627776.0)
        .count();
    assert_eq!(a.len(), want);
}

#[test]
fn a_cuda_graph_is_launched_by_the_op_that_runs_it() {
    let m = open("graphs.pftrace.gz");
    let mut by: Vec<&str> = (0..m.n)
        .filter(|&i| m.name_of(i) == "cudaGraphLaunch")
        .map(|i| m.name_of(*m.parents(i).iter().rfind(|&&p| m.kind[p] == k::OP).unwrap()))
        .collect();
    by.sort();
    assert_eq!(by, ["Graphed", "Graphed", "Graphed", "GraphedBackward", "GraphedBackward", "GraphedBackward"]);
}

#[test]
fn a_wait_on_a_cuda_event_leads_to_the_call_that_recorded_it() {
    let (m, raw) = (open("features.json.gz"), raw("features.json.gz"));
    let calls: HashMap<i64, &Value> = raw["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| matches!(e["cat"].as_str(), Some("cuda_runtime" | "cuda_driver")))
        .map(|e| (e["args"]["correlation"].as_i64().unwrap(), e))
        .collect();
    let (mut n, mut found) = (0, 0);
    for i in 0..m.n {
        if m.kind[i] != k::SYNC {
            continue;
        }
        let args = m.args_of(i);
        let Some((record, work, _)) = m.waited_for(i, &args) else { continue };
        n += 1;
        let Some(want) = calls.get(&args["wait_on_cuda_event_record_corr_id"].as_i64().unwrap()) else {
            assert!(record.is_none());
            continue;
        };
        let r = record.unwrap();
        assert_eq!(m.name_of(r), want["name"].as_str().unwrap());
        assert!(want["name"].as_str().unwrap().starts_with("cudaEventRecord"));
        assert_eq!(m.args_of(r)["correlation"], want["args"]["correlation"]);
        // A wait cannot end before what it waited for, and the work is on the stream the profiler names.
        let w = work.unwrap();
        assert!(m.end(w) <= m.end(i) + 1);
        assert_eq!(m.args_of(w)["stream"], args["wait_on_stream"]);
        found += 1;
    }
    assert!(n >= 10 && found >= n - 2, "{found} of {n}");
}

#[test]
fn a_failed_allocation_says_so() {
    let (m, raw) = (open("features.json.gz"), raw("features.json.gz"));
    let want: Vec<String> = raw["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["name"] == "[OutOfMemory]")
        .map(|e| format!("out of memory: {} asked for", torchcli::perf::format::bytes(e["args"]["Bytes"].as_f64().unwrap())))
        .collect();
    assert!(!want.is_empty());
    assert_eq!(m.out_of_memory().iter().map(|&i| m.short(i)).collect::<Vec<_>>(), want);
    assert!(m.findings().iter().any(|f| f.rule == "out-of-memory"));
}

#[test]
fn a_starved_gpu_is_put_down_to_the_sleep_that_starved_it() {
    let m = open("starved.json.gz");
    let d = &m.devices()[0];
    assert!((d.busy_in(0, m.span) as f64) / (m.span as f64) < 0.4);
    let gap = m.idle_gaps(d, 12)[0];
    assert!(gap.end - gap.start > 25_000_000);
    assert!(m.short(gap.cause.unwrap()).contains("sleep"));
    assert!(m.findings().iter().any(|f| f.rule == "gpu-idle" && f.detail.contains("sleep")));
}

#[test]
fn blame_and_the_gpu_mix_account_for_every_kernel_once() {
    for f in JSON.iter().chain(&["cuspy.pftrace.gz", "graphs.pftrace.gz", "megakernel.pftrace.gz"]) {
        let m = open(f);
        let all = Windows::all();
        let total: i64 = m.kernel_stats(&all).iter().map(|r| r.total).sum();
        let (c, n, x) = m.gpu_mix(&all);
        assert_eq!(c + n + x, total, "{f}");
        for by in [By::Source, By::Module, By::Op, By::Range] {
            let rows = m.blame(by, &all, false);
            assert_eq!(rows.iter().map(|r| r.gpu).sum::<i64>(), total, "{f} {by:?}");
            assert_eq!(rows.iter().map(|r| r.count).sum::<u64>(), m.kernel_stats(&all).iter().map(|r| r.count).sum::<u64>(), "{f} {by:?}");
        }
    }
}

#[test]
fn blame_by_op_is_the_op_kineto_says_launched_it() {
    // Kineto's External id ties each kernel to the op that launched it; the
    // outermost op around that one is what the user called.
    let m = open("kineto.json.gz");
    let rows = m.blame(By::Op, &Windows::all(), false);
    let raw = raw("kineto.json.gz");
    let ev = raw["traceEvents"].as_array().unwrap();
    let ops: Vec<&Value> = ev.iter().filter(|e| e["cat"] == "cpu_op").collect();
    let by_ext: HashMap<i64, &Value> = ops.iter().map(|e| (e["args"]["External id"].as_i64().unwrap(), *e)).collect();
    // The outermost op on the same thread containing the launching one.
    let outer = |e: &Value| -> String {
        let (ts, end) = (e["ts"].as_f64().unwrap(), e["ts"].as_f64().unwrap() + e["dur"].as_f64().unwrap());
        ops.iter()
            .filter(|o| {
                o["tid"] == e["tid"] && o["ts"].as_f64().unwrap() <= ts && o["ts"].as_f64().unwrap() + o["dur"].as_f64().unwrap() >= end
            })
            .max_by(|a, b| a["dur"].as_f64().unwrap().total_cmp(&b["dur"].as_f64().unwrap()))
            .map(|o| o["name"].as_str().unwrap().to_owned())
            .unwrap()
    };
    let mut want: HashMap<String, i64> = HashMap::new();
    for e in ev.iter().filter(|e| e["cat"] == "kernel" || e["cat"] == "gpu_memcpy" || e["cat"] == "gpu_memset") {
        let op = by_ext[&e["args"]["External id"].as_i64().unwrap()];
        *want.entry(outer(op)).or_default() += (e["dur"].as_f64().unwrap() * 1000.0).round() as i64;
    }
    for r in &rows {
        let w = want.get(&r.key).copied().unwrap_or(0);
        assert!((r.gpu - w).abs() <= 2 * r.count as i64, "{}: {} vs Kineto's {}", r.key, r.gpu, w);
    }
    assert_eq!(rows.len(), want.len());
}

#[test]
fn a_time_printed_from_a_double_is_read_as_that_double() {
    // From cuspy's JSON of a warpdrive megakernel capture: its .pftrace has the
    // second at 84,212,665 ns. The digits say 665.5; the double they spell, 665.49.
    let m = torchcli::perf::load_bytes(
        br#"{"traceEvents": [
        {"ph": "X", "cat": "cpu_op", "name": "a", "pid": 1, "tid": 1, "ts": 5651080913468.064, "dur": 1},
        {"ph": "X", "cat": "cpu_op", "name": "b", "pid": 1, "tid": 1, "ts": 5651080997680.7295, "dur": 1},
        {"ph": "X", "cat": "cpu_op", "name": "c", "pid": 1, "tid": 1, "ts": 5651080997690.5, "dur": 1}]}"#
            .to_vec(),
    )
    .unwrap();
    assert_eq!(m.ts[1] - m.ts[0], 84212665);
    assert_eq!(m.ts[2] - m.ts[0], 84222436); // fewer decimals are read as written
}

#[test]
fn kernels_that_overlap_the_next_on_their_stream_take_two_lanes() {
    // Programmatic dependent launch: each starts before the last ends, as a warpdrive
    // megakernel's 29 launches of a decode step do.
    let m = json_model(
        json!({"traceEvents": (0..29).map(|n| x("kernel", &format!("layer {n}"), 100.0 + 125.0 * n as f64, 139.0, json!({"correlation": n + 1}), 0, 7)).collect::<Vec<_>>()}),
    );
    let t = m.tracks.iter().find(|t| t.group == g::GPU).unwrap();
    assert_eq!(t.lanes, 2);
    for l in t.lane..t.lane + t.lanes {
        let (lo, hi) = m.lane(l as usize);
        for i in lo + 1..hi {
            assert!(m.ts[i] >= m.end(i - 1));
        }
    }
    assert_eq!(m.devices()[0].busy_in(0, m.span), (125 * 28 + 139) * 1000);
}

#[test]
fn nesting_self_time_and_gpu_time() {
    let m = json_model(json!({"traceEvents": [
        x("cuda_runtime", "cudaLaunchKernel", 30.0, 5.0, json!({"correlation": 7}), 1, 1),
        x("cpu_op", "outer", 10.0, 50.0, json!({}), 1, 1), x("cpu_op", "inner", 20.0, 20.0, json!({}), 1, 1),
        x("kernel", "k", 100.0, 40.0, json!({"correlation": 7}), 0, 7),
    ]}));
    let all = Windows::all();
    let ops: HashMap<String, torchcli::perf::model::Row> =
        m.cpu_stats(TABLE_OPS, &all).into_iter().map(|r| (m.names[r.id as usize].clone(), r)).collect();
    assert_eq!(ops["outer"].self_time, 30_000);
    assert_eq!(ops["inner"].self_time, 15_000);
    assert_eq!(ops["outer"].gpu, 40_000);
    assert_eq!(m.kernel_stats(&all)[0].total, 40_000);
    assert_eq!(m.span, 130_000);
}

#[test]
fn read_in_parts_a_file_comes_out_exactly_as_it_does_whole() {
    let events: Vec<Value> = (0..30000)
        .map(|i| {
            x(
                "cpu_op",
                &format!("op \"{}\" \\ }}]", i % 900),
                1714879631846271.0 + i as f64 * 10.125,
                5.25,
                json!({"Sequence number": i, "note": "a } ] \" b"}),
                1,
                i % 3,
            )
        })
        .collect();
    let text = serde_json::to_vec_pretty(&json!({"traceEvents": events, "traceName": "x"})).unwrap();
    let whole = torchcli::perf::json::parse_in(&text, 1).unwrap();
    let parts = torchcli::perf::json::parse_in(&text, 7).unwrap();
    assert_eq!(whole.ts, parts.ts);
    assert_eq!(whole.dur, parts.dur);
    assert_eq!(whole.refs, parts.refs);
    assert_eq!(whole.arg_off, parts.arg_off);
    assert_eq!(whole.names, parts.names);
    assert_eq!(whole.name, parts.name);
    assert_eq!(whole.thread, parts.thread);
    assert_eq!(whole.meta, parts.meta);
    assert_eq!(whole.tally, parts.tally);
    assert!(whole.names.contains(&"op \"899\" \\ }]".to_owned()));

    // Args that look like events: every cut lands inside one, and it has to notice.
    let trick: Vec<Value> = (0..4)
        .map(|i| {
            x("cpu_op", "a", i as f64 * 10.0, 5.0, json!({"list": vec![json!({"name": "not an event", "ph": "X", "ts": 1}); 4000]}), 1, 1)
        })
        .collect();
    let text = serde_json::to_vec(&json!({"traceEvents": trick})).unwrap();
    let fooled = torchcli::perf::json::parse_in(&text, 3).unwrap();
    assert_eq!(fooled.len(), 4);
    assert_eq!(fooled.ts, torchcli::perf::json::parse_in(&text, 1).unwrap().ts);
}

#[test]
fn epoch_timestamps_keep_their_nanoseconds() {
    let m = torchcli::perf::load_bytes(
        br#"{"traceEvents":[{"ph":"X","cat":"cpu_op","name":"a","pid":1,"tid":1,"ts":1714879631846271.125,"dur":1},{"ph":"X","cat":"cpu_op","name":"b","pid":1,"tid":1,"ts":1714879631846273.250,"dur":1}]}"#.to_vec(),
    )
    .unwrap();
    assert_eq!(m.ts[1] - m.ts[0], 2125);
}

#[test]
fn a_bare_array_a_truncated_file_and_things_that_are_not_traces() {
    assert_eq!(json_model(json!([x("cpu_op", "a", 1.0, 1.0, json!({}), 1, 1)])).n, 1);
    let full = serde_json::to_string(
        &json!({"traceEvents": [x("cpu_op", "a", 1.0, 1.0, json!({}), 1, 1), x("cpu_op", "b", 3.0, 1.0, json!({}), 1, 1)]}),
    )
    .unwrap();
    let cut = torchcli::perf::load_bytes(full.as_bytes()[..full.len() - 30].to_vec()).unwrap();
    assert_eq!(cut.n, 1);
    assert!(cut.warnings[0].contains("cut short"));
    let err = |b: &[u8]| torchcli::perf::load_bytes(b.to_vec()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err(br#"{"hello": 1}"#).contains("not a profiler trace"));
    assert!(err(b"hello").contains("not a PyTorch profiler trace"));
}

#[test]
fn zstd_and_gzip_files_whatever_they_are_called() {
    let text = serde_json::to_vec(&json!({"traceEvents": [x("cpu_op", "a", 1.0, 1.0, json!({}), 1, 1)]})).unwrap();
    let dir = std::env::temp_dir().join(format!("torchcli-perf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gz = dir.join("a.trace");
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut e, &text).unwrap();
    std::fs::write(&gz, e.finish().unwrap()).unwrap();
    assert_eq!(torchcli::perf::load(&gz).unwrap().n, 1);
    let zs = dir.join("b.bin");
    std::fs::write(&zs, zstd::encode_all(&text[..], 3).unwrap()).unwrap();
    assert_eq!(torchcli::perf::load(&zs).unwrap().n, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn driver_calls_stranded_on_a_phantom_thread_go_home() {
    let m = json_model(json!({"traceEvents": [
        x("cpu_op", "aten::mm", 0.0, 100.0, json!({}), 5, 6), x("cpu_op", "other", 500.0, 10.0, json!({}), 5, 5),
        x("cuda_driver", "cuLaunchKernel", 40.0, 5.0, json!({"correlation": 3}), 5, 999),
    ]}));
    let i = m.kind.iter().position(|&kd| kd == k::DRIVER).unwrap();
    assert_eq!(m.name_of(m.parents(i)[0]), "aten::mm");
}

#[test]
fn steps_and_diff_add_up() {
    let m = open("kineto.json.gz");
    let costs = m.step_costs();
    // Each step's GPU time by what it went on is the kernels that start in it.
    for s in &costs {
        let w = Windows(vec![(s.start, s.start + s.dur)]);
        assert_eq!(s.compute + s.comm + s.memory, m.kernel_stats(&w).iter().map(|r| r.total).sum::<i64>());
        assert_eq!(s.kernels, m.kernel_stats(&w).iter().map(|r| r.count).sum::<u64>());
    }
    // A trace against itself changes nothing.
    let all = Windows::all();
    let k = m.kernel_stats(&all);
    assert!(torchcli::perf::analysis::compare(&m, &k, 1.0, &m, &k, 1.0, |r| r.total).iter().all(|c| c.a == c.b && c.calls_a == c.calls_b));
}
