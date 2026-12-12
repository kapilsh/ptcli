//! events: find them. show: one of them, and everything it is tied to.

use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Value, json};
use torchcli::perf::Model;
use torchcli::perf::analysis::frame_of;
use torchcli::perf::format::{count, parse_time, time};
use torchcli::perf::kinds::{GROUP_LABEL, KIND_KEY, KIND_LABEL, g, is_gpu_work, is_launch, k};

use super::{Out, Scope, header, regex, us};
use crate::cli::ui::{BLUE, BOLD, CYAN, Cell, DIM, GREEN, Table, YELLOW, left, pairs, right};

pub struct Query {
    pub grep: Option<String>,
    pub kind: Vec<String>,
    pub thread: Option<String>,
    pub min: Option<String>,
    pub longest: bool,
    pub limit: usize,
    pub full: bool,
}

fn kinds(list: &[String]) -> Result<[bool; 15]> {
    let mut want = [list.is_empty(); 15];
    for s in list {
        let s = s.trim().to_lowercase();
        if s == "gpu" {
            for x in [k::KERNEL, k::MEMCPY, k::MEMSET] {
                want[x as usize] = true;
            }
            continue;
        }
        if s == "cuda" || s == "call" || s == "calls" {
            want[k::RUNTIME as usize] = true;
            want[k::DRIVER as usize] = true;
            continue;
        }
        match KIND_KEY.iter().position(|x| *x == s || x.trim_end_matches('s') == s.trim_end_matches('s')) {
            Some(i) => want[i] = true,
            None => bail!("no kind '{s}': try {}, gpu", KIND_KEY.join(", ")),
        }
    }
    Ok(want)
}

pub fn color_of(kind: u8) -> &'static str {
    match kind {
        k::KERNEL => GREEN,
        k::MEMCPY | k::MEMSET => YELLOW,
        k::OP => BLUE,
        k::RUNTIME | k::DRIVER => "34;2",
        k::PYTHON | k::MODULE => CYAN,
        k::ANNOTATION | k::GPU_ANNOTATION => "35",
        _ => "",
    }
}

pub fn events(out: &Out, path: &Path, m: &Model, scope: &Scope, q: &Query) -> Result<()> {
    let (w, label) = scope.windows(m)?;
    let want = kinds(&q.kind)?;
    let min = match &q.min {
        Some(s) => parse_time(s).ok_or_else(|| anyhow::anyhow!("cannot read the time '{s}'"))?,
        None => 0,
    };
    let names: Option<Vec<bool>> = match &q.grep {
        Some(gp) => {
            let re = regex(gp)?;
            Some(m.names.iter().zip(m.short_names()).map(|(n, s)| re.is_match(n) || re.is_match(s)).collect())
        }
        None => None,
    };
    let threads: Option<Vec<bool>> = match &q.thread {
        Some(t) => {
            let re = regex(t)?;
            Some(m.threads.iter().map(|th| re.is_match(&th.label) || re.is_match(&th.name)).collect())
        }
        None => None,
    };
    let mut hits: Vec<usize> = vec![];
    for t in &m.tracks {
        if threads.as_ref().is_some_and(|x| !x[t.thread as usize]) {
            continue;
        }
        for i in t.lo as usize..t.hi as usize {
            if want[m.kind[i] as usize] && m.dur[i] >= min && w.has(m.ts[i]) && names.as_ref().is_none_or(|x| x[m.name[i] as usize]) {
                hits.push(i);
            }
        }
    }
    let matched = hits.len();
    let total: i64 = hits.iter().map(|&i| m.dur[i]).sum();
    if q.longest {
        hits.sort_by(|&a, &b| m.dur[b].cmp(&m.dur[a]).then(m.ts[a].cmp(&m.ts[b])));
    } else {
        hits.sort_by_key(|&i| (m.ts[i], m.by_time[i]));
    }
    hits.truncate(q.limit);
    let show = |i: usize| if q.full { m.name_of(i).to_owned() } else { m.short(i) };
    if out.json {
        return out.print_json(&json!({
            "scope": label, "matched": matched, "total_us": us(total),
            "events": hits.iter().map(|&i| json!({
                "id": i, "start_us": us(m.ts[i]), "dur_us": us(m.dur[i]), "kind": KIND_KEY[m.kind[i] as usize],
                "thread": m.threads[m.track_of(i).thread as usize].label, "name": m.name_of(i), "short": m.short(i),
            })).collect::<Vec<_>>(),
        }));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    let mut note = format!("{} match · {} in all", count(matched as u64), time(total));
    if matched > hits.len() {
        note += &format!(" · first {} {}", hits.len(), if q.longest { "by length" } else { "by start" });
    }
    if !label.is_empty() {
        note += &format!(" · {label}");
    }
    println!("{}", ui.heading("Events", &note));
    let mut t = Table::new(vec![right("id"), right("start"), right("length"), left("kind"), left("thread"), left("name")]);
    for &i in &hits {
        t.row(vec![
            Cell(format!("#{i}"), DIM),
            time(m.ts[i]).into(),
            Cell(time(m.dur[i]), BOLD),
            Cell(KIND_KEY[m.kind[i] as usize].to_owned(), color_of(m.kind[i])),
            m.threads[m.track_of(i).thread as usize].label.clone().into(),
            show(i).into(),
        ]);
    }
    print!("{}", t.render(ui, 2));
    if matched > hits.len() {
        println!("  {}", ui.dim(&format!("… {} more (--limit {matched})", matched - hits.len())));
    }
    Ok(())
}

/// One event, and what it is tied to.
fn describe(m: &Model, i: usize) -> Value {
    let th = &m.threads[m.track_of(i).thread as usize];
    let brief = |e: usize| {
        json!({
            "id": e, "kind": KIND_KEY[m.kind[e] as usize], "name": m.name_of(e), "short": m.short(e),
            "start_us": us(m.ts[e]), "dur_us": us(m.dur[e]),
            "thread": m.threads[m.track_of(e).thread as usize].label,
        })
    };
    let mut v = json!({
        "id": i, "kind": KIND_KEY[m.kind[i] as usize], "kind_label": KIND_LABEL[m.kind[i] as usize],
        "name": m.name_of(i), "short": m.short(i), "thread": th.label, "pid": th.pid.to_string(), "tid": th.tid.to_string(),
        "start_us": us(m.ts[i]), "dur_us": us(m.dur[i]), "self_us": us(m.self_time[i]),
        "inside": m.parents(i).into_iter().map(brief).collect::<Vec<_>>(),
        "args": m.args_of(i),
    });
    let o = v.as_object_mut().unwrap();
    // Around it on its thread: ranges, modules, Python.
    let around: Vec<usize> = {
        let groups = [g::ANNOTATION, g::MODULE, g::PYTHON, g::OP];
        let mut c = m.context(i, &groups);
        let parents = m.parents(i);
        c.retain(|e| !parents.contains(e) && *e != i);
        c.sort_by_key(|&e| (m.ts[e], std::cmp::Reverse(m.dur[e])));
        c
    };
    if !around.is_empty() {
        o.insert("around".into(), around.iter().map(|&e| brief(e)).collect());
    }
    if let Some(f) = m.user_frame(i, false) {
        o.insert(
            "source".into(),
            frame_of(m.name_of(f)).map_or(json!(m.name_of(f)), |(file, line, func)| json!({"file": file, "line": line, "function": func})),
        );
    }
    if is_gpu_work(m.kind[i]) || m.kind[i] == k::GPU_ANNOTATION {
        if let Some(l) = m.launch_of(i) {
            let mut b = brief(l);
            b["queued_us"] = us(m.ts[i] - m.ts[l]);
            b["inside"] = m.parents(l).into_iter().map(|p| json!(m.name_of(p))).collect();
            if let Some(f) = m.user_frame(l, false) {
                b["source"] = json!(m.name_of(f));
            } else if let Some(fw) = m.forward_of(l)
                && let Some(f) = m.user_frame(fw, false)
            {
                b["source"] = json!(format!("{} (backward)", m.name_of(f)));
            }
            o.insert("launched_by".into(), b);
        }
        let after: Vec<Value> = m.ran_after(i).iter().map(|&e| brief(e as usize)).collect();
        let before: Vec<Value> = m.ran_before(i).iter().map(|&e| brief(e as usize)).collect();
        if !after.is_empty() {
            o.insert("graph_ran_after".into(), after.into());
        }
        if !before.is_empty() {
            o.insert("graph_ran_before".into(), before.into());
        }
    } else if m.kind[i] != k::MEMORY {
        let work = m.work_of(i);
        if !work.is_empty() {
            let total: i64 = work.iter().map(|&e| m.dur[e]).sum();
            let mut by: indexmap::IndexMap<u32, (i64, u64, usize)> = indexmap::IndexMap::new();
            for &e in &work {
                let x = by.entry(m.name[e]).or_insert((0, 0, e));
                x.0 += m.dur[e];
                x.1 += 1;
            }
            let mut by: Vec<_> = by.into_iter().collect();
            by.sort_by(|a, b| b.1.0.cmp(&a.1.0));
            o.insert(
                "gpu_work".into(),
                json!({
                    "count": work.len(), "total_us": us(total),
                    "first_start_us": us(m.ts[work[0]]), "last_end_us": us(work.iter().map(|&e| m.end(e)).max().unwrap()),
                    "by_name": by.iter().take(8).map(|(id, (t, n, e))| json!({"name": m.short_id(*id), "gpu_us": us(*t), "calls": n, "example": e})).collect::<Vec<_>>(),
                }),
            );
        }
    }
    if let Some(p) = m.partner_of(i) {
        o.insert(if m.refs[i] & 1 == 1 { "forward" } else { "backward" }.into(), brief(p));
    }
    let args = o["args"].clone();
    if let Some((rec, work, stream)) = m.waited_for(i, &args) {
        o.insert("waited_for".into(), json!({"record": rec.map(brief), "work": work.map(brief), "stream": stream}));
    }
    if is_launch(m.kind[i]) && m.is_wait(i) {
        o.insert("blocks".into(), json!("the CPU, until the GPU catches up"));
    }
    v
}

pub fn show(out: &Out, path: &Path, m: &Model, ids: &[usize]) -> Result<()> {
    for &i in ids {
        if i >= m.n {
            bail!("no event #{i}: this trace has {} (ids are as `events` prints them)", count(m.n as u64));
        }
    }
    let all: Vec<Value> = ids.iter().map(|&i| describe(m, i)).collect();
    if out.json {
        return out.print_json(&if all.len() == 1 { all[0].clone() } else { Value::Array(all) });
    }
    let ui = &out.ui;
    println!("{}", header(out, path, m));
    for v in &all {
        let i = v["id"].as_u64().unwrap() as usize;
        let s = |k: &str| v[k].as_str().unwrap_or("").to_owned();
        let f = |x: &Value| time((x.as_f64().unwrap_or(0.0) * 1000.0).round() as i64);
        println!();
        println!("{}", ui.heading(&format!("#{i} {}", s("short")), &format!("{} · {}", s("kind_label"), s("thread"))));
        let mut rows = vec![
            ("name", s("name")),
            ("start", f(&v["start_us"])),
            ("length", format!("{}   self {}", ui.bold(&f(&v["dur_us"])), f(&v["self_us"]))),
        ];
        let line = |e: &Value| {
            format!(
                "{} {} {}",
                ui.dim(&format!("#{}", e["id"])),
                ui.paint(
                    color_of(KIND_KEY.iter().position(|x| Some(*x) == e["kind"].as_str()).unwrap_or(12) as u8),
                    e["short"].as_str().unwrap_or("")
                ),
                ui.dim(&format!("{} at {}", f(&e["dur_us"]), f(&e["start_us"])))
            )
        };
        if let Some(src) = v.get("source") {
            rows.push((
                "source",
                match src {
                    Value::Object(o) => {
                        format!("{}:{} in {}", o["file"].as_str().unwrap_or(""), o["line"], o["function"].as_str().unwrap_or(""))
                    }
                    x => x.as_str().unwrap_or("").to_owned(),
                },
            ));
        }
        print!("{}", pairs(ui, &rows, 2));
        if let Some(Value::Array(p)) = v.get("inside")
            && !p.is_empty()
        {
            println!("  {}", ui.dim(&format!("inside ({}), outermost first", GROUP_LABEL[m.track_of(i).group as usize])));
            for e in p {
                println!("    {}", line(e));
            }
        }
        if let Some(Value::Array(p)) = v.get("around") {
            println!("  {}", ui.dim("around it on its thread"));
            for e in p.iter().take(12) {
                println!("    {}", line(e));
            }
            if p.len() > 12 {
                println!("    {}", ui.dim(&format!("… {} more (--json)", p.len() - 12)));
            }
        }
        if let Some(l) = v.get("launched_by") {
            println!("  {}  {}  {}", ui.dim("launched by"), line(l), ui.dim(&format!("queued {} before it ran", f(&l["queued_us"]))));
            if let Some(Value::Array(p)) = l.get("inside") {
                let chain: Vec<&str> = p.iter().filter_map(Value::as_str).collect();
                if !chain.is_empty() {
                    println!("    {} {}", ui.dim("in"), chain.join(&ui.dim(" › ")));
                }
            }
            if let Some(src) = l.get("source").and_then(Value::as_str) {
                println!("    {} {}", ui.dim("from"), ui.paint(CYAN, src));
            }
        }
        for (key, what) in [("graph_ran_after", "in its CUDA graph, ran after"), ("graph_ran_before", "in its CUDA graph, ran before")] {
            if let Some(Value::Array(p)) = v.get(key) {
                println!("  {}", ui.dim(what));
                for e in p {
                    println!("    {}", line(e));
                }
            }
        }
        if let Some(w) = v.get("gpu_work") {
            println!("  {}", ui.dim(&format!("GPU work it launched: {} events, {} of GPU time", w["count"], f(&w["total_us"]))));
            if let Some(Value::Array(by)) = w.get("by_name") {
                let mut t = Table::new(vec![right("GPU time"), right("calls"), right("e.g."), left("name")]);
                for r in by {
                    t.row(vec![
                        Cell(f(&r["gpu_us"]), GREEN),
                        r["calls"].to_string().into(),
                        Cell(format!("#{}", r["example"]), DIM),
                        r["name"].as_str().unwrap_or("").into(),
                    ]);
                }
                print!("{}", t.render(ui, 4));
            }
        }
        for key in ["forward", "backward"] {
            if let Some(e) = v.get(key) {
                println!("  {}  {}", ui.dim(&format!("its {key}")), line(e));
            }
        }
        if let Some(w) = v.get("waited_for") {
            println!("  {}  stream {}", ui.dim("waited for a CUDA event recorded on"), w["stream"]);
            if !w["record"].is_null() {
                println!("    {} {}", ui.dim("recorded by"), line(&w["record"]));
            }
            if !w["work"].is_null() {
                println!("    {} {}", ui.dim("after"), line(&w["work"]));
            }
        }
        if let Some(b) = v.get("blocks").and_then(Value::as_str) {
            println!("  {}  {}", ui.dim("blocks"), ui.paint(YELLOW, b));
        }
        if let Some(Value::Object(a)) = v.get("args")
            && !a.is_empty()
        {
            println!("  {}", ui.dim("args"));
            let w = a.keys().map(|k| k.chars().count()).max().unwrap_or(0).min(28);
            for (k, x) in a {
                let val = match x {
                    Value::String(s) => s.clone(),
                    x => x.to_string(),
                };
                let val = if ui.tty { crate::cli::ui::cut(&val, ui.width.saturating_sub(w + 8).max(20)) } else { val };
                println!("    {}{}  {}", ui.dim(k), " ".repeat(w.saturating_sub(k.chars().count())), val);
            }
        }
    }
    Ok(())
}
