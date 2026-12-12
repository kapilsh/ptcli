//! summary, kernels, ops, blame, gaps, steps, info: one trace, read several ways.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;
use serde_json::{Value, json};
use torchcli::perf::Model;
use torchcli::perf::analysis::{By, Finding};
use torchcli::perf::format::{bytes, count, pct, time};
use torchcli::perf::kinds::{KIND_LABEL, g};
use torchcli::perf::model::{Row, TABLE_CALLS, TABLE_MODULES, TABLE_OPS, TABLE_PYTHON, TABLE_RANGES, Windows};

use super::{BlameBy, OpsBy, OpsSort, Out, Scope, arg, device_names, header, regex, us};
use crate::cli::ui::{BLUE, CYAN, Cell, DIM, GREEN, MAGENTA, RED, Table, YELLOW, left, pairs, right};

/// How much of the trace some windows cover, ns.
fn covered(m: &Model, w: &Windows) -> i64 {
    w.0.iter().map(|&(a, b)| (b.min(m.span) - a.max(0)).max(0)).sum()
}

/// The windows a scope asks for, or the body of the trace (its steps, or all of it).
fn scope_or_body(m: &Model, scope: &Scope) -> Result<(Windows, String)> {
    if scope.is_empty() {
        let n = m.steps().len();
        return Ok((m.body(), if n > 0 { format!("in the {n} steps") } else { "in the whole trace".into() }));
    }
    let (w, label) = scope.windows(m)?;
    Ok((w, format!("in {label}")))
}

fn name(m: &Model, id: u32, full: bool) -> String {
    if full { m.names[id as usize].clone() } else { m.short_id(id).to_owned() }
}

fn kernel_json(m: &Model, r: &Row, total: i64) -> Value {
    json!({
        "name": m.names[r.id as usize], "short": m.short_id(r.id), "calls": r.count,
        "total_us": us(r.total), "avg_us": us(r.total / r.count.max(1) as i64), "max_us": us(r.max),
        "share": r.total as f64 / total.max(1) as f64, "longest": r.longest,
    })
}

/// The command that shows more about a finding.
fn next(f: &Finding, path: &Path) -> String {
    format!("torchcli perf {} {}", f.next, arg(path))
}

fn finding_json(f: &Finding, path: &Path) -> Value {
    json!({ "rule": f.rule, "title": f.title, "detail": f.detail, "example": f.example, "next": next(f, path) })
}

fn has_python(m: &Model) -> bool {
    m.tracks.iter().any(|t| t.group == g::PYTHON)
}

// ---- summary ------------------------------------------------------------------------

pub fn summary(out: &Out, path: &Path, m: &Model, scope: &Scope, top: usize) -> Result<()> {
    let ui = &out.ui;
    let (w, label) = scope_or_body(m, scope)?;
    let len = covered(m, &w).max(1);
    let mix = m.gpu_mix(&w);
    let waits = m.waits(&w);
    let waited: i64 = waits.iter().map(|&i| m.dur[i]).sum();
    let kernels = m.kernel_stats(&w);
    let gpu_total: i64 = kernels.iter().map(|r| r.total).sum();
    let mut ops = m.cpu_stats(TABLE_OPS, &w);
    ops.sort_by(|a, b| b.self_time.cmp(&a.self_time));
    let mut by = if has_python(m) { By::Source } else { By::Op };
    let mut blame = m.blame(by, &w, false);
    // All in one function says little: then by the ops it called.
    let mut within = None;
    if by == By::Source
        && blame.first().is_some_and(|b| b.gpu as f64 > 0.8 * blame.iter().map(|x| x.gpu).sum::<i64>() as f64 && b.frame.is_some())
    {
        within = Some(blame[0].key.clone());
        by = By::Op;
        blame = m.blame(by, &w, false);
    }
    let findings = if scope.is_empty() { m.findings() } else { vec![] };
    let steps = m.step_costs();
    let names = device_names(m);
    let devices: Vec<(i64, String, i64)> = m
        .devices()
        .iter()
        .map(|d| {
            let busy = w.0.iter().map(|&(a, b)| d.busy_in(a.max(0), b.min(m.span))).sum();
            let n = names.iter().find(|s| s.starts_with(&format!("GPU {} ", d.id))).cloned().unwrap_or(format!("GPU {}", d.id));
            (d.id, n, busy)
        })
        .collect();
    let gaps: Vec<(i64, torchcli::perf::model::Gap)> = m
        .devices()
        .iter()
        .flat_map(|d| {
            m.idle_gaps(d, 200)
                .into_iter()
                .filter(|gp| w.0.iter().any(|&(a, b)| gp.start < b && gp.end > a))
                .take(3)
                .map(move |gp| (d.id, gp))
        })
        .collect();

    if out.json {
        let s: Vec<i64> = steps.iter().map(|s| s.dur).collect();
        return out.print_json(&json!({
            "file": path.display().to_string(), "format": m.format.label(), "span_us": us(m.span), "events": m.n,
            "scope": label, "scope_us": us(len),
            "gpus": devices.iter().map(|(id, n, busy)| json!({"id": id, "name": n, "busy_us": us(*busy), "busy": *busy as f64 / len as f64})).collect::<Vec<_>>(),
            "gpu_time_us": {"compute": us(mix.0), "comm": us(mix.1), "memory": us(mix.2)},
            "cpu_wait": {"us": us(waited), "calls": waits.len(), "share": waited as f64 / len as f64},
            "steps": {"count": s.len(), "durations_us": s.iter().map(|&d| us(d)).collect::<Vec<_>>()},
            "kernels": kernels.iter().take(top).map(|r| kernel_json(m, r, gpu_total)).collect::<Vec<_>>(),
            "ops_by_self": ops.iter().take(top).map(|r| json!({"name": m.names[r.id as usize], "calls": r.count, "total_us": us(r.total), "self_us": us(r.self_time), "gpu_us": us(r.gpu), "longest": r.longest})).collect::<Vec<_>>(),
            "blame": {"by": if by == By::Source { "source" } else { "op" }, "within": within, "rows": blame.iter().take(top).map(|b| blame_json(m, b, gpu_total)).collect::<Vec<_>>()},
            "idle_gaps": gaps.iter().map(|(d, gp)| gap_json(m, *d, gp)).collect::<Vec<_>>(),
            "findings": findings.iter().map(|f| finding_json(f, path)).collect::<Vec<_>>(),
            "warnings": m.warnings,
        }));
    }

    let mut s = String::new();
    writeln!(s, "{}", header(out, path, m))?;
    if !names.is_empty() || !devices.is_empty() {
        writeln!(s)?;
    }

    // GPU
    writeln!(s, "{}", ui.heading("GPU", &label))?;
    if devices.is_empty() {
        writeln!(s, "  {}", ui.dim("no GPU work in this trace"))?;
    }
    for (id, n, busy) in &devices {
        let share = *busy as f64 / len as f64;
        let code = if share < 0.5 {
            RED
        } else if share < 0.8 {
            YELLOW
        } else {
            GREEN
        };
        writeln!(
            s,
            "  {}  busy {} {}  {}",
            ui.bold(n),
            ui.paint(code, &format!("{:>4}", pct(share))),
            ui.bar(share, 24, code),
            ui.dim(&format!("{} of {}", time(*busy), time(len)))
        )?;
        let _ = id;
    }
    let all = (mix.0 + mix.1 + mix.2).max(1) as f64;
    if mix.0 + mix.1 + mix.2 > 0 {
        writeln!(
            s,
            "  {}  {} compute · {} communication · {} copies and memsets",
            ui.dim("GPU time"),
            ui.paint(GREEN, &pct(mix.0 as f64 / all)),
            ui.paint(MAGENTA, &pct(mix.1 as f64 / all)),
            ui.paint(YELLOW, &pct(mix.2 as f64 / all))
        )?;
    }
    writeln!(
        s,
        "  {}  {} waiting for the GPU ({}) in {} calls",
        ui.dim("main thread"),
        ui.paint(if waited as f64 > len as f64 * 0.05 { YELLOW } else { "" }, &time(waited)),
        pct(waited as f64 / len as f64),
        count(waits.len() as u64)
    )?;

    // Steps
    if !steps.is_empty() {
        let mut d: Vec<i64> = steps.iter().map(|s| s.dur).collect();
        d.sort();
        let mean = d.iter().sum::<i64>() / d.len() as i64;
        writeln!(s, "\n{}", ui.heading("Steps", &format!("{} ProfilerSteps", steps.len())))?;
        writeln!(
            s,
            "  {} mean · {} median · {} fastest · {} slowest",
            ui.bold(&time(mean)),
            time(d[d.len() / 2]),
            time(d[0]),
            time(d[d.len() - 1])
        )?;
    }

    // Kernels
    writeln!(
        s,
        "\n{}",
        ui.heading("Top GPU kernels", &format!("{} launches · {}", count(kernels.iter().map(|r| r.count).sum()), time(gpu_total)))
    )?;
    s.push_str(&kernel_table(out, m, &kernels, gpu_total, top, false).render(ui, 2));

    // Ops
    writeln!(s, "\n{}", ui.heading("Top CPU ops", "by self time"))?;
    let mut t = Table::new(vec![right("self"), right("total"), right("calls"), right("GPU"), right("id"), left("op")]);
    for r in ops.iter().take(top) {
        t.row(vec![
            Cell(time(r.self_time), BLUE),
            time(r.total).into(),
            count(r.count).into(),
            time(r.gpu).into(),
            Cell(format!("#{}", r.longest), DIM),
            m.names[r.id as usize].clone().into(),
        ]);
    }
    s.push_str(&t.render(ui, 2));

    // Blame
    let what = match (&within, by) {
        (Some(f), _) => format!("nearly all in {f}; by the op it called"),
        (None, By::Source) => "by function of your code".to_owned(),
        _ => "by the op your code called (record with with_stack=True for functions)".to_owned(),
    };
    writeln!(s, "\n{}", ui.heading("Where the GPU time came from", &what))?;
    s.push_str(&blame_table(out, m, &blame, gpu_total, top).render(ui, 2));

    // Gaps
    if !gaps.is_empty() {
        writeln!(s, "\n{}", ui.heading("Longest GPU idle", "and what the main thread was doing"))?;
        s.push_str(&gap_table(out, m, &gaps, devices.len() > 1).render(ui, 2));
    }

    // Findings
    if !findings.is_empty() {
        writeln!(s, "\n{}", ui.heading("Findings", ""))?;
        for f in &findings {
            writeln!(s, "  {} {}", ui.paint(YELLOW, "▲"), ui.bold(&f.title))?;
            if !f.detail.is_empty() {
                writeln!(s, "{}", ui.wrap(&f.detail, 4))?;
            }
            let ex = f.example.map_or(String::new(), |e| format!(" · torchcli perf show {} {e}", arg(path)));
            writeln!(s, "    {}", ui.dim(&format!("→ {}{ex}", next(f, path))))?;
        }
    }
    for wn in &m.warnings {
        writeln!(s, "\n  {} {wn}", ui.paint(YELLOW, "note:"))?;
    }
    writeln!(s, "\n{}", ui.dim(&format!("more: torchcli perf {{kernels,ops,blame,gaps,steps,events,show,tui}} {} · --help", arg(path))))?;
    print!("{s}");
    Ok(())
}

fn kernel_table(out: &Out, m: &Model, rows: &[Row], total: i64, top: usize, full: bool) -> Table {
    let ui = &out.ui;
    let mut cols = vec![right("time"), right("share")];
    if ui.tty {
        cols.push(left(""));
    }
    cols.extend([right("calls"), right("avg"), right("max"), right("longest"), left("name")]);
    let mut t = Table::new(cols);
    for r in rows.iter().take(top) {
        let share = r.total as f64 / total.max(1) as f64;
        let mut cells = vec![Cell(time(r.total), GREEN), pct(share).into()];
        if ui.tty {
            cells.push(Cell(ui.bar(share, 10, GREEN), ""));
        }
        cells.extend([
            count(r.count).into(),
            time(r.total / r.count.max(1) as i64).into(),
            time(r.max).into(),
            Cell(format!("#{}", r.longest), DIM),
            name(m, r.id, full).into(),
        ]);
        t.row(cells);
    }
    t
}

fn blame_json(m: &Model, b: &torchcli::perf::analysis::Blame, total: i64) -> Value {
    let (file, line, func) = b.frame.clone().map_or((None, None, None), |(f, l, n)| (Some(f), Some(l), Some(n)));
    json!({
        "key": b.key, "file": file, "line": line, "function": func, "backward": b.backward,
        "gpu_us": us(b.gpu), "share": b.gpu as f64 / total.max(1) as f64, "launches": b.count, "example": b.example,
        "kernels": b.kernels.iter().take(3).map(|(id, t, n)| json!({"name": m.short_id(*id), "gpu_us": us(*t), "calls": n})).collect::<Vec<_>>(),
    })
}

fn blame_table(out: &Out, m: &Model, rows: &[torchcli::perf::analysis::Blame], total: i64, top: usize) -> Table {
    let ui = &out.ui;
    let mut cols = vec![right("GPU time"), right("share")];
    if ui.tty {
        cols.push(left(""));
    }
    cols.extend([right("kernels"), right("id"), left("from"), left("mostly")]);
    let mut t = Table::new(cols);
    for b in rows.iter().take(top) {
        let share = b.gpu as f64 / total.max(1) as f64;
        let mut cells = vec![Cell(time(b.gpu), GREEN), pct(share).into()];
        if ui.tty {
            cells.push(Cell(ui.bar(share, 10, GREEN), ""));
        }
        let mostly = b.kernels.first().map_or(String::new(), |(id, _, _)| m.short_id(*id).to_owned());
        cells.extend([
            count(b.count).into(),
            Cell(b.example.map_or(String::new(), |e| format!("#{e}")), DIM),
            Cell(b.key.clone(), if b.key.starts_with('(') { DIM } else { CYAN }),
            Cell(mostly, DIM),
        ]);
        t.row(cells);
    }
    t
}

fn gap_json(m: &Model, device: i64, gp: &torchcli::perf::model::Gap) -> Value {
    json!({
        "gpu": device, "start_us": us(gp.start), "dur_us": us(gp.end - gp.start),
        "cause": gp.cause.map(|c| json!({"id": c, "name": m.name_of(c), "kind": KIND_LABEL[m.kind[c] as usize], "python": m.user_frame(c, false).map(|f| m.name_of(f).to_owned())})),
    })
}

fn gap_table(out: &Out, m: &Model, gaps: &[(i64, torchcli::perf::model::Gap)], many: bool) -> Table {
    let _ = out;
    let mut cols = vec![right("idle"), right("at")];
    if many {
        cols.push(left("GPU"));
    }
    cols.extend([right("id"), left("main thread was in")]);
    let mut t = Table::new(cols);
    for (d, gp) in gaps {
        let mut cells = vec![Cell(time(gp.end - gp.start), RED), time(gp.start).into()];
        if many {
            cells.push(d.to_string().into());
        }
        match gp.cause {
            Some(c) => {
                let py = m.user_frame(c, false).filter(|&f| f != c).map(|f| format!("  ← {}", m.short(f))).unwrap_or_default();
                cells.extend([Cell(format!("#{c}"), DIM), format!("{}{py}", m.short(c)).into()]);
            }
            None => cells.extend([Cell(String::new(), ""), Cell("(nothing on the main thread)".into(), DIM)]),
        }
        t.row(cells);
    }
    t
}

// ---- kernels, ops ---------------------------------------------------------------------

pub fn kernels(out: &Out, path: &Path, m: &Model, scope: &Scope, top: usize, grep: Option<&str>, full: bool) -> Result<()> {
    let (w, label) = scope.windows(m)?;
    let mut rows = m.kernel_stats(&w);
    let total: i64 = rows.iter().map(|r| r.total).sum();
    if let Some(gp) = grep {
        let re = regex(gp)?;
        rows.retain(|r| re.is_match(&m.names[r.id as usize]) || re.is_match(m.short_id(r.id)));
    }
    let shown: i64 = rows.iter().map(|r| r.total).sum();
    if out.json {
        return out.print_json(&json!({"scope": label, "gpu_time_us": us(total), "matching_us": us(shown), "names": rows.len(), "kernels": rows.iter().take(top).map(|r| kernel_json(m, r, total)).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    let mut note = format!("{} names · {} launches · {}", count(rows.len() as u64), count(rows.iter().map(|r| r.count).sum()), time(shown));
    if grep.is_some() {
        note += &format!(" of {}", time(total));
    }
    if !label.is_empty() {
        note += &format!(" · {label}");
    }
    println!("{}", ui.heading("GPU kernels, copies and memsets", &note));
    print!("{}", kernel_table(out, m, &rows, total, top, full).render(ui, 2));
    if rows.len() > top {
        println!("  {}", ui.dim(&format!("… {} more (--top {})", rows.len() - top, rows.len())));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn ops(
    out: &Out,
    path: &Path,
    m: &Model,
    scope: &Scope,
    by: OpsBy,
    sort: OpsSort,
    top: usize,
    grep: Option<&str>,
    full: bool,
) -> Result<()> {
    let (w, label) = scope.windows(m)?;
    let kinds = match by {
        OpsBy::Ops => TABLE_OPS,
        OpsBy::Calls => TABLE_CALLS,
        OpsBy::Ranges => TABLE_RANGES,
        OpsBy::Modules => TABLE_MODULES,
        OpsBy::Python => TABLE_PYTHON,
    };
    let mut rows = m.cpu_stats(kinds, &w);
    if let Some(gp) = grep {
        let re = regex(gp)?;
        rows.retain(|r| re.is_match(&m.names[r.id as usize]) || re.is_match(m.short_id(r.id)));
    }
    match sort {
        OpsSort::Total => {}
        OpsSort::SelfTime => rows.sort_by(|a, b| b.self_time.cmp(&a.self_time)),
        OpsSort::Gpu => rows.sort_by(|a, b| b.gpu.cmp(&a.gpu)),
        OpsSort::Count => rows.sort_by(|a, b| b.count.cmp(&a.count)),
    }
    let mem = rows.iter().any(|r| r.mem != 0.0 || r.cpu_mem != 0.0);
    if out.json {
        return out.print_json(&json!({"scope": label, "rows": rows.iter().take(top).map(|r| json!({
            "name": m.names[r.id as usize], "calls": r.count, "total_us": us(r.total), "self_us": us(r.self_time),
            "gpu_us": us(r.gpu), "avg_us": us(r.total / r.count.max(1) as i64), "max_us": us(r.max),
            "gpu_memory_bytes": r.mem, "cpu_memory_bytes": r.cpu_mem, "longest": r.longest,
        })).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    let title = match by {
        OpsBy::Ops => "CPU ops",
        OpsBy::Calls => "CUDA calls",
        OpsBy::Ranges => "record_function ranges",
        OpsBy::Modules => "nn.Modules",
        OpsBy::Python => "Python functions",
    };
    let mut note = format!("{} names", count(rows.len() as u64));
    if !label.is_empty() {
        note += &format!(" · {label}");
    }
    println!("{}", ui.heading(title, &note));
    let mut cols = vec![right("total"), right("self"), right("calls"), right("avg"), right("GPU")];
    if mem {
        cols.extend([right("GPU mem"), right("CPU mem")]);
    }
    cols.extend([right("longest"), left("name")]);
    let mut t = Table::new(cols);
    for r in rows.iter().take(top) {
        let mut cells = vec![
            Cell(time(r.total), if sort == OpsSort::Total { BLUE } else { "" }),
            Cell(time(r.self_time), if sort == OpsSort::SelfTime { BLUE } else { "" }),
            Cell(count(r.count), if sort == OpsSort::Count { BLUE } else { "" }),
            time(r.total / r.count.max(1) as i64).into(),
            Cell(time(r.gpu), if sort == OpsSort::Gpu { GREEN } else { "" }),
        ];
        if mem {
            cells.extend([bytes(r.mem).into(), bytes(r.cpu_mem).into()]);
        }
        cells.extend([Cell(format!("#{}", r.longest), DIM), name(m, r.id, full).into()]);
        t.row(cells);
    }
    print!("{}", t.render(ui, 2));
    if rows.len() > top {
        println!("  {}", ui.dim(&format!("… {} more (--top {})", rows.len() - top, rows.len())));
    }
    println!("  {}", ui.dim("total: from start to end · self: less what ran inside it · GPU: kernels it (or anything inside it) launched"));
    Ok(())
}

// ---- blame ------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn blame(
    out: &Out,
    path: &Path,
    m: &Model,
    scope: &Scope,
    by: BlameBy,
    top: usize,
    all_frames: bool,
    grep: Option<&str>,
) -> Result<()> {
    let (w, label) = scope.windows(m)?;
    let by = match by {
        BlameBy::Source => By::Source,
        BlameBy::Module => By::Module,
        BlameBy::Op => By::Op,
        BlameBy::Range => By::Range,
    };
    let mut rows = m.blame(by, &w, all_frames);
    let total: i64 = rows.iter().map(|b| b.gpu).sum();
    if let Some(gp) = grep {
        let re = regex(gp)?;
        rows.retain(|b| re.is_match(&b.key));
    }
    if out.json {
        return out.print_json(&json!({"scope": label, "gpu_time_us": us(total), "rows": rows.iter().take(top).map(|b| blame_json(m, b, total)).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    let title = match by {
        By::Source => "GPU time by function of your code",
        By::Module => "GPU time by nn.Module",
        By::Op => "GPU time by the op your code called",
        By::Range => "GPU time by record_function range",
    };
    let mut note = format!("{} of GPU work", time(total));
    if !label.is_empty() {
        note += &format!(" · {label}");
    }
    println!("{}", ui.heading(title, &note));
    print!("{}", blame_table(out, m, &rows, total, top).render(ui, 2));
    if rows.len() > top {
        println!("  {}", ui.dim(&format!("… {} more (--top {})", rows.len() - top, rows.len())));
    }
    if by == By::Source {
        println!(
            "  {}",
            ui.dim("from: the innermost function outside torch, installed packages and Python itself (--all-frames for any), at file:line where it is defined; (backward): autograd's work for what it ran forward")
        );
    }
    Ok(())
}

// ---- gaps, steps -------------------------------------------------------------------------

pub fn gaps(out: &Out, path: &Path, m: &Model, top: usize, min: Option<&str>) -> Result<()> {
    let min = match min {
        Some(s) => torchcli::perf::format::parse_time(s).ok_or_else(|| anyhow::anyhow!("cannot read the time '{s}'"))?,
        None => 0,
    };
    let mut all = vec![];
    for d in m.devices() {
        let idle = m.span - d.busy_in(0, m.span);
        let gaps: Vec<_> = m.idle_gaps(d, top).into_iter().filter(|gp| gp.end - gp.start >= min).collect();
        all.push((d.id, idle, gaps));
    }
    if out.json {
        return out.print_json(&json!({"gpus": all.iter().map(|(d, idle, gaps)| json!({"id": d, "idle_us": us(*idle), "idle": *idle as f64 / m.span as f64, "gaps": gaps.iter().map(|gp| gap_json(m, *d, gp)).collect::<Vec<_>>()})).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    for (d, idle, gaps) in &all {
        println!(
            "{}",
            ui.heading(&format!("GPU {d} idle"), &format!("{} of {} · {}", time(*idle), time(m.span), pct(*idle as f64 / m.span as f64)))
        );
        let rows: Vec<(i64, torchcli::perf::model::Gap)> = gaps.iter().map(|gp| (*d, *gp)).collect();
        print!("{}", gap_table(out, m, &rows, false).render(ui, 2));
        println!();
    }
    println!(
        "  {}",
        ui.dim(
            "in: the innermost op, range or Python call on the main thread covering most of the gap; ← the function of your code it was in"
        )
    );
    Ok(())
}

pub fn steps(out: &Out, path: &Path, m: &Model) -> Result<()> {
    let steps = m.step_costs();
    if out.json {
        return out.print_json(&json!({"steps": steps.iter().map(|s| json!({
            "step": s.step, "id": s.i, "start_us": us(s.start), "dur_us": us(s.dur),
            "gpus": s.busy.iter().map(|(d, b)| json!({"id": d, "busy_us": us(*b), "busy": *b as f64 / s.dur.max(1) as f64})).collect::<Vec<_>>(),
            "kernels": s.kernels, "compute_us": us(s.compute), "comm_us": us(s.comm), "memory_us": us(s.memory), "cpu_wait_us": us(s.wait),
        })).collect::<Vec<_>>()}));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    if steps.is_empty() {
        println!("  {}", ui.dim("no ProfilerStep ranges: the trace was not recorded with prof.step() in the loop"));
        return Ok(());
    }
    let many = m.devices().len() > 1;
    println!("{}", ui.heading("Steps", &format!("{}", steps.len())));
    let mut cols = vec![right("step"), right("time"), right("GPU busy")];
    if ui.tty {
        cols.push(left(""));
    }
    cols.extend([right("compute"), right("comm"), right("copies"), right("kernels"), right("CPU waits"), left("id")]);
    let mut t = Table::new(cols);
    let median = {
        let mut d: Vec<i64> = steps.iter().map(|s| s.dur).collect();
        d.sort();
        d[d.len() / 2]
    };
    for s in &steps {
        let busy = s.busy.first().map_or(0, |b| b.1);
        let share = busy as f64 / s.dur.max(1) as f64;
        let busy_txt =
            if many { s.busy.iter().map(|(_, b)| pct(*b as f64 / s.dur.max(1) as f64)).collect::<Vec<_>>().join(" ") } else { pct(share) };
        let mut cells = vec![
            Cell(format!("#{}", s.step), ""),
            Cell(time(s.dur), if s.dur as f64 > median as f64 * 1.25 { RED } else { BLUE }),
            busy_txt.into(),
        ];
        if ui.tty {
            cells.push(Cell(ui.bar(share, 12, GREEN), ""));
        }
        cells.extend([
            time(s.compute).into(),
            time(s.comm).into(),
            time(s.memory).into(),
            count(s.kernels).into(),
            Cell(time(s.wait), if s.wait as f64 > s.dur as f64 * 0.05 { YELLOW } else { "" }),
            Cell(format!("#{}", s.i), DIM),
        ]);
        t.row(cells);
    }
    print!("{}", t.render(ui, 2));
    println!(
        "  {}",
        ui.dim("GPU busy: of the step's time, the share any kernel or copy was running · CPU waits: the main thread blocked on the GPU")
    );
    Ok(())
}

// ---- info --------------------------------------------------------------------------------

pub fn info(out: &Out, path: &Path, m: &Model) -> Result<()> {
    let mut threads: Vec<(usize, usize)> = vec![(0, 0); m.threads.len()];
    for t in &m.tracks {
        threads[t.thread as usize].0 += (t.hi - t.lo) as usize;
        threads[t.thread as usize].1 = t.thread as usize;
    }
    let shown: Vec<usize> = (0..m.threads.len()).filter(|&i| threads[i].0 > 0).collect();
    let total_records: u64 = m.tally.iter().map(|(_, n)| n).sum();
    let meta_keys = [
        "schemaVersion",
        "trace_id",
        "with_stack",
        "record_shapes",
        "profile_memory",
        "with_modules",
        "with_flops",
        "cuda_runtime_version",
        "cuda_driver_version",
        "cupti_version",
        "distributedInfo",
    ];
    if out.json {
        let mut meta = m.meta.clone();
        meta.remove("traceEvents");
        return out.print_json(&json!({
            "file": path.display().to_string(), "format": m.format.label(), "span_us": us(m.span), "events": m.n,
            "wall_start_ns": m.wall_start, "meta": meta,
            "threads": shown.iter().map(|&i| { let t = &m.threads[i]; json!({"label": t.label, "pid": t.pid.to_string(), "tid": t.tid.to_string(), "name": t.name, "events": threads[i].0, "gpu": t.gpu}) }).collect::<Vec<_>>(),
            "counters": m.counters.iter().map(|c| json!({"name": c.name, "samples": c.ts.len()})).collect::<Vec<_>>(),
            "records": m.tally.iter().map(|(w, n)| json!({"what": w, "n": n})).collect::<Vec<_>>(),
            "marks": m.marks.iter().map(|x| json!({"name": x.name, "ts_us": us(x.ts), "dur_us": us(x.dur)})).collect::<Vec<_>>(),
            "warnings": m.warnings,
        }));
    }
    let ui = &out.ui;
    println!("{}\n", header(out, path, m));
    let mut rows = vec![("format", m.format.label().to_owned()), ("span", time(m.span)), ("events", count(m.n as u64))];
    if let Some(ws) = m.wall_start {
        rows.push(("recorded", wall(ws)));
    }
    for k in meta_keys {
        if let Some(v) = m.meta.get(k) {
            let s = match v {
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            rows.push((k, s));
        }
    }
    println!("{}", ui.heading("Trace", ""));
    print!("{}", pairs(ui, &rows, 2));
    if let Some(Value::Array(d)) = m.meta.get("deviceProperties") {
        println!("\n{}", ui.heading("Devices", ""));
        for p in d {
            let get = |k: &str| p.get(k).map(|v| v.to_string().trim_matches('"').to_owned()).unwrap_or_default();
            println!(
                "  GPU {}  {}  {}  sm_{}{}  {} SMs",
                get("id"),
                ui.bold(&get("name")),
                p.get("totalGlobalMem").and_then(Value::as_f64).map_or(String::new(), bytes),
                get("computeMajor"),
                get("computeMinor"),
                get("numSms")
            );
        }
    }
    println!("\n{}", ui.heading("Threads and streams", &format!("{}", shown.len())));
    let mut t = Table::new(vec![right("events"), left("pid"), left("tid"), left("thread")]);
    for &i in &shown {
        let th = &m.threads[i];
        t.row(vec![
            count(threads[i].0 as u64).into(),
            th.pid.to_string().into(),
            th.tid.to_string().into(),
            Cell(th.label.clone(), if th.gpu { GREEN } else { BLUE }),
        ]);
    }
    print!("{}", t.render(ui, 2));
    if !m.counters.is_empty() {
        println!("\n{}", ui.heading("Counters", &format!("{}", m.counters.len())));
        let mut t = Table::new(vec![right("samples"), right("min"), right("max"), left("counter")]);
        for c in &m.counters {
            let (lo, hi) = c.val.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let f = |v: f64| if c.unit == "bytes" { bytes(v) } else { format!("{v}") };
            t.row(vec![count(c.ts.len() as u64).into(), f(lo).into(), f(hi).into(), c.name.clone().into()]);
        }
        print!("{}", t.render(ui, 2));
    }
    println!("\n{}", ui.heading("Every record in the file", &format!("{} · each is counted where it is shown", count(total_records))));
    let mut t = Table::new(vec![right("records"), left("what")]);
    let mut tally = m.tally.clone();
    tally.sort_by(|a, b| b.1.cmp(&a.1));
    for (w, n) in &tally {
        t.row(vec![count(*n).into(), Cell(w.clone(), if w.starts_with('"') { YELLOW } else { "" })]);
    }
    print!("{}", t.render(ui, 2));
    for wn in &m.warnings {
        println!("\n  {} {wn}", ui.paint(YELLOW, "note:"));
    }
    Ok(())
}

fn wall(ns: i64) -> String {
    // Days since 1970 to a date, without a time library.
    let secs = ns.div_euclid(1_000_000_000);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (mo <= 2) as i64;
    format!("{y:04}-{mo:02}-{d:02} {:02}:{:02}:{:02} UTC", rem / 3600, rem / 60 % 60, rem % 60)
}

// ---- dump -----------------------------------------------------------------------------------

/// Every event as this tool understands it, one JSON line each, for scripts/perf_verify.py:
/// the same lines perfview's scripts/dump.mjs prints.
pub fn dump(m: &Model) -> Result<()> {
    use std::io::Write;
    let mut o = std::io::BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    let gpus: Vec<_> = m.devices().iter().map(|d| (d.id, d.busy_in(0, m.span) as f64 / 1e3)).collect();
    writeln!(o, "{}", json!({"format": m.format.label(), "span": m.span as f64 / 1e3, "gpus": gpus}))?;
    for t in &m.tracks {
        let th = &m.threads[t.thread as usize];
        for i in t.lo as usize..t.hi as usize {
            let up = m.parents(i).last().map_or(-1, |&x| x as i64);
            let by = if th.gpu { m.launch_of(i).map_or(-1, |x| x as i64) } else { -1 };
            let row = json!([
                i,
                th.pid.to_string(),
                th.tid.to_string(),
                t.group,
                KIND_LABEL[m.kind[i] as usize],
                m.name_of(i),
                m.ts[i],
                m.dur[i],
                up,
                by
            ]);
            writeln!(o, "{row}")?;
        }
    }
    Ok(())
}
