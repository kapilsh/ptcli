//! diff: two traces of the same program, before and after a change.

use std::path::Path;

use anyhow::Result;
use serde_json::json;
use torchcli::perf::Model;
use torchcli::perf::analysis::{Change, compare};
use torchcli::perf::format::{delta, pct, time};
use torchcli::perf::model::{TABLE_OPS, Windows};

use super::{Out, us};
use crate::cli::ui::{Cell, DIM, GREEN, RED, Table, left, right};

struct Side {
    span: i64,
    steps: usize,
    scale: f64,
    busy: f64,
    mix: (i64, i64, i64),
    launches: u64,
    wait: i64,
}

fn side(m: &Model, per_step: bool) -> Side {
    let body = m.body();
    let len = body.len().max(1);
    let steps = m.steps().len();
    let scale = if per_step { 1.0 / steps as f64 } else { 1.0 };
    let busy = m.devices().first().map_or(0.0, |d| body.0.iter().map(|&(a, b)| d.busy_in(a, b)).sum::<i64>() as f64 / len as f64);
    let all = Windows::all();
    Side {
        span: if per_step { len / steps.max(1) as i64 } else { m.span },
        steps,
        scale,
        busy,
        mix: m.gpu_mix(&all),
        launches: m.kernel_stats(&all).iter().map(|r| r.count).sum(),
        wait: m.waits(&all).iter().map(|&i| m.dur[i]).sum(),
    }
}

pub fn diff(out: &Out, (pa, a): (&Path, &Model), (pb, b): (&Path, &Model), top: usize, total: bool, full: bool) -> Result<()> {
    let per_step = !total && !a.steps().is_empty() && !b.steps().is_empty();
    let (x, y) = (side(a, per_step), side(b, per_step));
    let all = Windows::all();
    let kernels = compare(a, &a.kernel_stats(&all), x.scale, b, &b.kernel_stats(&all), y.scale, |r| r.total);
    let ops = compare(a, &a.cpu_stats(TABLE_OPS, &all), x.scale, b, &b.cpu_stats(TABLE_OPS, &all), y.scale, |r| r.self_time);
    let s = |v: i64, sc: f64| (v as f64 * sc) as i64;
    let unit = if per_step { "per step" } else { "in all" };
    let name = |m1: &Model, m2: &Model, c: &Change| {
        if full {
            return c.name.clone();
        }
        let id = m1
            .names
            .iter()
            .position(|n| *n == c.name)
            .map(|i| (m1, i))
            .or_else(|| m2.names.iter().position(|n| *n == c.name).map(|i| (m2, i)));
        id.map_or(c.name.clone(), |(m, i)| m.short_id(i as u32).to_owned())
    };
    if out.json {
        let rows = |v: &[Change]| {
            v.iter().take(top).map(|c| json!({"name": c.name, "before_us": us(c.a), "after_us": us(c.b), "change_us": us(c.b - c.a), "calls_before": c.calls_a, "calls_after": c.calls_b})).collect::<Vec<_>>()
        };
        return out.print_json(&json!({
            "unit": unit, "steps": [x.steps, y.steps],
            "time_us": [us(x.span), us(y.span)],
            "gpu_busy": [x.busy, y.busy],
            "compute_us": [us(s(x.mix.0, x.scale)), us(s(y.mix.0, y.scale))],
            "comm_us": [us(s(x.mix.1, x.scale)), us(s(y.mix.1, y.scale))],
            "memory_us": [us(s(x.mix.2, x.scale)), us(s(y.mix.2, y.scale))],
            "launches": [x.launches as f64 * x.scale, y.launches as f64 * y.scale],
            "cpu_wait_us": [us(s(x.wait, x.scale)), us(s(y.wait, y.scale))],
            "kernels": rows(&kernels), "ops_by_self": rows(&ops),
        }));
    }
    let ui = &out.ui;
    let file = |p: &Path| p.file_name().map_or(p.display().to_string(), |n| n.to_string_lossy().into_owned());
    println!("{} {} {}", ui.bold(&file(pa)), ui.dim("→"), ui.bold(&file(pb)));
    if per_step {
        println!("{}", ui.dim(&format!("per step: {} steps before, {} after; per-step times are of the ProfilerSteps", x.steps, y.steps)));
    } else if !total {
        println!("{}", ui.dim("totals: one of the traces has no ProfilerSteps to divide by"));
    }
    println!();
    // Lower is better for all of these but GPU busy.
    let change = |a: i64, b: i64| -> Cell {
        let d = b - a;
        let rel = if a != 0 { format!(" ({}{})", if d >= 0 { "+" } else { "" }, pct(d as f64 / a as f64)) } else { String::new() };
        Cell(
            format!("{}{rel}", delta(d)),
            if d < 0 {
                GREEN
            } else if d > 0 {
                RED
            } else {
                DIM
            },
        )
    };
    println!("{}", ui.heading("Overall", unit));
    let mut t = Table::new(vec![left(""), right("before"), right("after"), left("change")]);
    t.row(vec![
        if per_step { "step time" } else { "trace length" }.into(),
        time(x.span).into(),
        time(y.span).into(),
        change(x.span, y.span),
    ]);
    let busy_change = y.busy - x.busy;
    t.row(vec![
        "GPU busy".into(),
        pct(x.busy).into(),
        pct(y.busy).into(),
        Cell(
            format!("{}{:.1} points", if busy_change >= 0.0 { "+" } else { "" }, busy_change * 100.0),
            if busy_change > 0.0 {
                GREEN
            } else if busy_change < 0.0 {
                RED
            } else {
                DIM
            },
        ),
    ]);
    for (label, va, vb) in [
        ("GPU compute", x.mix.0, y.mix.0),
        ("GPU communication", x.mix.1, y.mix.1),
        ("GPU copies", x.mix.2, y.mix.2),
        ("CPU waiting for GPU", x.wait, y.wait),
    ] {
        let (va, vb) = (s(va, x.scale), s(vb, y.scale));
        if va == 0 && vb == 0 {
            continue;
        }
        t.row(vec![label.into(), time(va).into(), time(vb).into(), change(va, vb)]);
    }
    let (la, lb) = (x.launches as f64 * x.scale, y.launches as f64 * y.scale);
    t.row(vec![
        "kernels launched".into(),
        format!("{la:.0}").into(),
        format!("{lb:.0}").into(),
        Cell(
            format!("{:+.0}", lb - la),
            if lb < la {
                GREEN
            } else if lb > la {
                RED
            } else {
                DIM
            },
        ),
    ]);
    print!("{}", t.render(ui, 2));

    for (title, rows) in [("GPU kernels that changed most", &kernels), ("CPU ops that changed most, by self time", &ops)] {
        println!("\n{}", ui.heading(title, unit));
        let mut t = Table::new(vec![right("before"), right("after"), left("change"), right("calls"), left("name")]);
        for c in rows.iter().take(top).filter(|c| c.a != c.b) {
            let calls = if (c.calls_a - c.calls_b).abs() < 0.05 {
                format!("{:.0}", c.calls_b)
            } else {
                format!("{:.0}→{:.0}", c.calls_a, c.calls_b)
            };
            let tag = if c.a == 0 {
                " (new)"
            } else if c.b == 0 {
                " (gone)"
            } else {
                ""
            };
            t.row(vec![time(c.a).into(), time(c.b).into(), change(c.a, c.b), calls.into(), format!("{}{tag}", name(a, b, c)).into()]);
        }
        print!("{}", t.render(ui, 2));
    }
    Ok(())
}
