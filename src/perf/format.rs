//! Numbers as people read them.

const TIB: f64 = 1099511627776.0;
const GIB: f64 = 1073741824.0;
const MIB: f64 = 1048576.0;
const KIB: f64 = 1024.0;

pub fn bytes(n: f64) -> String {
    if n.is_nan() {
        return "--".into();
    }
    let a = n.abs();
    if a >= TIB {
        format!("{:.*} TiB", if a >= 10.0 * TIB { 1 } else { 2 }, n / TIB)
    } else if a >= GIB {
        format!("{:.*} GiB", if a >= 10.0 * GIB { 1 } else { 2 }, n / GIB)
    } else if a >= MIB {
        format!("{:.*} MiB", if a >= 10.0 * MIB { 1 } else { 2 }, n / MIB)
    } else if a >= KIB {
        format!("{:.*} KiB", if a >= 10.0 * KIB { 0 } else { 1 }, n / KIB)
    } else {
        format!("{n} B")
    }
}

pub fn pct(x: f64) -> String {
    if !x.is_finite() {
        return "--".into();
    }
    format!("{:.*}%", if x >= 0.1 || x == 0.0 { 0 } else { 1 }, x * 100.0)
}

pub fn count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Nanoseconds, to three or four figures.
pub fn time(ns: i64) -> String {
    let a = ns.unsigned_abs();
    let fix = |v: f64| {
        format!(
            "{:.*}",
            if v.abs() >= 100.0 {
                0
            } else if v.abs() >= 10.0 {
                1
            } else {
                2
            },
            v
        )
    };
    if a == 0 {
        "0".into()
    } else if a < 1000 {
        format!("{ns} ns")
    } else if a < 1_000_000 {
        format!("{} µs", fix(ns as f64 / 1e3))
    } else if a < 1_000_000_000 {
        format!("{} ms", fix(ns as f64 / 1e6))
    } else {
        format!("{} s", fix(ns as f64 / 1e9))
    }
}

/// A signed change in time: +1.20 ms.
pub fn delta(ns: i64) -> String {
    if ns == 0 {
        "0".into()
    } else if ns > 0 {
        format!("+{}", time(ns))
    } else {
        format!("-{}", time(-ns))
    }
}

/// Parses a time like 12ms, 3.5s, 200us, 40ns or 1500 (µs, as the profiler counts).
pub fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim();
    let split = s.find(|c: char| c.is_ascii_alphabetic() || c == 'µ').unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let v: f64 = num.trim().parse().ok()?;
    let mul = match unit.trim() {
        "ns" => 1.0,
        "" | "us" | "µs" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        _ => return None,
    };
    Some((v * mul).round() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats() {
        assert_eq!(bytes(2f64.powi(45)), "32.0 TiB");
        assert_eq!(time(1_234_567), "1.23 ms");
        assert_eq!(time(999), "999 ns");
        assert_eq!(count(1234567), "1,234,567");
        assert_eq!(parse_time("1.5ms"), Some(1_500_000));
        assert_eq!(parse_time("20"), Some(20_000));
        assert_eq!(pct(0.0512), "5.1%");
    }
}
