//! Numbers as people read memory, written exactly as memory viz writes them
//! (its `src/lib/format.js`), down to how a tie rounds.

const KIB: f64 = 1024.0;
const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// JavaScript's `x.toFixed(digits)`. Rust rounds an exact tie to even, and
/// JavaScript away from zero: 1.125 is "1.13" there and "1.12" here.
pub fn to_fixed(x: f64, digits: usize) -> String {
    if !x.is_finite() {
        return crate::mem::value::js_num(x);
    }
    let plain = format!("{x:.digits$}");
    // A tie is exact in binary, so its full expansion ends in 5 then zeros.
    let long = format!("{:.*}", digits + 60, x.abs());
    let tail = &long[long.len() - 60..];
    if tail.starts_with('5') && tail[1..].bytes().all(|b| b == b'0') {
        let scale = 10f64.powi(digits as i32);
        let up = (x.abs() * scale).floor() + 1.0;
        let v = up / scale;
        let s = format!("{v:.digits$}");
        return if x < 0.0 { format!("-{s}") } else { s };
    }
    if plain.starts_with('-') && plain[1..].bytes().all(|b| b == b'0' || b == b'.') {
        // JavaScript writes -0.001.toFixed(1) as "-0.0"; so does Rust. Keep it.
        return plain;
    }
    plain
}

/// Bytes, in the units people read memory in.
pub fn bytes(n: i64) -> String {
    let x = n as f64;
    let a = x.abs();
    if a >= GIB {
        format!("{} GiB", to_fixed(x / GIB, if a >= 10.0 * GIB { 1 } else { 2 }))
    } else if a >= MIB {
        format!("{} MiB", to_fixed(x / MIB, if a >= 10.0 * MIB { 1 } else { 2 }))
    } else if a >= KIB {
        format!("{} KiB", to_fixed(x / KIB, if a >= 10.0 * KIB { 0 } else { 1 }))
    } else {
        format!("{n} B")
    }
}

/// A share as a percentage: two figures, one decimal under 10%.
pub fn pct(x: f64) -> String {
    if !x.is_finite() {
        return "--".into();
    }
    format!("{}%", to_fixed(x * 100.0, if x >= 0.1 { 0 } else { 1 }))
}

pub fn count(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

/// Addresses are compared by eye far more often than read, so hex.
pub fn addr(a: i64) -> String {
    format!("0x{a:x}")
}

/// Microseconds from the start of the trace.
pub fn duration(us: f64) -> String {
    if !us.is_finite() {
        return "--".into();
    }
    if us.abs() < 1000.0 {
        format!("{} us", to_fixed(us, 0))
    } else if us.abs() < 1e6 {
        format!("{} ms", to_fixed(us / 1000.0, 1))
    } else {
        format!("{} s", to_fixed(us / 1e6, 2))
    }
}

/// Parses a size like 64MiB, 1.5GB, 512k or 4096 (bytes).
pub fn parse_bytes(s: &str) -> Option<i64> {
    let s = s.trim();
    let split = s.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(s.len());
    let (num, unit) = s.split_at(split);
    let v: f64 = num.trim().parse().ok()?;
    let mul = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1.0,
        "k" | "kb" | "kib" => KIB,
        "m" | "mb" | "mib" => MIB,
        "g" | "gb" | "gib" => GIB,
        _ => return None,
    };
    Some((v * mul).round() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_round_up_as_in_javascript() {
        assert_eq!(to_fixed(1.125, 2), "1.13");
        assert_eq!(to_fixed(0.5, 0), "1");
        assert_eq!(to_fixed(2.5, 0), "3");
        assert_eq!(to_fixed(1.005, 2), "1.00"); // 1.005 is 1.00499999... in binary
        assert_eq!(to_fixed(-1.125, 2), "-1.13");
    }
    #[test]
    fn formats() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.5 KiB");
        assert_eq!(bytes(20 * 1024 * 1024), "20.0 MiB");
        assert_eq!(bytes(3 * 1024 * 1024 * 1024 / 2), "1.50 GiB");
        assert_eq!(pct(0.0512), "5.1%");
        assert_eq!(pct(0.5), "50%");
        assert_eq!(count(1234567), "1,234,567");
        assert_eq!(addr(255), "0xff");
        assert_eq!(parse_bytes("64MiB"), Some(64 << 20));
        assert_eq!(parse_bytes("1.5g"), Some(3 << 29));
    }
}
