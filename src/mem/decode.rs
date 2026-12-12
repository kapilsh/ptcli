//! A snapshot file's bytes (from `source`) to a value tree.
//!
//! A snapshot is the dict from `torch.cuda.memory._snapshot()`, written as a
//! pickle (what `_dump_snapshot` does) or as JSON. As in memory viz, the first
//! byte decides: a pickle of protocol 2 or later starts with 0x80, JSON with
//! `{` or `[`.

use anyhow::{Result, bail};

use crate::mem::unpickle::unpickle;
use crate::mem::value::{Arena, Val};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Pickle,
    Json,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Format::Pickle => "pickle",
            Format::Json => "JSON",
        }
    }
}

/// First byte that is not whitespace (or a UTF-8 byte-order mark) is `{` or `[`.
pub fn looks_like_json(buf: &[u8]) -> bool {
    let mut i = 0;
    if buf.starts_with(&[0xef, 0xbb, 0xbf]) {
        i = 3;
    }
    while i < buf.len() && matches!(buf[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i < buf.len() && (buf[i] == b'{' || buf[i] == b'[')
}

/// Decode a snapshot file's bytes. A bare list is a list of segments (what
/// `torch.cuda.memory_snapshot()` returns): a snapshot with no trace.
pub fn decode(buf: &[u8], a: &mut Arena) -> Result<(Val, Format)> {
    if buf.is_empty() {
        bail!("the file is empty");
    }
    let (raw, format) = if looks_like_json(buf) {
        (parse_json(buf, a)?, Format::Json)
    } else {
        match unpickle(buf, a) {
            Ok(v) => (v, Format::Pickle),
            // torch writes pickle protocol 2 or later, which starts with 0x80.
            Err(e) if buf[0] != 0x80 => bail!(
                "this is neither JSON nor a pickle of protocol 2 or later (it starts with {:?}), so not a memory snapshot ({e})",
                String::from_utf8_lossy(&buf[..buf.len().min(16)])
            ),
            Err(e) => return Err(e),
        }
    };
    if let Val::List(_) = raw {
        let k1 = a.str("segments");
        let k2 = a.str("device_traces");
        let empty = a.list(vec![]);
        return Ok((a.dict(vec![(k1, raw), (k2, empty)]), format));
    }
    Ok((raw, format))
}

fn parse_json(buf: &[u8], a: &mut Arena) -> Result<Val> {
    let body = buf.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(buf);
    if std::str::from_utf8(body).is_err() {
        bail!("this looks like JSON, but it is not valid UTF-8 text");
    }
    let v: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            // Python's json.dump writes NaN and Infinity, which JSON does not allow.
            let text = String::from_utf8_lossy(body);
            let re = regex::Regex::new(r"[:,\[]\s*(NaN|-?Infinity)\b").unwrap();
            let hint = if re.is_match(&text) {
                " It contains NaN or Infinity, which Python's json.dump writes but JSON does not allow: save a pickle instead, or replace them before dumping."
            } else {
                ""
            };
            bail!("this looks like JSON, but it does not parse: {e}.{hint}");
        }
    };
    Ok(from_json(&v, a))
}

fn from_json(v: &serde_json::Value, a: &mut Arena) -> Val {
    use serde_json::Value as J;
    match v {
        J::Null => Val::None,
        J::Bool(b) => Val::Bool(*b),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                Val::Int(i)
            } else if let Some(u) = n.as_u64() {
                Val::Float(u as f64)
            } else {
                Val::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        J::String(s) => a.str(s),
        J::Array(xs) => {
            let items = xs.iter().map(|x| from_json(x, a)).collect();
            a.list(items)
        }
        J::Object(m) => {
            let items = m
                .iter()
                .map(|(k, x)| {
                    let k = a.str(k);
                    (k, from_json(x, a))
                })
                .collect();
            a.dict(items)
        }
    }
}
