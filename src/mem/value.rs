//! What a snapshot file decodes to, before it is read as a snapshot: dicts,
//! lists, strings and numbers, as Python wrote them.
//!
//! The values live in an arena and refer to each other by index. Pickle shares
//! objects through its memo (a stack frame dict is written once and referred
//! to at every use), and the arena keeps that sharing: the same frame is the
//! same index, which is how stacks are told apart by identity, as memory viz
//! does.
//!
//! Numbers follow JavaScript's rules where they reach the output, because the
//! web viewer reads the same files with JavaScript and both must print the same.

use std::fmt::Write as _;

use crate::mem::fx::FxMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(u32),
    Bytes(u32),
    List(u32),
    Dict(u32),
    Set(u32),
}

impl Eq for Val {}

impl std::hash::Hash for Val {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        std::mem::discriminant(self).hash(h);
        match *self {
            Val::None => {}
            Val::Bool(b) => b.hash(h),
            Val::Int(i) => i.hash(h),
            Val::Float(f) => f.to_bits().hash(h),
            Val::Str(i) | Val::Bytes(i) | Val::List(i) | Val::Dict(i) | Val::Set(i) => i.hash(h),
        }
    }
}

/// The values of one file. A list is a node pointing at its items; a finished
/// list whose items another finished list already has points at the same items
/// (a snapshot writes every event's stack out in full, and a million events
/// have a few hundred distinct stacks). Short strings are kept once each.
#[derive(Default)]
pub struct Arena {
    pub strs: Vec<Box<str>>,
    pub bytes: Vec<Box<[u8]>>,
    /// List items, by storage.
    pub lists: Vec<Vec<Val>>,
    /// List node -> its storage.
    pub list_node: Vec<u32>,
    /// Storage that other lists may point at: copied before it is changed.
    shared: Vec<bool>,
    interned: FxMap<Box<[Val]>, u32>,
    str_of: FxMap<Box<[u8]>, u32>,
    pub dicts: Vec<Vec<(Val, Val)>>,
    pub sets: Vec<Vec<Val>>,
}

/// Strings longer than this are kept as written; shorter ones once each.
const INTERN_STR: usize = 128;

impl Arena {
    pub fn str(&mut self, s: &str) -> Val {
        if s.len() <= INTERN_STR {
            if let Some(&i) = self.str_of.get(s.as_bytes()) {
                return Val::Str(i);
            }
            self.str_of.insert(s.as_bytes().into(), self.strs.len() as u32);
        }
        self.strs.push(s.into());
        Val::Str(self.strs.len() as u32 - 1)
    }
    /// A string from raw bytes (pickle's), decoded as UTF-8 with replacement.
    pub fn str_bytes(&mut self, b: &[u8]) -> Val {
        if b.len() <= INTERN_STR
            && let Some(&i) = self.str_of.get(b)
        {
            return Val::Str(i);
        }
        let s = String::from_utf8_lossy(b);
        self.str(&s)
    }
    pub fn list(&mut self, v: Vec<Val>) -> Val {
        self.lists.push(v);
        self.shared.push(false);
        self.list_node.push(self.lists.len() as u32 - 1);
        Val::List(self.list_node.len() as u32 - 1)
    }
    /// The storage behind a list node, copied first if others share it.
    fn own(&mut self, node: u32) -> usize {
        let st = self.list_node[node as usize] as usize;
        if !self.shared[st] {
            return st;
        }
        let copy = self.lists[st].clone();
        self.lists.push(copy);
        self.shared.push(false);
        self.list_node[node as usize] = self.lists.len() as u32 - 1;
        self.lists.len() - 1
    }
    pub fn push(&mut self, node: u32, v: Val) {
        let st = self.own(node);
        self.lists[st].push(v);
    }
    /// APPENDS. Pickle writes a list in batches of 1000, so a first batch
    /// shorter than that is the whole list: it is finished, and shared with
    /// any list already holding the same items.
    pub fn extend(&mut self, node: u32, items: &[Val]) {
        let st = self.own(node);
        let fresh = self.lists[st].is_empty();
        if fresh && items.len() < 1000 {
            if let Some(&other) = self.interned.get(items) {
                self.list_node[node as usize] = other;
                return;
            }
            self.lists[st].extend_from_slice(items);
            self.interned.insert(items.into(), st as u32);
            self.shared[st] = true;
            return;
        }
        self.lists[st].extend_from_slice(items);
    }

    /// Whether a string is kept once (so two of them differ if their ids do).
    pub fn is_interned(&self, v: Val) -> bool {
        matches!(v, Val::Str(i) if self.strs[i as usize].len() <= INTERN_STR)
    }
    pub fn dict(&mut self, v: Vec<(Val, Val)>) -> Val {
        self.dicts.push(v);
        Val::Dict(self.dicts.len() as u32 - 1)
    }
    /// Which storage a list node's items are in.
    pub fn storage(&self, v: Val) -> Option<u32> {
        match v {
            Val::List(n) => Some(self.list_node[n as usize]),
            _ => None,
        }
    }

    pub fn as_str(&self, v: Val) -> Option<&str> {
        match v {
            Val::Str(i) => Some(&self.strs[i as usize]),
            _ => None,
        }
    }
    /// A number, as JavaScript holds it.
    pub fn num(&self, v: Val) -> Option<f64> {
        match v {
            Val::Int(i) => Some(i as f64),
            Val::Float(f) => Some(f),
            _ => None,
        }
    }
    /// A whole number: an int, or a float that is one.
    pub fn int(&self, v: Val) -> Option<i64> {
        match v {
            Val::Int(i) => Some(i),
            Val::Float(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Some(f as i64),
            _ => None,
        }
    }
    pub fn items(&self, v: Val) -> &[Val] {
        match v {
            Val::List(n) => &self.lists[self.list_node[n as usize] as usize],
            _ => &[],
        }
    }
    pub fn entries(&self, v: Val) -> &[(Val, Val)] {
        match v {
            Val::Dict(i) => &self.dicts[i as usize],
            _ => &[],
        }
    }
    /// `d[key]`, for a dict whose keys are strings.
    pub fn get(&self, d: Val, key: &str) -> Option<Val> {
        self.entries(d).iter().rev().find(|(k, _)| self.as_str(*k) == Some(key)).map(|(_, v)| *v)
    }
    /// Whether a value is JavaScript's `null` or `undefined`.
    pub fn is_nullish(v: Option<Val>) -> bool {
        matches!(v, None | Some(Val::None))
    }

    /// `JSON.stringify(v)`, as JavaScript writes it: no spaces, keys in order.
    pub fn to_json(&self, v: Val) -> String {
        let mut s = String::new();
        self.write_json(v, &mut s);
        s
    }
    fn write_json(&self, v: Val, out: &mut String) {
        match v {
            Val::None => out.push_str("null"),
            Val::Bool(b) => out.push_str(if b { "true" } else { "false" }),
            Val::Int(_) | Val::Float(_) => {
                let f = self.num(v).unwrap();
                if f.is_finite() { out.push_str(&js_num(f)) } else { out.push_str("null") }
            }
            Val::Str(_) => json_str(self.as_str(v).unwrap(), out),
            // A Uint8Array stringifies as an object of its indices.
            Val::Bytes(i) => {
                out.push('{');
                for (k, b) in self.bytes[i as usize].iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "\"{k}\":{b}");
                }
                out.push('}');
            }
            Val::Set(_) => out.push_str("{}"),
            Val::List(_) => {
                out.push('[');
                for (k, x) in self.items(v).iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    self.write_json(*x, out);
                }
                out.push(']');
            }
            Val::Dict(i) => {
                out.push('{');
                for (k, (key, x)) in self.dicts[i as usize].iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    json_str(&self.key_string(*key), out);
                    out.push(':');
                    self.write_json(*x, out);
                }
                out.push('}');
            }
        }
    }

    /// A dict key as JavaScript sees it: object keys are strings.
    pub fn key_string(&self, k: Val) -> String {
        self.js_string(k)
    }

    /// `String(v)`.
    pub fn js_string(&self, v: Val) -> String {
        match v {
            Val::None => "null".into(),
            Val::Bool(b) => b.to_string(),
            Val::Int(_) | Val::Float(_) => js_num(self.num(v).unwrap()),
            Val::Str(_) => self.as_str(v).unwrap().to_owned(),
            Val::Bytes(i) => self.bytes[i as usize].iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
            Val::List(i) => self.lists[i as usize]
                .iter()
                .map(|x| if *x == Val::None { String::new() } else { self.js_string(*x) })
                .collect::<Vec<_>>()
                .join(","),
            Val::Dict(_) => "[object Object]".into(),
            Val::Set(_) => "[object Set]".into(),
        }
    }
}

/// A JSON string literal, escaped as JSON.stringify escapes it.
pub fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number as JavaScript prints it: `String(x)`.
pub fn js_num(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return "0".into();
    }
    let a = x.abs();
    if (1e-6..1e21).contains(&a) {
        // Rust prints the shortest decimal that reads back the same, without
        // an exponent, which is what JavaScript does in this range.
        return format!("{x}");
    }
    // Outside it JavaScript writes an exponent: 1e+21, 1.5e-7.
    let s = format!("{x:e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{}", if e >= 0 { "+" } else { "-" }, e.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numbers_print_as_javascript_does() {
        assert_eq!(js_num(2.0), "2");
        assert_eq!(js_num(-3.5), "-3.5");
        assert_eq!(js_num(0.1), "0.1");
        assert_eq!(js_num(1e21), "1e+21");
        assert_eq!(js_num(1.5e-7), "1.5e-7");
        assert_eq!(js_num(123456789012345.0), "123456789012345");
    }
    #[test]
    fn json_is_compact_and_ordered() {
        let mut a = Arena::default();
        let k1 = a.str("phase");
        let v1 = a.str("forward");
        let k2 = a.str("step");
        let d = a.dict(vec![(k1, v1), (k2, Val::Int(2))]);
        assert_eq!(a.to_json(d), r#"{"phase":"forward","step":2}"#);
    }
}
