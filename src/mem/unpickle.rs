//! A pickle reader for PyTorch memory snapshots, and nothing more.
//!
//! `torch.cuda.memory._dump_snapshot()` writes `pickle.dump(snapshot, f)`, and a
//! snapshot is only dicts, lists, tuples, strings, ints, floats and bools. So
//! only the value opcodes are read. GLOBAL, REDUCE, BUILD and the rest, which
//! import modules and call them, are refused by name: there is no code path
//! that builds an object, so a hostile file has nothing to reach.
//!
//! A port of memory viz's `src/lib/unpickle.js`, held to the same fixtures:
//! Python's own `pickle` and `json` of the same values (tests/mem_unpickle.rs).

use anyhow::{Result, bail};

use crate::mem::value::{Arena, Val};

const UNSAFE: &[u8] = &[0x63, 0x93, 0x52, 0x62, 0x6f, 0x81, 0x92]; // GLOBAL STACK_GLOBAL REDUCE BUILD OBJ NEWOBJ NEWOBJ_EX

pub fn unpickle(buf: &[u8], a: &mut Arena) -> Result<Val> {
    let len = buf.len();
    let mut stack: Vec<Val> = Vec::with_capacity(256);
    let mut marks: Vec<usize> = vec![];
    let mut memo: Vec<Option<Val>> = vec![];
    let mut memo_count = 0usize;
    let mut i = 0usize;

    macro_rules! need {
        ($n:expr) => {{
            let n = $n as usize;
            if i + n > len {
                bail!("truncated pickle: wanted {} bytes at {}, have {}", n, i, len - i);
            }
        }};
    }
    macro_rules! u8_ {
        () => {{
            need!(1);
            i += 1;
            buf[i - 1]
        }};
    }
    macro_rules! u16_ {
        () => {{
            need!(2);
            i += 2;
            u16::from_le_bytes([buf[i - 2], buf[i - 1]])
        }};
    }
    macro_rules! u32_ {
        () => {{
            need!(4);
            i += 4;
            u32::from_le_bytes(buf[i - 4..i].try_into().unwrap())
        }};
    }
    macro_rules! u64_ {
        () => {{
            need!(8);
            i += 8;
            u64::from_le_bytes(buf[i - 8..i].try_into().unwrap())
        }};
    }
    macro_rules! mark {
        () => {{
            match marks.pop() {
                Some(m) => m,
                None => bail!("no MARK on the stack at byte {}", i),
            }
        }};
    }
    macro_rules! pop {
        () => {{
            match stack.pop() {
                Some(v) => v,
                None => bail!("pickle stack underflow at byte {}", i),
            }
        }};
    }

    let memo_get = |memo: &Vec<Option<Val>>, k: usize, i: usize| -> Result<Val> {
        match memo.get(k).copied().flatten() {
            Some(v) => Ok(v),
            None => bail!("memo miss for key {k} at byte {i}"),
        }
    };

    while i < len {
        let op = buf[i];
        i += 1;
        match op {
            0x68 => {
                // BINGET
                let k = u8_!() as usize;
                let v = memo_get(&memo, k, i)?;
                stack.push(v);
            }
            0x6a => {
                // LONG_BINGET
                let k = u32_!() as usize;
                let v = memo_get(&memo, k, i)?;
                stack.push(v);
            }
            0x94 => {
                // MEMOIZE
                if stack.is_empty() {
                    bail!("MEMOIZE on an empty stack at byte {}", i - 1);
                }
                let k = memo_count;
                memo_put(&mut memo, &mut memo_count, k, &stack, i)?;
            }
            0x71 => {
                let k = u8_!() as usize;
                memo_put(&mut memo, &mut memo_count, k, &stack, i)?;
            }
            0x72 => {
                let k = u32_!() as usize;
                memo_put(&mut memo, &mut memo_count, k, &stack, i)?;
            }
            0x28 => marks.push(stack.len()), // MARK
            0x7d => {
                let d = a.dict(vec![]);
                stack.push(d)
            }
            0x5d | 0x29 => {
                let l = a.list(vec![]);
                stack.push(l)
            }
            0x8f => {
                a.sets.push(vec![]);
                stack.push(Val::Set(a.sets.len() as u32 - 1))
            }
            0x75 => {
                // SETITEMS
                let m = mark!();
                if m == 0 {
                    bail!("SETITEMS with nothing to set into at byte {i}");
                }
                let Val::Dict(d) = stack[m - 1] else { bail!("SETITEMS on something that is not a dict at byte {i}") };
                a.dicts[d as usize].reserve((stack.len() - m) / 2);
                let mut k = m;
                while k + 1 < stack.len() {
                    set_item(a, d, stack[k], stack[k + 1]);
                    k += 2;
                }
                stack.truncate(m);
            }
            0x65 => {
                // APPENDS
                let m = mark!();
                if m == 0 {
                    bail!("APPENDS with nothing to append to at byte {i}");
                }
                let Val::List(l) = stack[m - 1] else { bail!("APPENDS on something that is not a list at byte {i}") };
                a.extend(l, &stack[m..]);
                stack.truncate(m);
            }
            0x64 => {
                // DICT
                let m = mark!();
                let d = a.dict(vec![]);
                let Val::Dict(di) = d else { unreachable!() };
                let mut k = m;
                while k + 1 < stack.len() {
                    set_item(a, di, stack[k], stack[k + 1]);
                    k += 2;
                }
                stack.truncate(m);
                stack.push(d);
            }
            0x73 => {
                // SETITEM
                let v = pop!();
                let k = pop!();
                let Some(Val::Dict(d)) = stack.last().copied() else { bail!("SETITEM on something that is not a dict at byte {i}") };
                set_item(a, d, k, v);
            }
            0x61 => {
                // APPEND
                let v = pop!();
                let Some(Val::List(l)) = stack.last().copied() else { bail!("APPEND on something that is not a list at byte {i}") };
                a.push(l, v);
            }
            0x90 => {
                // ADDITEMS
                let m = mark!();
                if m == 0 {
                    bail!("ADDITEMS with nothing to add to at byte {i}");
                }
                let Val::Set(s) = stack[m - 1] else { bail!("ADDITEMS on something that is not a set at byte {i}") };
                let items: Vec<Val> = stack.drain(m..).collect();
                for x in items {
                    if !a.sets[s as usize].contains(&x) {
                        a.sets[s as usize].push(x);
                    }
                }
            }
            0x6c | 0x74 => {
                // LIST, TUPLE
                let m = mark!();
                let items: Vec<Val> = stack.drain(m..).collect();
                let l = a.list(items);
                stack.push(l);
            }
            0x91 => {
                // FROZENSET
                let m = mark!();
                let mut items: Vec<Val> = vec![];
                for x in stack.drain(m..) {
                    if !items.contains(&x) {
                        items.push(x);
                    }
                }
                a.sets.push(items);
                stack.push(Val::Set(a.sets.len() as u32 - 1));
            }
            0x85 => {
                let x = pop!();
                let l = a.list(vec![x]);
                stack.push(l);
            }
            0x86 => {
                let y = pop!();
                let x = pop!();
                let l = a.list(vec![x, y]);
                stack.push(l);
            }
            0x87 => {
                let z = pop!();
                let y = pop!();
                let x = pop!();
                let l = a.list(vec![x, y, z]);
                stack.push(l);
            }
            0x4b => {
                let v = u8_!();
                stack.push(Val::Int(v as i64))
            }
            0x4d => {
                let v = u16_!();
                stack.push(Val::Int(v as i64))
            }
            0x4a => {
                let v = u32_!();
                stack.push(Val::Int(v as i32 as i64))
            }
            0x8a => {
                let n = u8_!() as usize;
                need!(n);
                stack.push(long_n(&buf[i..i + n]));
                i += n;
            }
            0x8b => {
                let n = u32_!() as usize;
                need!(n);
                stack.push(long_n(&buf[i..i + n]));
                i += n;
            }
            0x47 => {
                // BINFLOAT, big-endian
                need!(8);
                let v = f64::from_be_bytes(buf[i..i + 8].try_into().unwrap());
                i += 8;
                stack.push(Val::Float(v));
            }
            0x8c | 0x58 | 0x8d => {
                let n = match op {
                    0x8c => u8_!() as usize,
                    0x58 => u32_!() as usize,
                    _ => u64_!() as usize,
                };
                need!(n);
                let v = a.str_bytes(&buf[i..i + n]);
                i += n;
                stack.push(v);
            }
            0x43 | 0x42 | 0x8e | 0x96 => {
                let n = match op {
                    0x43 => u8_!() as usize,
                    0x42 => u32_!() as usize,
                    _ => u64_!() as usize,
                };
                need!(n);
                a.bytes.push(buf[i..i + n].into());
                i += n;
                stack.push(Val::Bytes(a.bytes.len() as u32 - 1));
            }
            0x4e => stack.push(Val::None),
            0x88 => stack.push(Val::Bool(true)),
            0x89 => stack.push(Val::Bool(false)),
            0x95 => {
                // FRAME: a size hint; the whole buffer is already here.
                let _ = u64_!();
            }
            0x80 => {
                let p = u8_!();
                if p > 5 {
                    bail!("pickle protocol {p} is newer than 5");
                }
            }
            0x2e => {
                // STOP
                if stack.len() != 1 {
                    bail!("STOP with {} values on the stack, expected 1", stack.len());
                }
                return Ok(stack[0]);
            }
            _ => {
                if UNSAFE.contains(&op) {
                    bail!(
                        "pickle opcode 0x{op:x} at byte {} builds a Python object. This file is not a plain memory snapshot, and torchcli will not execute it.",
                        i - 1
                    );
                }
                bail!("unsupported pickle opcode 0x{op:x} at byte {}", i - 1);
            }
        }
    }
    bail!("truncated pickle: ended at byte {len} without a STOP")
}

/// `memo[k] = top of stack`. `count` is Python's len(memo), which MEMOIZE
/// uses as the next key; it differs from memo.len() only if BINPUT left holes.
fn memo_put(memo: &mut Vec<Option<Val>>, count: &mut usize, k: usize, stack: &[Val], i: usize) -> Result<()> {
    let Some(&top) = stack.last() else { bail!("memoizing an empty stack at byte {i}") };
    if k >= memo.len() {
        memo.resize(k + 1, None);
    }
    if memo[k].is_none() {
        *count += 1;
    }
    memo[k] = Some(top);
    Ok(())
}

/// `d[k] = v`: a key already there keeps its place and takes the new value.
fn set_item(a: &mut Arena, d: u32, k: Val, v: Val) {
    let at = {
        let entries = &a.dicts[d as usize];
        entries.iter().position(|(x, _)| same_key(a, *x, k))
    };
    match at {
        Some(p) => a.dicts[d as usize][p].1 = v,
        None => a.dicts[d as usize].push((k, v)),
    }
}

fn same_key(a: &Arena, x: Val, y: Val) -> bool {
    if x == y {
        return true;
    }
    if a.is_interned(x) && a.is_interned(y) {
        return false;
    }
    match (x, y) {
        (Val::Str(_), Val::Str(_)) => a.as_str(x) == a.as_str(y),
        _ => a.key_string(x) == a.key_string(y),
    }
}

/// Little-endian two's-complement integer of any width (LONG1, LONG4). Wider
/// than 64 bits it becomes a float, as JavaScript's Number would hold it.
fn long_n(b: &[u8]) -> Val {
    let n = b.len();
    if n == 0 {
        return Val::Int(0);
    }
    if n <= 8 {
        let mut v: u64 = 0;
        for k in (0..n).rev() {
            v = (v << 8) | b[k] as u64;
        }
        let neg = b[n - 1] & 0x80 != 0;
        let v = if n < 8 && neg { (v | (!0u64 << (8 * n))) as i64 } else { v as i64 };
        return Val::Int(v);
    }
    let neg = b[n - 1] & 0x80 != 0;
    let mut v = 0f64;
    for k in (0..n).rev() {
        v = v * 256.0 + b[k] as f64;
    }
    if neg {
        v -= 2f64.powi(8 * n as i32);
    }
    Val::Float(v)
}
