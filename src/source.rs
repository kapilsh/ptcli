//! Opening a file: undo the compression, and tell a profiler trace from a memory
//! snapshot. A plain file is mapped, not read, so a 3 GB trace costs no copy; a
//! compressed one is unpacked into memory once.

use std::fs::File;
use std::io::{Cursor, Read};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};

pub enum Bytes {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Mapped(m) => m,
            Bytes::Owned(v) => v,
        }
    }
}

const GZIP: &[u8] = &[0x1f, 0x8b];
const ZSTD: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];
const ZIP: &[u8] = b"PK\x03\x04";

type Stream = Box<dyn Read + Send>;

/// A stream `peek` has read the start of, with that start put back in front.
static PEEKED: Mutex<Option<(PathBuf, Stream)>> = Mutex::new(None);

enum Opened {
    File(File, u64),
    /// Standard input ("-"), a pipe or a FIFO: it can be read once.
    Stream(Stream),
}

fn open(path: &Path) -> Result<Opened> {
    if path.as_os_str() == "-" {
        return Ok(Opened::Stream(Box::new(std::io::stdin())));
    }
    let f = File::open(path).context("cannot open it")?;
    let meta = f.metadata().context("cannot open it")?;
    if meta.is_dir() {
        bail!("this is a directory, not a file");
    }
    Ok(if meta.is_file() { Opened::File(f, meta.len()) } else { Opened::Stream(Box::new(f)) })
}

/// The file's bytes, unpacked. "-" reads standard input.
pub fn read(path: &Path) -> Result<Bytes> {
    let peeked = PEEKED.lock().unwrap().take_if(|(p, _)| p == path).map(|(_, s)| Opened::Stream(s));
    let raw = match peeked.map_or_else(|| open(path), Ok)? {
        Opened::Stream(mut s) => {
            let mut v = vec![];
            s.read_to_end(&mut v).context("cannot read it")?;
            Bytes::Owned(v)
        }
        // An empty file cannot be mapped.
        Opened::File(_, 0) => Bytes::Owned(vec![]),
        Opened::File(f, _) => {
            // SAFETY: the file is only read, and one being rewritten under us is the
            // same hazard as with any reader.
            let m = unsafe { memmap2::Mmap::map(&f) }.context("cannot map it")?;
            #[cfg(unix)]
            let _ = m.advise(memmap2::Advice::Sequential);
            Bytes::Mapped(m)
        }
    };
    let bytes = if raw.starts_with(GZIP) {
        Bytes::Owned(gunzip(&raw)?)
    } else if raw.starts_with(ZSTD) {
        Bytes::Owned(zstd::decode_all(&raw[..]).context("the zstd stream is damaged")?)
    } else if raw.starts_with(ZIP) {
        bail!("this is a .zip archive; extract the file inside it first")
    } else {
        raw
    };
    if bytes.is_empty() {
        bail!("the file is empty");
    }
    Ok(bytes)
}

fn gunzip(raw: &[u8]) -> Result<Vec<u8>> {
    // The last four bytes are the size unpacked, modulo 4 GiB: a fair first guess, but
    // only the file's word for it, so no more than gzip can pack (about 1000 to 1).
    let hint = raw.last_chunk().map_or(0, |n| u32::from_le_bytes(*n) as usize).min(raw.len().saturating_mul(1032));
    let mut out = Vec::with_capacity(hint.max(raw.len() * 4) + 1024);
    flate2::read::MultiGzDecoder::new(raw).read_to_end(&mut out).context("the gzip stream is damaged")?;
    Ok(out)
}

/// What a file holds, and so which of the two models reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// What torch.profiler (or cuspy) writes: `perf`.
    Trace,
    /// What torch.cuda.memory._dump_snapshot() writes: `mem`.
    Snapshot,
}

/// How much of a file `kind` looks at.
const HEAD: usize = 64 << 10;

/// What a file holds, from its start: None if that does not say. However big the
/// file, this reads 64 KB of it. What it reads of a stream, `read` gives back.
pub fn peek(path: &Path) -> Result<Option<Kind>> {
    let mut raw = vec![];
    match open(path)? {
        Opened::File(f, _) => _ = f.take(HEAD as u64).read_to_end(&mut raw).context("cannot read it")?,
        Opened::Stream(mut s) => {
            s.by_ref().take(HEAD as u64).read_to_end(&mut raw).context("cannot read it")?;
            *PEEKED.lock().unwrap() = Some((path.to_owned(), Box::new(Cursor::new(raw.clone()).chain(s))));
        }
    }
    // Cut short, a compressed stream ends in an error; what came before it is good.
    let mut head = vec![];
    if raw.starts_with(GZIP) {
        _ = flate2::read::MultiGzDecoder::new(&raw[..]).take(HEAD as u64).read_to_end(&mut head);
    } else if raw.starts_with(ZSTD) {
        _ = zstd::Decoder::new(&raw[..]).map(|d| d.take(HEAD as u64).read_to_end(&mut head));
    } else {
        head = raw;
    }
    Ok(kind(&head))
}

/// What (unpacked) bytes hold, from the first 64 KB: None unless they are sure to be
/// one or the other, so a file can be refused on this.
pub fn kind(bytes: &[u8]) -> Option<Kind> {
    use crate::perf::sniff;
    if let [0x80, 2..=5, ..] = bytes {
        return Some(Kind::Snapshot);
    }
    match sniff::sniff(bytes)? {
        sniff::Format::Pftrace => Some(Kind::Trace),
        sniff::Format::Json => outer_keys(&bytes[..bytes.len().min(HEAD)]).into_iter().find_map(|k| match k {
            b"traceEvents" | b"schemaVersion" | b"deviceProperties" | b"displayTimeUnit" | b"ph" => Some(Kind::Trace),
            b"segments" | b"device_traces" | b"allocator_settings" | b"segment_type" | b"total_size" => Some(Kind::Snapshot),
            _ => None,
        }),
    }
}

/// The keys of a JSON object, or of the objects in a JSON list, as far as the text goes.
fn outer_keys(text: &[u8]) -> Vec<&[u8]> {
    let mut keys = vec![];
    let (mut depth, mut at, mut i) = (0, 0, 0);
    while i < text.len() {
        match text[i] {
            b'{' | b'[' => {
                if depth == 0 {
                    at = if text[i] == b'{' { 1 } else { 2 };
                }
                depth += 1;
            }
            b'}' | b']' => depth -= 1,
            b'"' => {
                let start = i + 1;
                i = start;
                while i < text.len() && text[i] != b'"' {
                    i += if text[i] == b'\\' { 2 } else { 1 };
                }
                let after = text.get(i + 1..).unwrap_or_default().iter().find(|c| !c.is_ascii_whitespace());
                if depth == at && after == Some(&b':') {
                    keys.push(&text[start..i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_and_a_snapshot_are_told_apart() {
        let is = |s: &str| kind(s.as_bytes());
        assert_eq!(is(r#"{"schemaVersion": 1, "traceEvents": ["#), Some(Kind::Trace));
        assert_eq!(is(" \n{ \"mine\": {\"segments\": []}, \"traceEvents\" : []}"), Some(Kind::Trace));
        assert_eq!(is(r#"[{"args": {"segments": 1, "total_size": 2}, "ph": "X"}]"#), Some(Kind::Trace));
        assert_eq!(is(r#"{"segments": [{"ph": 1}], "device_traces": []}"#), Some(Kind::Snapshot));
        assert_eq!(is(r#"[{"address": 1, "total_size": 2097152}]"#), Some(Kind::Snapshot));
        assert_eq!(is(r#"{"note": "\"segments\": ", "x": "traceEvents", "y": ["ph"]}"#), None);
        assert_eq!(is(r#"{"cut short\"#), None);
        assert_eq!(is("[]"), None);
        assert_eq!(is("hello"), None);
        assert_eq!(is(""), None);
        assert_eq!(kind(&[0x80, 4, 0x95]), Some(Kind::Snapshot));
        assert_eq!(kind(&[0x0a, 0x10, 0x08]), Some(Kind::Trace));
    }
}
