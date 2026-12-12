//! Which of the two trace formats a file is in.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Json,
    Pftrace,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Format::Json => "json",
            Format::Pftrace => "pftrace",
        }
    }
}

/// 'json', 'pftrace', or None, from the first bytes of the (unpacked) trace.
pub fn sniff(bytes: &[u8]) -> Option<Format> {
    // A pftrace starts with 0x0a, which is also a newline, so JSON has to look
    // like JSON for more than its first character.
    let mut p = if bytes.starts_with(&[0xef, 0xbb, 0xbf]) { 3 } else { 0 };
    let ws = |p: &mut usize| {
        while *p < bytes.len().min(256) && bytes[*p].is_ascii_whitespace() {
            *p += 1
        }
    };
    ws(&mut p);
    let at = |p: usize| bytes.get(p).copied().unwrap_or(0);
    let json = match at(p) {
        b'{' => {
            let mut q = p + 1;
            ws(&mut q);
            at(q) == b'"' || at(q) == b'}'
        }
        b'[' => {
            let mut q = p + 1;
            ws(&mut q);
            at(q) == b'{' || at(q) == b']'
        }
        _ => false,
    };
    if json {
        Some(Format::Json)
    } else if bytes.first() == Some(&0x0a) {
        Some(Format::Pftrace)
    } else {
        None
    }
}
