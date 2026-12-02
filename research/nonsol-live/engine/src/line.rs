//! One pump-feed line, read without building a JSON tree: the header fields (`slot`, `recv_us`, `recv_wall_ms`,
//! `signature`) and, for a `logsNotification`, its log strings in place. A launch's full transaction
//! (`transactionNotification`, ~30 KB) goes to sonic-rs.

use memchr::memmem;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Logs,
    FullTx,
    Other,
}

pub struct Line<'a> {
    pub slot: u64,
    pub recv_us: u64,
    pub recv_ms: i64,
    pub sig: &'a [u8],
    pub kind: Kind,
    /// The `raw` object (the Helius message), through the end of the line.
    pub raw: &'a [u8],
}

fn num_after(hay: &[u8], pat: &[u8]) -> Option<u64> {
    let i = memmem::find(hay, pat)? + pat.len();
    let mut v: u64 = 0;
    let mut any = false;
    for &c in &hay[i..] {
        if c.is_ascii_digit() {
            v = v * 10 + (c - b'0') as u64;
            any = true;
        } else if c == b' ' && !any {
            continue;
        } else {
            break;
        }
    }
    any.then_some(v)
}

fn str_after<'a>(hay: &'a [u8], pat: &[u8]) -> Option<&'a [u8]> {
    let i = memmem::find(hay, pat)? + pat.len();
    let j = memchr::memchr(b'"', &hay[i..])?;
    Some(&hay[i..i + j])
}

pub fn parse(line: &[u8]) -> Option<Line<'_>> {
    let r = memmem::find(line, b"\"raw\":")?;
    let head = &line[..r];
    // `raw` is the line's last field: drop the outer object's closing brace
    let mut raw = &line[r + 6..];
    while raw.last().is_some_and(|c| c.is_ascii_whitespace()) {
        raw = &raw[..raw.len() - 1];
    }
    if raw.ends_with(b"}}") {
        raw = &raw[..raw.len() - 1];
    }
    let slot = num_after(head, b"\"slot\":")?;
    let recv_us = num_after(head, b"\"recv_us\":").unwrap_or(0);
    let recv_ms = num_after(head, b"\"recv_wall_ms\":").map(|v| v as i64).unwrap_or((recv_us / 1000) as i64);
    let sig = str_after(head, b"\"signature\":\"").unwrap_or(b"");
    let m = &raw[..raw.len().min(256)];
    let kind = match str_after(m, b"\"method\":\"") {
        Some(b"logsNotification") => Kind::Logs,
        Some(b"transactionNotification") => Kind::FullTx,
        _ => Kind::Other,
    };
    Some(Line { slot, recv_us, recv_ms, sig, kind, raw })
}

/// Calls `each` with every log string of a logsNotification `raw`, unescaped. Returns false if the transaction failed
/// or has no logs.
pub fn for_each_log(raw: &[u8], mut each: impl FnMut(&str)) -> bool {
    let Some(li) = memmem::find(raw, b"\"logs\":[") else { return false };
    if let Some(ei) = memmem::find(&raw[..li], b"\"err\":") {
        let rest = &raw[ei + 6..];
        let rest = &rest[rest.iter().position(|c| *c != b' ').unwrap_or(0)..];
        if !rest.starts_with(b"null") {
            return false;
        }
    }
    let b = &raw[li + 8..];
    let mut i = 0;
    loop {
        while i < b.len() && matches!(b[i], b' ' | b',' | b'\n' | b'\t' | b'\r') {
            i += 1;
        }
        if i >= b.len() || b[i] == b']' {
            return true;
        }
        if b[i] != b'"' {
            return true; // not a string array: give up quietly
        }
        let start = i + 1;
        let mut j = start;
        let mut esc = false;
        while j < b.len() {
            match b[j] {
                b'\\' => {
                    esc = true;
                    j += 2;
                    continue;
                }
                b'"' => break,
                _ => j += 1,
            }
        }
        if j >= b.len() {
            return true;
        }
        let s = &b[start..j];
        if esc {
            let quoted = &b[start - 1..j + 1];
            if let Ok(st) = serde_json::from_slice::<String>(quoted) {
                each(&st);
            }
        } else if let Ok(st) = std::str::from_utf8(s) {
            each(st);
        }
        i = j + 1;
    }
}
