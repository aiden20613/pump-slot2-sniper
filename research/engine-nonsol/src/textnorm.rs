//! Python string semantics the research used: `str.lower()`, `str.strip()`, `str.isupper()`, `len()`.

pub fn py_lower(s: &str) -> String {
    s.to_lowercase()
}

fn py_space(c: char) -> bool {
    // Python's str.isspace(): Unicode White_Space plus the ASCII separators 0x1c-0x1f.
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

fn titlecase(c: char) -> bool {
    matches!(c as u32,
        0x01C5 | 0x01C8 | 0x01CB | 0x01F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC)
}

pub fn py_isupper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() || titlecase(c) {
            return false;
        }
        if c.is_uppercase() {
            cased = true;
        }
    }
    cased
}

pub fn py_len(s: &str) -> usize {
    s.chars().count()
}

/// A name's 64-bit key (FNV-1a over UTF-8): the history maps names by this, not by the string.
pub fn name_key(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // mix, so nearby names spread over FxHashMap's buckets
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^ (h >> 33)
}
