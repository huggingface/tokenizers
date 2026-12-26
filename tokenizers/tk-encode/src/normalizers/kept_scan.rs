//! A vector scan for the runs of text a normalizer keeps as they are, shared by the normalizers
//! that work char by char ([`StripAccents`](super::StripAccents), [`Lowercase`](super::Lowercase)).
//! Each one names the chars it keeps whatever is around them: some ASCII bytes and some ranges of
//! 2- and 3-byte code points.

use std::borrow::Cow;

/// Ranges `(first, last)` of code points from U+0080 to U+FFFF. Each range is whole
/// 256-code-point pages, or lies within one page: the scan tests them on the page and the low
/// byte of the code point a lead byte starts, in 16-lane byte compares.
pub(crate) type KeptRanges = &'static [(u16, u16)];

/// The chars a normalizer keeps as they are whatever is around them. A type, so that its ranges
/// are constants in the scan compiled for it.
pub(crate) trait KeptChars {
    const RANGES: KeptRanges;

    /// Whether an ASCII byte is kept. NUL must be: the scans pad the end of the text with it.
    fn keeps_ascii(_: u8) -> bool {
        true
    }
}

/// Whether every range of `ranges` is whole pages or lies within one page
pub(crate) const fn is_page_form(ranges: KeptRanges) -> bool {
    let mut i = 0;
    while i < ranges.len() {
        let (first, last) = ranges[i];
        let whole_pages = first & 0xFF == 0 && last & 0xFF == 0xFF;
        if first > last || first < 0x80 || !(whole_pages || first >> 8 == last >> 8) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether code point `page << 8 | low` is in `range`. A range of whole pages passes any low
/// byte, and a range within one page passes only that page, so both bounds are tested alike.
#[inline(always)]
fn in_range((first, last): (u16, u16), page: u8, low: u8) -> bool {
    let ([first_page, first_low], [last_page, last_low]) =
        (first.to_be_bytes(), last.to_be_bytes());
    (page.wrapping_sub(first_page) <= last_page - first_page)
        & (low.wrapping_sub(first_low) <= last_low - first_low)
}

/// The page and low byte of the code point of the 2- or 3-byte char that byte `b0` starts,
/// followed by `b1` and `b2`. The input is a `&str`, so a lead byte is followed by its
/// continuation bytes, and their payload bits are the code point: `110ppp_ll 10_llllll` is
/// `ppp_ll_llllll`, `1110_pppp 10_pppp_ll 10_llllll` is `pppppppp_llllllll`.
#[inline(always)]
fn page_and_low(b0: u8, b1: u8, b2: u8) -> (u8, u8) {
    if b0 & 0xF0 == 0xE0 {
        ((b0 << 4) | ((b1 >> 2) & 0x0F), (b1 << 6) | (b2 & 0x3F))
    } else {
        ((b0 >> 2) & 0x07, (b0 << 6) | (b1 & 0x3F))
    }
}

/// Whether byte `b0`, followed by `b1` and `b2`, starts a kept char: ASCII that `K` keeps, or
/// a 2- or 3-byte char in its ranges
#[inline(always)]
fn starts_kept<K: KeptChars>(b0: u8, b1: u8, b2: u8) -> bool {
    let (page, low) = page_and_low(b0, b1, b2);
    // A fold with `|`, not `any`: no early exit, so the lanes stay vector compares.
    let in_ranges = K::RANGES
        .iter()
        .fold(false, |any, &range| any | in_range(range, page, low));
    ((b0 < 0x80) & K::keeps_ascii(b0)) | (((b0 & 0xE0 == 0xC0) | (b0 & 0xF0 == 0xE0)) & in_ranges)
}

/// For each of the 16 bytes of `window` (which has 2 more after them), whether it starts a kept
/// char and whether it belongs to one, as bitmasks.
///
/// The 16 lanes compile to 16-byte vector operations, with the ranges folded per lane. Not
/// inlined: inside the scans' loops LLVM does not unroll the lanes, and vectorizes across the
/// ranges instead, one lane at a time.
#[inline(never)]
fn chunk_masks<K: KeptChars>(window: &[u8; 18]) -> (u16, u16) {
    // A plain loop: the closure of `array::from_fn` is too big to be inlined.
    let (mut starts, mut cont) = ([false; 16], [false; 16]);
    for i in 0..16 {
        starts[i] = starts_kept::<K>(window[i], window[i + 1], window[i + 2]);
        cont[i] = window[i] & 0xC0 == 0x80;
    }
    let starts = mask(&starts);
    (starts, starts | mask(&cont))
}

/// Whether all of `bytes` is ASCII that `K` keeps, tested without stopping early
fn all_kept_ascii<K: KeptChars>(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .fold(true, |all, &b| all & (b < 0x80) & K::keeps_ascii(b))
}

/// The number of leading bytes of `bytes` in kept chars
pub(crate) fn leading_kept_len<K: KeptChars>(bytes: &[u8]) -> usize {
    let mut len = 0;
    // Kept ASCII first, 64 bytes at a time: English text never leaves this loop.
    while len + 64 <= bytes.len() && all_kept_ascii::<K>(&bytes[len..len + 64]) {
        len += 64;
    }
    // A chunk is tested whole, with no early exit, so the tests compile to vector compares; a
    // chunk of kept ASCII is told apart first, as a cheap any-test.
    let mut padded = [0; 18];
    while len < bytes.len() {
        let window = window(bytes, len, &mut padded);
        if !all_kept_ascii::<K>(&window[..16]) {
            let (_, kept) = chunk_masks::<K>(window);
            if kept != u16::MAX {
                return (len + kept.trailing_ones() as usize).min(bytes.len());
            }
        }
        len += 16;
    }
    bytes.len()
}

/// The number of leading bytes of `bytes` before the first kept char. `bytes` starts at a char.
pub(crate) fn leading_other_len<K: KeptChars>(bytes: &[u8]) -> usize {
    let mut len = 0;
    let mut padded = [0; 18];
    while len < bytes.len() {
        let (starts, _) = chunk_masks::<K>(window(bytes, len, &mut padded));
        if starts != 0 {
            return (len + starts.trailing_zeros() as usize).min(bytes.len());
        }
        len += 16;
    }
    bytes.len()
}

/// The 16 bytes of `bytes` from `at`, and the two after them that decode a char starting in the
/// last ones. Past the end of `bytes`, they are copied to `padded`, followed by zeros: NUL, which
/// every normalizer keeps, so a scan stops there. (A `&str` holds whole chars, so the zeros never
/// complete one.) A reference, not a copy: on x86_64, copying each window to the stack costs a
/// store-forwarding stall on every chunk.
#[inline(always)]
fn window<'a>(bytes: &'a [u8], at: usize, padded: &'a mut [u8; 18]) -> &'a [u8; 18] {
    match bytes.get(at..at + 18) {
        Some(window) => window.try_into().unwrap(),
        None => {
            padded[..bytes.len() - at].copy_from_slice(&bytes[at..]);
            padded
        }
    }
}

/// The lanes as a bitmask: bit i is set when lane i is
#[inline(always)]
fn mask(lanes: &[bool; 16]) -> u16 {
    lanes
        .iter()
        .enumerate()
        .fold(0u16, |m, (i, &l)| m | (u16::from(l) << i))
}

/// Rewrites `input` run by run: the runs of kept chars stay as they are, and so does the start
/// of each run between them that `unchanged_len` says the normalizer leaves alone; the rest of
/// the run is replaced by what `push` pushes for it. Nothing is copied before the first change,
/// so text with none stays a borrow.
///
/// Text shorter than `min_scanned` bytes is one run, scanned for nothing: on short text the
/// scans' fixed cost can be more than they save. Kept runs shorter than `min_kept` bytes go into
/// the runs around them: each run costs calls to `unchanged_len` and `push`, and two scans. Where
/// kept runs stay short, the text is dense with changes, and the search for the next long one
/// skips ahead further and further, so that such text costs about what `push` alone costs.
///
/// Each normalizer's kept chars must be ones its per-char work leaves alone whatever is around
/// them, so that splitting the text before one changes nothing.
pub(crate) fn rewrite_runs<'a, K: KeptChars>(
    input: &'a str,
    min_scanned: usize,
    min_kept: usize,
    unchanged_len: impl Fn(&str) -> usize,
    mut push: impl FnMut(&str, &mut String),
) -> Cow<'a, str> {
    let bytes = input.as_bytes();
    let mut out: Option<String> = None;
    // `input[..copied]` is in `out` already, when there is one.
    let mut copied = 0;
    let mut pos = if bytes.len() < min_scanned {
        0
    } else {
        leading_kept_len::<K>(bytes)
    };
    while pos < bytes.len() {
        // The run ends before the next kept run of `min_kept` bytes, or at the end.
        let mut end = pos;
        let mut skip = 0;
        let kept = loop {
            if bytes.len() - end < min_kept.max(min_scanned) {
                // No kept run that long fits in the rest.
                end = bytes.len();
                break 0;
            }
            end += leading_other_len::<K>(&bytes[end..]);
            let kept = leading_kept_len::<K>(&bytes[end..]);
            if kept >= min_kept || end + kept == bytes.len() {
                break kept;
            }
            end = input.ceil_char_boundary(end + kept + skip);
            skip = (2 * skip).clamp(min_kept, 4096);
        };
        let run = &input[pos..end];
        let unchanged = unchanged_len(run);
        if unchanged < run.len() {
            let out = out.get_or_insert_with(|| String::with_capacity(input.len()));
            out.push_str(&input[copied..pos + unchanged]);
            push(&run[unchanged..], out);
            copied = end;
        }
        pos = end + kept;
    }
    match out {
        Some(mut out) => {
            out.push_str(&input[copied..]);
            Cow::Owned(out)
        }
        None => Cow::Borrowed(input),
    }
}

#[cfg(all(test, feature = "normalizers"))]
mod tests {
    use super::*;
    use crate::normalizers::strip_accents::NotMarks;
    use crate::normalizers::utils::{LowercaseKept, lowercases_to_self};
    use crate::normalizers::{Lowercase, StripAccents};
    use crate::pipeline::Normalize;

    fn listed(ranges: KeptRanges, c: char) -> bool {
        let cp = c as u32;
        ranges
            .iter()
            .any(|&(lo, hi)| (u32::from(lo)..=u32::from(hi)).contains(&cp))
    }

    /// The scans against the ranges on every char, alone and after or before kept ASCII, at
    /// every position around a chunk's end: a char is kept exactly when it is ASCII that
    /// `K` keeps or a char of its ranges
    fn check_scan<K: KeptChars>() {
        assert!(K::keeps_ascii(0), "NUL pads the scans' last chunk");
        let (ascii_kept, ranges) = (K::keeps_ascii, K::RANGES);
        for c in '\0'..=char::MAX {
            let kept = if c.is_ascii() {
                ascii_kept(c as u8)
            } else {
                listed(ranges, c)
            };
            for pad in [0, 13, 14, 15, 16, 17, 30] {
                for tail in [0, 20] {
                    let s = format!("{}{c}{}", "a".repeat(pad), "a".repeat(tail));
                    let len = leading_kept_len::<K>(s.as_bytes());
                    let expected = if kept { s.len() } else { pad };
                    assert_eq!(len, expected, "U+{:04X} pad {pad} tail {tail}", c as u32);
                }
                let s = format!("{c}{}", "a".repeat(pad));
                let other = leading_other_len::<K>(s.as_bytes());
                let expected = if kept { 0 } else { c.len_utf8() };
                assert_eq!(other, expected, "U+{:04X} pad {pad}", c as u32);
            }
        }
    }

    #[test]
    fn scan_matches_ranges() {
        check_scan::<NotMarks>();
        check_scan::<LowercaseKept>();
    }

    /// Every kept char is one its normalizer leaves alone whatever is around it
    #[test]
    fn kept_ranges_are_kept() {
        let strip = StripAccents::new();
        for c in '\u{80}'..='\u{FFFF}' {
            if listed(NotMarks::RANGES, c) {
                assert!(!strip.is_combining_mark(c), "U+{:04X}", c as u32);
            }
            if listed(LowercaseKept::RANGES, c) {
                assert!(lowercases_to_self(c), "U+{:04X}", c as u32);
            }
        }
    }

    // The implementations before the scan
    fn strip_ref<'a>(n: &StripAccents, input: &'a str) -> Cow<'a, str> {
        if input.chars().any(|c| n.is_combining_mark(c)) {
            Cow::Owned(input.chars().filter(|&c| !n.is_combining_mark(c)).collect())
        } else {
            Cow::Borrowed(input)
        }
    }
    fn lower_ref(input: &str) -> Cow<'_, str> {
        if input.chars().all(lowercases_to_self) {
            Cow::Borrowed(input)
        } else {
            Cow::Owned(input.chars().flat_map(|c| c.to_lowercase()).collect())
        }
    }

    /// The normalizers against their implementations before the scan, on random strings of kept
    /// runs, short and long, and chars around them: marks of every combining class, spacing
    /// marks with one, decomposing and compatibility chars, capitals, Hangul, kana, controls
    #[test]
    fn normalizers_match_reference() {
        let kept: Vec<char> = "abc xyz.,ÿ¿αωАяклאתابيʃ中文字ひらカタ한\u{2014}\u{201c}"
            .chars()
            .collect();
        let other: Vec<char> = "ÀÉé\u{301}\u{308}\u{327}\u{345}\u{5b8}\u{64e}\u{93f}\u{941}\u{1D165}\u{1D16D}\u{1CF2}\u{7FD}ΆάΣЙйЁёİẞǅがパ각\u{fb01}\u{b2}\u{a0}\u{ff21}\u{2126}\u{f900}\u{3000}\u{3099}\x07ABZ\u{10400}\u{1F600}"
            .chars()
            .collect();
        let strip = StripAccents::new();
        let mut x: u64 = 0x0123_4567_89ab_cdef;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..50_000 {
            let mut s = String::new();
            for _ in 0..=next() % 12 {
                // Mostly short kept runs, which go into the runs around them, and some longer
                // than any `MIN_KEPT`
                let kept_len = if next() % 4 == 0 {
                    next() % 300
                } else {
                    next() % 20
                };
                for _ in 0..kept_len {
                    s.push(kept[(next() % kept.len() as u64) as usize]);
                }
                for _ in 0..next() % 4 {
                    s.push(other[(next() % other.len() as u64) as usize]);
                }
            }
            let same = |got: Cow<str>, expected: Cow<str>, what: &str| {
                assert_eq!(got, expected, "{what} {s:?}");
                assert_eq!(
                    matches!(got, Cow::Borrowed(_)),
                    matches!(expected, Cow::Borrowed(_)),
                    "{what} {s:?}"
                );
            };
            same(strip.normalize(&s).unwrap(), strip_ref(&strip, &s), "strip");
            same(Lowercase.normalize(&s).unwrap(), lower_ref(&s), "lower");
        }
    }
}
