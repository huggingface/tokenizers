//! Splitting on an exact string — the Metaspace `▁` delimiter (llama2 / gemma), `CharDelimiterSplit`,
//! and any `Split` whose pattern is a plain string rather than a regex.
//!
//! - No atom classification here: a literal does not care what class a byte is, so the tag pass is
//!   skipped entirely and this works off the raw bytes.
//! - Same bitstream shape as the grammars: build a `u64` match bitmap per 64-byte block, then walk
//!   it with `trailing_zeros`. `shift-and` over the needle's bytes, which is the classic Baeza-Yates
//!   bitap specialised to an exact string — one AND per needle byte per 64 input bytes.
//! - Matches never overlap, so `"aa"` is found once in `"aaa"` — the same matches a regex reports.

use std::fmt;

use crate::{Scratch, Span, Splitter};

/// The pattern handed to [`Literal::new`] was empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EmptyPattern;

impl fmt::Display for EmptyPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an empty pattern matches everywhere")
    }
}

impl std::error::Error for EmptyPattern {}

/// A literal byte pattern to split on (implements [`Splitter`], dropping non-overlapping matches).
///
/// ```
/// use bitcannon::{Literal, Scratch, Splitter};
///
/// let lit = Literal::new("--").unwrap();
/// let mut scratch = Scratch::new();
/// let text = "a--b----c";
/// let pieces: Vec<_> = lit.split(text, &mut scratch).iter().map(|s| s.as_str(text)).collect();
/// assert_eq!(pieces, ["a", "b", "c"]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Literal {
    needle: Vec<u8>,
}

impl Literal {
    /// Compile a non-empty literal pattern (`&str`, `String`, `&[u8]`, `Vec<u8>`, `&[u8; N]`, etc.).
    ///
    /// # Errors
    /// Returns [`EmptyPattern`] if `pattern` is empty, which would match everywhere.
    pub fn new(pattern: impl AsRef<[u8]>) -> Result<Self, EmptyPattern> {
        let pattern = pattern.as_ref();
        if pattern.is_empty() {
            return Err(EmptyPattern);
        }
        Ok(Self {
            needle: pattern.to_vec(),
        })
    }

    /// The byte pattern being searched for.
    #[must_use]
    pub fn pattern(&self) -> &[u8] {
        &self.needle
    }

    /// Byte offset of every match, left to right, non-overlapping.
    #[must_use]
    pub fn matches<'t>(&'t self, text: &'t [u8]) -> Matches<'t> {
        matches_bytes(&self.needle, text)
    }
}

#[inline]
fn matches_bytes<'t>(needle: &'t [u8], text: &'t [u8]) -> Matches<'t> {
    Matches {
        needle,
        text,
        block_start: 0,
        word: 0,
        next_block: 0,
        min_next_start: 0,
    }
}

/// Zero-allocation literal split on a borrowed non-empty `needle` (`Removed` behavior).
#[inline]
pub(crate) fn split_bytes(needle: &[u8], text: &[u8], out: &mut [Span]) -> usize {
    debug_assert!(!needle.is_empty() && out.len() >= text.len());
    let (text_len, needle_len) = (text.len(), needle.len());
    let (mut start, mut written) = (0usize, 0usize);
    for match_pos in matches_bytes(needle, text) {
        if match_pos > start {
            out[written] = Span::new(start as u32, match_pos as u32);
            written += 1;
        }
        start = match_pos + needle_len;
    }
    if start < text_len {
        out[written] = Span::new(start as u32, text_len as u32);
        written += 1;
    }
    written
}

/// Zero-allocation literal split appending directly into `out` (`Removed` behavior).
#[inline]
pub(crate) fn split_bytes_vec(needle: &[u8], text: &[u8], out: &mut Vec<Span>) {
    debug_assert!(!needle.is_empty());
    let (text_len, needle_len) = (text.len(), needle.len());
    let mut start = 0usize;
    for match_pos in matches_bytes(needle, text) {
        if match_pos > start {
            out.push(Span::new(start as u32, match_pos as u32));
        }
        start = match_pos + needle_len;
    }
    if start < text_len {
        out.push(Span::new(start as u32, text_len as u32));
    }
}

impl Splitter for Literal {
    /// Split on non-overlapping occurrences of `self` (`Removed` behavior: drops delimiters,
    /// emits non-empty runs between them).
    #[inline]
    fn split_into(&self, text: &str, _scratch: &mut Scratch, out: &mut [Span]) -> usize {
        split_bytes(&self.needle, text.as_bytes(), out)
    }

    #[inline]
    fn split_append(&self, text: &str, _scratch: &mut Scratch, out: &mut Vec<Span>) {
        split_bytes_vec(&self.needle, text.as_bytes(), out);
    }
}

/// Match positions of `needle` in `text[block_start..block_start + 64]`, as a bitmap. A match at
/// bit `i` means `text[block_start + i..][..needle.len()] == needle`, so the last
/// `needle.len() - 1` bits of the block depend on bytes past it — the shift-and reads them from
/// `text`, which is why this takes the whole slice rather than a block.
fn match_bits(text: &[u8], needle: &[u8], block_start: usize) -> u64 {
    let last_possible = text.len().saturating_sub(needle.len() - 1);
    let room = last_possible.saturating_sub(block_start).min(64);
    if room == 0 {
        return 0;
    }
    // The bitmap of `needle[offset]` at position `i + offset` is just the compare taken at
    // `block_start + offset`, so a multi-byte needle is `needle.len()` folds AND-ed together —
    // no shifts and no per-candidate byte check.
    let mut match_mask = if room == 64 {
        !0u64
    } else {
        (1u64 << room) - 1
    };
    for (offset, &needle_byte) in needle.iter().enumerate() {
        match_mask &= eq_bits(text, block_start + offset, needle_byte);
        if match_mask == 0 {
            break;
        }
    }
    match_mask
}

/// Cheap "is `needle_byte` in this block at all", the gate in front of [`match_bits`]. Answers
/// `true` on a ragged tail — it may only ever be pessimistic, never miss.
#[inline]
fn any_bits(text: &[u8], block_start: usize, needle_byte: u8) -> bool {
    if block_start + 64 <= text.len() {
        return crate::simd::any64(text, block_start, needle_byte);
    }
    true
}

/// `text[block_start..block_start + 64] == needle_byte`, as a bitmap. Falls back to a byte loop
/// on a ragged tail, which is correct everywhere and only pays on the last block.
#[inline]
fn eq_bits(text: &[u8], block_start: usize, needle_byte: u8) -> u64 {
    if block_start + 64 <= text.len() {
        return crate::simd::eq64(text, block_start, needle_byte);
    }
    let mut mask = 0u64;
    for lane in 0..(text.len() - block_start).min(64) {
        if text[block_start + lane] == needle_byte {
            mask |= 1u64 << lane;
        }
    }
    mask
}

/// Iterator over non-overlapping match offsets.
#[derive(Debug, Clone)]
pub struct Matches<'t> {
    needle: &'t [u8],
    text: &'t [u8],
    block_start: usize,
    word: u64,
    next_block: usize,
    min_next_start: usize, // matches before this would overlap the one just returned
}

impl core::iter::FusedIterator for Matches<'_> {}

impl Iterator for Matches<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            while self.word != 0 {
                let bit_idx = self.word.trailing_zeros() as usize;
                self.word &= self.word - 1;
                let match_pos = self.block_start + bit_idx;
                if match_pos >= self.min_next_start {
                    self.min_next_start = match_pos + self.needle.len();
                    return Some(match_pos);
                }
            }
            if self.next_block >= self.text.len() {
                return None;
            }
            self.block_start = self.next_block;
            self.next_block += 64;
            // A match can only start where `needle[0]` is, so a block without it needs no bitmap.
            // For 1-byte needles, skip the redundant `any_bits` scan and build the bitmap directly.
            if self.needle.len() == 1 || any_bits(self.text, self.block_start, self.needle[0]) {
                self.word = match_bits(self.text, self.needle, self.block_start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find(pat: &str, hay: &str) -> Vec<usize> {
        Literal::new(pat.as_bytes())
            .unwrap()
            .matches(hay.as_bytes())
            .collect()
    }

    /// The bitmap has to agree with a naive scan on overlap, block edges and multi-byte needles.
    #[test]
    fn matches_a_naive_scan() {
        let cases: &[(&str, String)] = &[
            ("a", "aaaa".into()),
            ("aa", "aaaaa".into()),
            ("ab", "abab".into()),
            ("▁", "▁a▁bb▁".into()),
            ("▁▁", "▁▁▁▁".into()),
            ("xyz", "xyxyz".into()),
            ("a", "b".repeat(200)),
            // needle straddling every 64-byte block edge
            ("▁w", format!("{}▁w{}", "q".repeat(63), "z".repeat(70))),
            ("abc", format!("{}abc", "a".repeat(62))),
        ];
        for (pat, hay) in cases {
            let (p, h) = (pat.as_bytes(), hay.as_bytes());
            let mut want = Vec::new();
            let mut i = 0;
            while i + p.len() <= h.len() {
                if &h[i..i + p.len()] == p {
                    want.push(i);
                    i += p.len(); // non-overlapping, like a regex
                } else {
                    i += 1;
                }
            }
            assert_eq!(find(pat, hay), want, "{pat:?} in {hay:?}");
        }
    }

    /// Every offset of the needle across a 3-block text, so it crosses each edge in every phase.
    #[test]
    fn finds_the_needle_at_every_offset() {
        let needle = "▁w";
        for off in 0..180usize {
            let hay = format!("{}{needle}{}", "q".repeat(off), "q".repeat(180 - off));
            assert_eq!(find(needle, &hay), vec![off], "offset {off}");
        }
    }

    /// Real corpora: whole blocks get skipped by the gate and the k-fold AND reads across block
    /// edges, neither of which the short cases above reach.
    #[test]
    fn corpora_match_a_naive_scan() {
        let dir = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tokbench/data/fixtures"
        ));
        let Ok(entries) = std::fs::read_dir(dir) else {
            eprintln!("skip: no fixtures at {}", dir.display());
            return;
        };
        let mut files: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "txt"))
            .collect();
        files.sort();
        // dense single byte, sparse single, dense multi-byte, absent multi-byte, and a needle whose
        // FIRST byte is common but which is itself rare -- the case the old scalar verify ground on.
        let needles = [" ", "\n", "\u{2581}", "</s>", "the", "\u{2591}\u{2592}"];
        let mut cells = 0;
        for path in &files {
            let Ok(text) = std::fs::read_to_string(path) else {
                continue;
            };
            let end = (0..=(1 << 20).min(text.len()))
                .rev()
                .find(|&i| text.is_char_boundary(i))
                .unwrap();
            let h = &text.as_bytes()[..end];
            for pat in needles {
                let p = pat.as_bytes();
                let mut want = Vec::new();
                let mut i = 0;
                while i + p.len() <= h.len() {
                    if &h[i..i + p.len()] == p {
                        want.push(i);
                        i += p.len();
                    } else {
                        i += 1;
                    }
                }
                let got: Vec<usize> = Literal::new(p).unwrap().matches(h).collect();
                assert_eq!(
                    got,
                    want,
                    "{pat:?} in {} ({} bytes)",
                    path.file_name().unwrap().to_string_lossy(),
                    h.len()
                );
                cells += 1;
            }
        }
        assert!(cells > 0, "fixture dir exists but nothing was compared");
        eprintln!("{cells} corpus x needle pairs match a naive scan");
    }

    #[test]
    fn an_empty_pattern_is_rejected() {
        assert_eq!(Literal::new(b""), Err(EmptyPattern));
    }
}
