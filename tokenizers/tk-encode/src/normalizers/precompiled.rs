use std::borrow::Cow;

use crate::pipeline;
use crate::tokenizer::Result;
use spm_precompiled::Precompiled;
use unicode_segmentation::GraphemeCursor;

/// UTF-8 byte length indexed by lead byte (`0..=255`). Invalid lead bytes fall back to 1.
const UTF8_LEN: [u8; 256] = {
    let mut l = [1u8; 256];
    let mut b = 0xC0usize;
    while b < 0xE0 {
        l[b] = 2;
        b += 1;
    }
    while b < 0xF0 {
        l[b] = 3;
        b += 1;
    }
    while b < 0xF8 {
        l[b] = 4;
        b += 1;
    }
    l
};

/// Precomputed replacement for a single ASCII byte (`0x00..=0x7F`) when it is
/// known to form a standalone 1-byte grapheme cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleOp {
    /// Leave the byte untouched (absent from the trie root, no 1-byte leaf, or
    /// the 1-byte leaf is out-of-bounds / invalid UTF-8 / offset overflow).
    Identity,
    /// Depth-1 leaf maps this byte to the empty string (still produces `Cow::Owned`).
    Delete,
    /// Depth-1 leaf maps this byte to `normalized[offset..offset + len]`.
    Replace { offset: u32, len: u32 },
}

#[inline(always)]
fn unit_has_leaf(u: u32) -> bool {
    ((u >> 8) & 1) == 1
}

#[inline(always)]
fn unit_value(u: u32) -> usize {
    (u & 0x7FFF_FFFF) as usize
}

#[inline(always)]
fn unit_label(u: u32) -> usize {
    (u & 0x8000_00FF) as usize
}

#[inline(always)]
fn unit_offset(u: u32) -> usize {
    ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize
}

#[inline(always)]
fn decode_2byte(b0: u8, b1: u8) -> u32 {
    (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32)
}

#[inline(always)]
fn decode_3byte(b0: u8, b1: u8, b2: u8) -> u32 {
    (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32)
}

/// Unicode scalar values that are guaranteed under UAX #29 Extended Grapheme
/// Cluster rules to break before every ASCII scalar value and before every other
/// scalar value in this set (none are `Extend`, `ZWJ`, `SpacingMark`,
/// `Prepend`, `CR`, `LF`, `Control`, Hangul Jamo `L/V/T`, `RI`,
/// `Extended_Pictographic`, or `InCB_Extend`/`InCB_Linker`).
#[inline(always)]
fn is_fast_standalone_3byte(cp: u32) -> bool {
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3041..=0x3096
            | 0x30A1..=0x30FA
            | 0xAC00..=0xD7A3
            | 0x3001..=0x3002
            | 0x3008..=0x3011
            | 0x3014..=0x301F
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF5E
    )
}

/// Common 2-byte Arabic letters and punctuation marks that break before each
/// other and before all ASCII scalar values under UAX #29 (none are `Extend`,
/// `ZWJ`, `SpacingMark`, `Prepend`, or `InCB_Linker`; Arabic diacritics
/// `U+064B..=U+065F` are intentionally excluded).
#[inline(always)]
fn is_fast_arabic_letter_2byte(cp: u32) -> bool {
    matches!(cp, 0x0621..=0x064A | 0x060C | 0x061B | 0x061F)
}

#[derive(Debug, Clone)]
struct CompiledCharsMap {
    trie: Box<[u32]>,
    normalized: Box<[u8]>,
    ascii: [SingleOp; 128],
    root_present: [u64; 4],
}

impl CompiledCharsMap {
    #[inline(always)]
    fn root_has(&self, b: u8) -> bool {
        (self.root_present[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    /// Return the replacement for the shortest matching prefix in the trie,
    /// matching `spm_precompiled::Precompiled::transform` without allocating.
    #[inline]
    fn first_match(&self, key: &[u8]) -> Option<&str> {
        if self.trie.is_empty() {
            return None;
        }
        let trie = &self.trie;
        let mut node_pos = 0usize;
        let mut unit = trie[0];
        node_pos ^= unit_offset(unit);
        for &c in key {
            if c == 0 {
                break;
            }
            node_pos ^= c as usize;
            unit = *trie.get(node_pos)?;
            if unit_label(unit) != c as usize {
                return None;
            }
            node_pos ^= unit_offset(unit);
            if unit_has_leaf(unit) {
                let val = unit_value(*trie.get(node_pos)?);
                let tail = self.normalized.get(val..)?;
                let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                let end = val.checked_add(nul)?;
                return std::str::from_utf8(self.normalized.get(val..end)?).ok();
            }
        }
        None
    }

    #[inline(always)]
    fn emit_transform(
        transformed: &mut Option<String>,
        input: &str,
        copied: &mut usize,
        start: usize,
        end: usize,
        repl: &str,
    ) {
        let s = transformed.get_or_insert_with(|| String::with_capacity(input.len()));
        if *copied < start {
            s.push_str(&input[*copied..start]);
        }
        s.push_str(repl);
        *copied = end;
    }
}

/// SentencePiece `precompiled_charsmap` normalizer.
///
/// Parses the binary charsmap (`[trie_byte_len: u32, trie_units: [u32], normalized: [u8]]`)
/// into a compact `u32` double-array trie with a 256-bit root presence filter and
/// a precomputed 128-entry ASCII table, avoiding per-match `Vec` allocations,
/// redundant second trie lookups, and unnecessary UAX #29 grapheme scans on plain
/// ASCII and standalone CJK / Kana / Hangul / Arabic runs.
///
/// [`charsmap`](Self::charsmap) keeps the original raw bytes so the serde-free
/// writer can serialize the normalizer back out. It is an `Option` because a
/// caller might only hold an already-parsed [`Precompiled`], though
/// [`from_charsmap`](Self::from_charsmap) is the only constructor today.
#[derive(Debug, Clone)]
pub struct PrecompiledNormalizer {
    compiled: Box<CompiledCharsMap>,
    charsmap: Option<Box<[u8]>>,
}

/// Resolve the 1-byte replacement for a matched ASCII root unit, returning
/// [`SingleOp::Identity`] if there is no 1-byte leaf or if the leaf value is
/// out-of-bounds, does not slice on valid UTF-8 boundaries, or overflows `u32`.
fn resolve_single_op(trie: &[u32], normalized: &[u8], pos: usize, u: u32) -> SingleOp {
    if !unit_has_leaf(u) {
        return SingleOp::Identity;
    }
    let leaf_pos = pos ^ unit_offset(u);
    let Some(&leaf) = trie.get(leaf_pos) else {
        return SingleOp::Identity;
    };
    let val = unit_value(leaf);
    let Some(tail) = normalized.get(val..) else {
        return SingleOp::Identity;
    };
    let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    if nul == 0 {
        return SingleOp::Delete;
    }
    let Some(end) = val.checked_add(nul) else {
        return SingleOp::Identity;
    };
    if normalized
        .get(val..end)
        .and_then(|slice| std::str::from_utf8(slice).ok())
        .is_none()
    {
        return SingleOp::Identity;
    }
    match (u32::try_from(val), u32::try_from(nul)) {
        (Ok(offset), Ok(len)) => SingleOp::Replace { offset, len },
        _ => SingleOp::Identity,
    }
}

impl PrecompiledNormalizer {
    /// Parse a charsmap and keep it, which is what a reader does.
    pub fn from_charsmap(charsmap: &[u8]) -> Result<Self> {
        let (&len_bytes, rest) = charsmap
            .split_first_chunk::<4>()
            .ok_or("Cannot parse precompiled_charsmap")?;
        let trie_size = u32::from_le_bytes(len_bytes) as usize;
        let trie_char_size = trie_size / 4;
        let trie_byte_len = trie_char_size
            .checked_mul(4)
            .ok_or("Cannot parse precompiled_charsmap")?;
        let (trie_bytes, norm_bytes) = rest
            .split_at_checked(trie_byte_len)
            .ok_or("Cannot parse precompiled_charsmap")?;
        std::str::from_utf8(norm_bytes).map_err(|_| "Cannot parse precompiled_charsmap")?;

        let mut trie = Vec::with_capacity(trie_char_size);
        for &chunk in trie_bytes.as_chunks::<4>().0 {
            trie.push(u32::from_le_bytes(chunk));
        }
        let trie: Box<[u32]> = trie.into_boxed_slice();
        let normalized: Box<[u8]> = norm_bytes.into();

        let mut ascii = [SingleOp::Identity; 128];
        let mut root_present = [0u64; 4];

        if !trie.is_empty() {
            let root_off = unit_offset(trie[0]);
            for b in 1u8..=255 {
                let pos = root_off ^ (b as usize);
                if let Some(&u) = trie.get(pos)
                    && unit_label(u) == b as usize
                {
                    root_present[(b >> 6) as usize] |= 1u64 << (b & 63);
                }
            }

            for b in 1u8..128 {
                let pos = root_off ^ (b as usize);
                if let Some(&u) = trie.get(pos)
                    && unit_label(u) == b as usize
                {
                    ascii[b as usize] = resolve_single_op(&trie, &normalized, pos, u);
                }
            }
        }

        Ok(Self {
            compiled: Box::new(CompiledCharsMap {
                trie,
                normalized,
                ascii,
                root_present,
            }),
            charsmap: Some(charsmap.into()),
        })
    }

    /// The bytes this was parsed from, when they are known.
    pub fn charsmap(&self) -> Option<&[u8]> {
        self.charsmap.as_deref()
    }
}

impl pipeline::Normalize for PrecompiledNormalizer {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let map = &*self.compiled;
        let bytes = input.as_bytes();
        let len = bytes.len();
        let mut transformed: Option<String> = None;
        let mut copied = 0usize;
        let mut i = 0usize;
        let mut grapheme_cursor: Option<GraphemeCursor> = None;

        while i < len {
            let b0 = bytes[i];
            if b0 < 0x80 {
                // UAX #29 GB3: CR + LF is the only ASCII pair that merges into one grapheme.
                if b0 == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                    if map.root_has(b'\r') {
                        if let Some(repl) = map.first_match(b"\r\n") {
                            CompiledCharsMap::emit_transform(
                                &mut transformed,
                                input,
                                &mut copied,
                                i,
                                i + 2,
                                repl,
                            );
                        } else {
                            // `first_match(b"\r\n") == None` guarantees `b"\r"` has no valid
                            // 1-byte leaf, so only `b"\n"` can transform (precomputed in `map.ascii`).
                            match map.ascii[b'\n' as usize] {
                                SingleOp::Identity => {}
                                SingleOp::Delete => {
                                    let s = transformed
                                        .get_or_insert_with(|| String::with_capacity(len));
                                    if copied < i {
                                        s.push_str(&input[copied..i]);
                                    }
                                    s.push('\r');
                                    copied = i + 2;
                                }
                                SingleOp::Replace { offset, len: rlen } => {
                                    let s = transformed
                                        .get_or_insert_with(|| String::with_capacity(len));
                                    if copied < i {
                                        s.push_str(&input[copied..i]);
                                    }
                                    s.push('\r');
                                    let start = offset as usize;
                                    let end = start + rlen as usize;
                                    s.push_str(
                                        std::str::from_utf8(&map.normalized[start..end])
                                            .unwrap_or(""),
                                    );
                                    copied = i + 2;
                                }
                            }
                        }
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                // UAX #29 GB4/GB5: Control/CR/LF (`0x00..=0x1F`, `0x7F`) always break
                // before and after any non-`\r\n` byte. Printable ASCII (`0x20..=0x7E`)
                // can merge with a following non-ASCII `Extend`, `ZWJ`, or `SpacingMark`
                // (GB9/GB9a), so its fast path requires EOF or a following ASCII byte.
                let standalone =
                    b0 < 0x20 || b0 == 0x7F || bytes.get(i + 1).is_none_or(|&nb| nb < 0x80);
                if standalone {
                    match map.ascii[b0 as usize] {
                        SingleOp::Identity => {
                            i += 1;
                            continue;
                        }
                        SingleOp::Delete => {
                            let s = transformed.get_or_insert_with(|| String::with_capacity(len));
                            if copied < i {
                                s.push_str(&input[copied..i]);
                            }
                            copied = i + 1;
                            i += 1;
                            continue;
                        }
                        SingleOp::Replace { offset, len: rlen } => {
                            let s = transformed.get_or_insert_with(|| String::with_capacity(len));
                            if copied < i {
                                s.push_str(&input[copied..i]);
                            }
                            let start = offset as usize;
                            let end = start + rlen as usize;
                            s.push_str(
                                std::str::from_utf8(&map.normalized[start..end]).unwrap_or(""),
                            );
                            copied = i + 1;
                            i += 1;
                            continue;
                        }
                    }
                }
            } else if (0xC2..=0xDF).contains(&b0) {
                // 2-byte UTF-8: standalone Arabic letters and punctuation.
                if i + 2 <= len {
                    let cp1 = decode_2byte(b0, bytes[i + 1]);
                    let next_ok = if i + 4 <= len && (0xC2..=0xDF).contains(&bytes[i + 2]) {
                        is_fast_arabic_letter_2byte(cp1)
                            && is_fast_arabic_letter_2byte(decode_2byte(bytes[i + 2], bytes[i + 3]))
                    } else if bytes.get(i + 2).is_none_or(|&nb| nb < 0x80) {
                        is_fast_arabic_letter_2byte(cp1)
                    } else {
                        false
                    };
                    if next_ok {
                        if map.root_has(b0)
                            && let Some(repl) = map.first_match(&bytes[i..i + 2])
                        {
                            CompiledCharsMap::emit_transform(
                                &mut transformed,
                                input,
                                &mut copied,
                                i,
                                i + 2,
                                repl,
                            );
                        }
                        i += 2;
                        continue;
                    }
                }
            } else if (0xE1..=0xEF).contains(&b0) {
                // 3-byte UTF-8: standalone CJK, Kana, Hangul Syllables, and CJK/Fullwidth punctuation.
                let next_ok = if i + 6 <= len && (0xE1..=0xEF).contains(&bytes[i + 3]) {
                    is_fast_standalone_3byte(decode_3byte(b0, bytes[i + 1], bytes[i + 2]))
                        && is_fast_standalone_3byte(decode_3byte(
                            bytes[i + 3],
                            bytes[i + 4],
                            bytes[i + 5],
                        ))
                } else if i + 3 <= len && bytes.get(i + 3).is_none_or(|&nb| nb < 0x80) {
                    is_fast_standalone_3byte(decode_3byte(b0, bytes[i + 1], bytes[i + 2]))
                } else {
                    false
                };
                if next_ok {
                    if map.root_has(b0)
                        && let Some(repl) = map.first_match(&bytes[i..i + 3])
                    {
                        CompiledCharsMap::emit_transform(
                            &mut transformed,
                            input,
                            &mut copied,
                            i,
                            i + 3,
                            repl,
                        );
                    }
                    i += 3;
                    continue;
                }
            }

            // Exact UAX #29 Extended Grapheme Cluster fallback for all other sequences.
            // Reuse one UAX #29 state on the stack so stateful lookback (`ris_count`,
            // `incb_linker_count`) stays O(N) across consecutive fallback graphemes; reset via
            // `set_cursor` only when fast paths jumped ahead.
            let grapheme_iter =
                grapheme_cursor.get_or_insert_with(|| GraphemeCursor::new(i, len, true));
            if i > grapheme_iter.cur_cursor() {
                grapheme_iter.set_cursor(i);
            }
            let g_end = grapheme_iter
                .next_boundary(input, 0)
                .unwrap()
                .unwrap_or(len);
            let g_bytes = &bytes[i..g_end];
            if g_bytes.len() < 6
                && map.root_has(g_bytes[0])
                && let Some(repl) = map.first_match(g_bytes)
            {
                CompiledCharsMap::emit_transform(
                    &mut transformed,
                    input,
                    &mut copied,
                    i,
                    g_end,
                    repl,
                );
                i = g_end;
                continue;
            }
            if g_bytes.len() > UTF8_LEN[bytes[i] as usize] as usize {
                let mut ci = i;
                while ci < g_end {
                    let ch = input[ci..g_end].chars().next().unwrap();
                    let clen = ch.len_utf8();
                    if map.root_has(bytes[ci])
                        && let Some(repl) = map.first_match(&bytes[ci..ci + clen])
                    {
                        CompiledCharsMap::emit_transform(
                            &mut transformed,
                            input,
                            &mut copied,
                            ci,
                            ci + clen,
                            repl,
                        );
                    }
                    ci += clen;
                }
            }
            i = g_end;
        }

        match transformed {
            Some(mut s) => {
                if copied < len {
                    s.push_str(&input[copied..]);
                }
                Ok(Cow::Owned(s))
            }
            None => Ok(Cow::Borrowed(input)),
        }
    }
}

impl pipeline::Normalize for Precompiled {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        use unicode_segmentation::UnicodeSegmentation;

        let mut transformed: Option<String> = None;
        for (g_idx, grapheme) in input.grapheme_indices(true) {
            if grapheme.len() < 6
                && let Some(replacement) = self.transform(grapheme)
            {
                let string = transformed.get_or_insert_with(|| {
                    let mut s = String::with_capacity(input.len());
                    s.push_str(&input[..g_idx]);
                    s
                });
                string.push_str(replacement);
                continue;
            }
            for (c_idx, character) in grapheme.char_indices() {
                if let Some(replacement) =
                    self.transform(&grapheme[c_idx..c_idx + character.len_utf8()])
                {
                    let string = transformed.get_or_insert_with(|| {
                        let mut s = String::with_capacity(input.len());
                        s.push_str(&input[..g_idx + c_idx]);
                        s
                    });
                    string.push_str(replacement);
                } else if let Some(transformed) = transformed.as_mut() {
                    transformed.push(character);
                }
            }
        }
        if let Some(string) = transformed {
            Ok(Cow::Owned(string))
        } else {
            Ok(Cow::Borrowed(input))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    use crate::pipeline::Normalize;
    use unicode_segmentation::UnicodeSegmentation;

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    fn build_charsmap(entries: &[(&[u8], &str)]) -> Vec<u8> {
        let mut pairs: Vec<(Vec<u8>, u32)> = Vec::new();
        let mut norm_pool = Vec::new();
        for &(key, val) in entries {
            if key.is_empty() {
                continue;
            }
            let offset = u32::try_from(norm_pool.len()).unwrap();
            pairs.push((key.to_vec(), offset));
            norm_pool.extend_from_slice(val.as_bytes());
            norm_pool.push(0);
        }
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let trie_bytes = yada::builder::DoubleArrayBuilder::build(&pairs).unwrap();
        let mut out = Vec::with_capacity(4 + trie_bytes.len() + norm_pool.len());
        out.extend_from_slice(&(trie_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&trie_bytes);
        out.extend_from_slice(&norm_pool);
        out
    }

    /// Build a minimal single-byte-key charsmap directly (without `yada`) so
    /// malformed-leaf and non-NUL-terminated tests also run under `--features normalizers`.
    fn build_single_ascii_raw(key: u8, leaf_val: u32, norm_pool: &[u8]) -> Vec<u8> {
        assert!(key != 0);
        let mut units = vec![0u32; 256];
        // Root at units[0] has offset 0; place the key at index `key` with
        // relative offset `(1 ^ key)` so its leaf terminator lands at `units[1]`.
        units[key as usize] = ((1u32 ^ (key as u32)) << 10) | (1 << 8) | (key as u32);
        units[1] = leaf_val | (1 << 31);
        let mut out = Vec::with_capacity(4 + units.len() * 4 + norm_pool.len());
        out.extend_from_slice(&((units.len() * 4) as u32).to_le_bytes());
        for u in units {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out.extend_from_slice(norm_pool);
        out
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    fn build_charsmap_raw(entries: &[(&[u8], u32)], norm_pool: &[u8]) -> Vec<u8> {
        let mut pairs: Vec<(Vec<u8>, u32)> = entries
            .iter()
            .filter(|(k, _)| !k.is_empty())
            .map(|(k, v)| (k.to_vec(), *v))
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let trie_bytes = yada::builder::DoubleArrayBuilder::build(&pairs).unwrap();
        let mut out = Vec::with_capacity(4 + trie_bytes.len() + norm_pool.len());
        out.extend_from_slice(&(trie_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&trie_bytes);
        out.extend_from_slice(norm_pool);
        out
    }

    #[test]
    fn fast_standalone_ranges_match_uax29_exhaustively() {
        // Verify that among all 16,384 ASCII pairs, only CR + LF merges into one grapheme.
        for a in 0u8..128 {
            let arr_a = [a];
            let sa = std::str::from_utf8(&arr_a).unwrap();
            for b in 0u8..128 {
                let pair = [a, b];
                let s = std::str::from_utf8(&pair).unwrap();
                let g: Vec<&str> = s.graphemes(true).collect();
                if a == b'\r' && b == b'\n' {
                    assert_eq!(g, vec![s], "CR + LF must merge");
                } else {
                    let arr_b = [b];
                    let sb = std::str::from_utf8(&arr_b).unwrap();
                    assert_eq!(g, vec![sa, sb], "ASCII pair ({a:#04x}, {b:#04x})");
                }
            }
        }

        // Cross-range pair checks: `is_fast_arabic_letter_2byte` × itself (all 45 × 45 pairs).
        let arabic_cps: Vec<u32> = (0x0621..=0x064A).chain([0x060C, 0x061B, 0x061F]).collect();
        for &cp1 in &arabic_cps {
            assert!(is_fast_arabic_letter_2byte(cp1));
            let c1 = char::from_u32(cp1).unwrap();
            let mut b1 = [0u8; 4];
            let s1: &str = c1.encode_utf8(&mut b1);
            for &cp2 in &arabic_cps {
                let c2 = char::from_u32(cp2).unwrap();
                let mut b2 = [0u8; 4];
                let s2: &str = c2.encode_utf8(&mut b2);
                let pair = format!("{s1}{s2}");
                let g: Vec<&str> = pair.graphemes(true).collect();
                assert_eq!(g, vec![s1, s2], "Arabic U+{cp1:04X} + U+{cp2:04X}");
            }
        }

        // Cross-range pair checks: boundary endpoints and representatives from every
        // `is_fast_standalone_3byte` sub-range paired against every other sub-range.
        let standalone_reps: &[u32] = &[
            0x3001, 0x3002, 0x3008, 0x3011, 0x3014, 0x301F, // CJK punctuation
            0x3041, 0x3096, // Hiragana
            0x30A1, 0x30FA, // Katakana
            0x3400, 0x4DBF, // CJK Ext A
            0x4E00, 0x9FFF, // CJK Unified
            0xAC00, 0xD7A3, // Hangul Syllables
            0xFF01, 0xFF0F, 0xFF1A, 0xFF20, 0xFF3B, 0xFF40, 0xFF5B, 0xFF5E, // Fullwidth
        ];
        for &cp in standalone_reps {
            assert!(is_fast_standalone_3byte(cp), "U+{cp:04X}");
        }
        for &cp1 in standalone_reps {
            let mut b1 = [0u8; 4];
            let s1: &str = char::from_u32(cp1).unwrap().encode_utf8(&mut b1);
            for &cp2 in standalone_reps {
                let mut b2 = [0u8; 4];
                let s2: &str = char::from_u32(cp2).unwrap().encode_utf8(&mut b2);
                let pair = format!("{s1}{s2}");
                let g: Vec<&str> = pair.graphemes(true).collect();
                assert_eq!(g, vec![s1, s2], "3-byte U+{cp1:04X} + U+{cp2:04X}");
            }
            for &ar_cp in &[0x0621u32, 0x064A, 0x060C, 0x061F] {
                let mut b2 = [0u8; 4];
                let s2: &str = char::from_u32(ar_cp).unwrap().encode_utf8(&mut b2);
                for pair in [format!("{s1}{s2}"), format!("{s2}{s1}")] {
                    let g: Vec<&str> = pair.graphemes(true).collect();
                    assert_eq!(g.len(), 2, "3-byte/Arabic {pair:?}");
                }
            }
        }

        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            if is_fast_standalone_3byte(cp) || is_fast_arabic_letter_2byte(cp) {
                let mut buf = [0u8; 4];
                let s_ch = ch.encode_utf8(&mut buf);
                for next in ["a", " ", "\r", "\n", "\0", "\x7f", "\x01"] {
                    let pair = format!("{s_ch}{next}");
                    let g: Vec<&str> = pair.graphemes(true).collect();
                    assert_eq!(g, vec![s_ch, next], "U+{cp:04X} + {next:?}");
                }
                for prev in ["a", "日", "あ", "한", "ا", "😀", "\u{200d}"] {
                    let pair = format!("{prev}{s_ch}");
                    let g: Vec<&str> = pair.graphemes(true).collect();
                    assert_eq!(g, vec![prev, s_ch], "{prev:?} + U+{cp:04X}");
                }
            }
        }
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn matches_spm_oracle_on_edge_cases() {
        let blob = build_charsmap(&[
            (b"\r\n", "CRLF"),
            (b"\r", "CR"),
            (b"\n", "LF"),
            (b"\x01", ""),
            (b"A\xcc\x81", "\u{00C1}"),
            (b"\xe3\x80\x80", " "),
        ]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();

        let cases = [
            ("", "", false),
            ("hello world", "hello world", false),
            // Both `\r` and `\r\n` exist as leaves, so `first_match` picks the shortest prefix `\r` -> "CR".
            ("\r\n", "CR", true),
            ("\r\r\n\n", "CRCRLF", true),
            ("a\r\nb\rc\nd\x01e", "aCRbCRcLFde", true),
            ("A\u{0301}", "\u{00C1}", true),
            ("A\u{0301}B", "\u{00C1}B", true),
            ("AB", "AB", false),
            (
                "\u{3000}日本語\n\t한국어 العربية",
                " 日本語LF\t한국어 العربية",
                true,
            ),
            ("ا\u{064B}ب", "ا\u{064B}ب", false),
            ("한\u{11A8}글", "한\u{11A8}글", false),
            (
                "🇷🇸🇮🇴 1\u{fe0f}\u{20e3} 👩\u{200d}🔬",
                "🇷🇸🇮🇴 1\u{fe0f}\u{20e3} 👩\u{200d}🔬",
                false,
            ),
            ("e\u{0301}\u{0323}", "e\u{0301}\u{0323}", false),
            ("\0\r\n\0", "\0CR\0", true),
            ("日\u{0301}本", "日\u{0301}本", false),
        ];
        for (input, expected, expected_owned) in cases {
            let a = fast.normalize(input).unwrap();
            let b = oracle.normalize(input).unwrap();
            assert_eq!(a.as_ref(), b.as_ref(), "oracle mismatch on {input:?}");
            assert_eq!(
                a.as_ref(),
                expected,
                "explicit output mismatch on {input:?}"
            );
            assert_eq!(
                matches!(a, Cow::Owned(_)),
                expected_owned,
                "expected Cow::Owned={expected_owned} on {input:?}"
            );
            assert_eq!(
                matches!(a, Cow::Owned(_)),
                matches!(b, Cow::Owned(_)),
                "Cow mismatch on {input:?}"
            );
        }

        // Also verify `\r\n -> "CRLF"` hits directly when `\r` has no standalone leaf.
        let blob_crlf = build_charsmap(&[
            (b"\r\n", "CRLF"),
            (b"\n", "LF"),
            (b"\x01", ""),
            (b"A\xcc\x81", "\u{00C1}"),
            (b"\xe3\x80\x80", " "),
        ]);
        let fast_crlf = PrecompiledNormalizer::from_charsmap(&blob_crlf).unwrap();
        let oracle_crlf = Precompiled::from(&blob_crlf).unwrap();
        for (input, expected, expected_owned) in [
            ("\r\n", "CRLF", true),
            ("a\r\nb\nc", "aCRLFbLFc", true),
            ("A\u{0301}\u{3000}\x01", "\u{00C1} ", true),
        ] {
            let a = fast_crlf.normalize(input).unwrap();
            let b = oracle_crlf.normalize(input).unwrap();
            assert_eq!(a.as_ref(), b.as_ref(), "oracle mismatch on {input:?}");
            assert_eq!(a.as_ref(), expected, "explicit mismatch on {input:?}");
            assert_eq!(matches!(a, Cow::Owned(_)), expected_owned);
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn ascii_followed_by_non_ascii_combining_and_zwj_matches_oracle() {
        // B1: printable ASCII (0x20..=0x7E) merges with Extend / ZWJ / SpacingMark under
        // UAX #29 GB9/GB9a, so ALL ASCII fast paths must fall back to GraphemeCursor when
        // followed by a non-ASCII byte.
        let blob = build_charsmap(&[
            ("\u{0340}".as_bytes(), "\u{0300}"),
            (b"Q", "q"),
            (b" ", ""),
            (b"\x01", ""),
            (" \u{0903}".as_bytes(), "SP"),
            (b"X", "x"),
            ("X\u{0301}".as_bytes(), "Xacute"),
            ("Y\u{0301}".as_bytes(), "Yacute"),
        ]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();

        let cases = [
            ("q\u{0340}\u{0301}", "q\u{0300}\u{0301}", true),
            ("q\u{0340}\u{200D}", "q\u{0300}\u{200D}", true),
            ("Q\u{0301}", "q", true),
            ("QB", "qB", true),
            // 3-byte grapheme `" \u{0301}"` (< 6 bytes): `transform` matches prefix `" "` -> `""`.
            (" \u{0301}", "", true),
            (" ", "", true),
            // 4-byte grapheme `" \u{0903}"` (< 6 bytes): `transform` matches shortest prefix `" "` -> `""`.
            (" \u{0903}", "", true),
            (" \u{0903}\u{200D}", "\u{0903}\u{200D}", true),
            // Both `"X"` and `"X\u{0301}"` exist as leaves: `first_match` picks shortest prefix `"X"` -> `"x"`.
            ("X\u{0301}", "x", true),
            ("XB", "xB", true),
            // Only `"Y\u{0301}"` exists: GB9 merges `Y` + `\u{0301}`, hitting the 3-byte rule, while `"YB"` stays Borrowed.
            ("Y\u{0301}", "Yacute", true),
            ("YB", "YB", false),
            // Control byte 0x01 breaks before non-ASCII via UAX #29 GB4 even when followed by combining mark.
            ("\x01\u{0301}", "\u{0301}", true),
        ];
        for (input, expected, expected_owned) in cases {
            let a = fast.normalize(input).unwrap();
            let b = oracle.normalize(input).unwrap();
            assert_eq!(a.as_ref(), b.as_ref(), "oracle mismatch on {input:?}");
            assert_eq!(a.as_ref(), expected, "B1 mismatch on {input:?}");
            assert_eq!(matches!(a, Cow::Owned(_)), expected_owned);
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }

        // Verify GB9a SpacingMark multi-byte match when `" "` has no shorter 1-byte leaf.
        let blob_sp = build_charsmap(&[(" \u{0903}".as_bytes(), "SP")]);
        let fast_sp = PrecompiledNormalizer::from_charsmap(&blob_sp).unwrap();
        let oracle_sp = Precompiled::from(&blob_sp).unwrap();
        let a = fast_sp.normalize(" \u{0903}").unwrap();
        let b = oracle_sp.normalize(" \u{0903}").unwrap();
        assert_eq!(a.as_ref(), b.as_ref());
        assert_eq!(a.as_ref(), "SP");
        assert!(matches!(a, Cow::Owned(_)));
        assert!(matches!(b, Cow::Owned(_)));

        // Also verify rule for `" \u{0301}" -> ""` hits via GraphemeCursor.
        let blob_del = build_charsmap(&[(" \u{0301}".as_bytes(), "")]);
        let fast_del = PrecompiledNormalizer::from_charsmap(&blob_del).unwrap();
        let oracle_del = Precompiled::from(&blob_del).unwrap();
        let a = fast_del.normalize(" \u{0301}").unwrap();
        let b = oracle_del.normalize(" \u{0301}").unwrap();
        assert_eq!(a.as_ref(), "");
        assert_eq!(a.as_ref(), b.as_ref());
        assert!(matches!(a, Cow::Owned(_)));
        assert!(matches!(b, Cow::Owned(_)));
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn ascii_delete_with_non_ascii_continuation_matches_oracle() {
        // B2: single-byte deletion `(b"A", "")` must not be lost when a multi-byte rule
        // `(b"A\xcc\x81", "X")` shares the same lead byte.
        let blob = build_charsmap(&[(b"A", ""), (b"A\xcc\x81", "X"), (b"B", "Y")]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();

        let cases = [
            ("AB", "Y", true),
            ("A", "", true),
            ("AA", "", true),
            // Both `"A"` and `"A\u{0301}"` are leaves, so `first_match` picks shortest prefix `"A"` -> `""`.
            ("A\u{0301}", "", true),
            ("A\u{0301}B", "Y", true),
            // 7-byte grapheme (>= 6 bytes): per-char fallback still deletes `A`.
            (
                "A\u{0301}\u{0323}\u{0302}",
                "\u{0301}\u{0323}\u{0302}",
                true,
            ),
        ];
        for (input, expected, expected_owned) in cases {
            let a = fast.normalize(input).unwrap();
            let b = oracle.normalize(input).unwrap();
            assert_eq!(a.as_ref(), b.as_ref(), "oracle mismatch on {input:?}");
            assert_eq!(a.as_ref(), expected, "B2 mismatch on {input:?}");
            assert_eq!(matches!(a, Cow::Owned(_)), expected_owned);
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn four_byte_ivs_after_3byte_matches_oracle() {
        // M2: 4-byte UTF-8 lead bytes (`0xF0..=0xF4`) immediately following a 3-byte CJK
        // character (such as CJK IVS `"一\u{E0100}"`) must not be misdecoded as 3-byte.
        let blob = build_charsmap(&[
            ("一".as_bytes(), "ONE"),
            ("一\u{E0100}".as_bytes(), "IVS"),
            ("\u{E0100}".as_bytes(), "VS17"),
            ("二".as_bytes(), "TWO"),
        ]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();

        let cases = [
            ("一\u{E0100}", "ONEVS17", true),
            ("一\u{E0100}二", "ONEVS17TWO", true),
            ("一二", "ONETWO", true),
        ];
        for (input, expected, expected_owned) in cases {
            let a = fast.normalize(input).unwrap();
            let b = oracle.normalize(input).unwrap();
            assert_eq!(a.as_ref(), expected, "M2 mismatch on {input:?}");
            assert_eq!(a.as_ref(), b.as_ref(), "oracle mismatch on {input:?}");
            assert_eq!(matches!(a, Cow::Owned(_)), expected_owned);
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }

        // Without an IVS rule, `"一\u{E0100}"` is one 7-byte grapheme (>= 6 bytes), so
        // per-char normalization maps `"一"` -> `"ONE"` and keeps `"\u{E0100}"`.
        let blob_no_ivs = build_charsmap(&[("一".as_bytes(), "ONE")]);
        let fast2 = PrecompiledNormalizer::from_charsmap(&blob_no_ivs).unwrap();
        let oracle2 = Precompiled::from(&blob_no_ivs).unwrap();
        let a = fast2.normalize("一\u{E0100}").unwrap();
        let b = oracle2.normalize("一\u{E0100}").unwrap();
        assert_eq!(a.as_ref(), "ONE\u{E0100}");
        assert_eq!(a.as_ref(), b.as_ref());
        assert!(matches!(a, Cow::Owned(_)));
        assert!(matches!(b, Cow::Owned(_)));
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn cr_lf_absent_or_non_matching_preserves_borrow() {
        // `b'\r'` absent from root.
        let blob = build_charsmap(&[(b"\n", " ")]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();
        for (s, expected, expected_owned) in [
            ("\r\n", "\r ", true),
            ("a\r\nb", "a\r b", true),
            ("a\nb", "a b", true),
        ] {
            let a = fast.normalize(s).unwrap();
            let b = oracle.normalize(s).unwrap();
            assert_eq!(a.as_ref(), b.as_ref());
            assert_eq!(a.as_ref(), expected);
            assert_eq!(matches!(a, Cow::Owned(_)), expected_owned);
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }

        // m3: `b'\r'` present in root via `b"\rX"`, with no `b"\r\n"`, `b"\r"`, or `b"\n"` leaf.
        let blob_rx = build_charsmap(&[(b"\rX", "Y")]);
        let fast_rx = PrecompiledNormalizer::from_charsmap(&blob_rx).unwrap();
        let oracle_rx = Precompiled::from(&blob_rx).unwrap();
        for s in ["\r\n", "a\r\nb", "a\rxb"] {
            let a = fast_rx.normalize(s).unwrap();
            let b = oracle_rx.normalize(s).unwrap();
            assert_eq!(a.as_ref(), s);
            assert_eq!(a.as_ref(), b.as_ref());
            assert!(matches!(a, Cow::Borrowed(_)), "expected Borrowed on {s:?}");
            assert!(matches!(b, Cow::Borrowed(_)));
        }

        // `b"\rX"` + `b"\n"`: CR+LF must replace `\n` while keeping `\r`.
        let blob_rx_n = build_charsmap(&[(b"\rX", "Y"), (b"\n", "N")]);
        let fast_rx_n = PrecompiledNormalizer::from_charsmap(&blob_rx_n).unwrap();
        let oracle_rx_n = Precompiled::from(&blob_rx_n).unwrap();
        let a = fast_rx_n.normalize("a\r\nb").unwrap();
        let b = oracle_rx_n.normalize("a\r\nb").unwrap();
        assert_eq!(a.as_ref(), "a\rNb");
        assert_eq!(a.as_ref(), b.as_ref());
        assert!(matches!(a, Cow::Owned(_)));
        assert!(matches!(b, Cow::Owned(_)));
    }

    #[test]
    fn malformed_and_unterminated_leaf_handling() {
        // M1.1: Final entry in `normalized` pool without trailing `\0`.
        let no_nul = build_single_ascii_raw(b'A', 0, b"hello");
        let fast = PrecompiledNormalizer::from_charsmap(&no_nul).unwrap();
        let oracle = Precompiled::from(&no_nul).unwrap();
        assert_eq!(fast.compiled.first_match(b"A"), Some("hello"));
        assert_eq!(oracle.transform("A"), Some("hello"));
        assert_eq!(
            fast.compiled.ascii[b'A' as usize],
            SingleOp::Replace { offset: 0, len: 5 }
        );

        // M1.2: Out-of-bounds leaf value must degrade to Identity, never Delete.
        let oob = build_single_ascii_raw(b'A', 999, b"X\0");
        let fast_oob = PrecompiledNormalizer::from_charsmap(&oob).unwrap();
        assert_eq!(fast_oob.compiled.ascii[b'A' as usize], SingleOp::Identity);
        assert_eq!(fast_oob.compiled.first_match(b"A"), None);

        // M1.3: Leaf pointing to a UTF-8 continuation byte must degrade to Identity, never Delete.
        let mid_utf8 = build_single_ascii_raw(b'A', 1, "日\0".as_bytes());
        let fast_mid = PrecompiledNormalizer::from_charsmap(&mid_utf8).unwrap();
        assert_eq!(fast_mid.compiled.ascii[b'A' as usize], SingleOp::Identity);
        assert_eq!(fast_mid.compiled.first_match(b"A"), None);

        // M1.4: Empty normalized pool with leaf offset 0 -> valid empty replacement (Delete).
        let empty_del = build_single_ascii_raw(b'A', 0, b"");
        let fast_del = PrecompiledNormalizer::from_charsmap(&empty_del).unwrap();
        let oracle_del = Precompiled::from(&empty_del).unwrap();
        assert_eq!(fast_del.compiled.ascii[b'A' as usize], SingleOp::Delete);
        assert_eq!(fast_del.compiled.first_match(b"A"), Some(""));
        assert_eq!(oracle_del.transform("A"), Some(""));
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn malformed_and_unterminated_leaf_normalize_matches_oracle() {
        let no_nul = build_charsmap_raw(&[(b"A", 0), (b"B", 2)], b"XY PQ");
        let fast = PrecompiledNormalizer::from_charsmap(&no_nul).unwrap();
        let oracle = Precompiled::from(&no_nul).unwrap();
        for (s, expected) in [("AB", "XY PQ PQ"), ("A", "XY PQ"), ("B", " PQ"), ("Z", "Z")] {
            let a = fast.normalize(s).unwrap();
            let b = oracle.normalize(s).unwrap();
            assert_eq!(a.as_ref(), expected);
            assert_eq!(a.as_ref(), b.as_ref());
            assert_eq!(matches!(a, Cow::Owned(_)), matches!(b, Cow::Owned(_)));
        }

        let oob = build_charsmap_raw(&[(b"A", 999), (b"B", 0)], b"X\0");
        let fast_oob = PrecompiledNormalizer::from_charsmap(&oob).unwrap();
        assert_eq!(fast_oob.compiled.ascii[b'A' as usize], SingleOp::Identity);
        assert_eq!(
            fast_oob.compiled.ascii[b'B' as usize],
            SingleOp::Replace { offset: 0, len: 1 }
        );
        let a = fast_oob.normalize("A").unwrap();
        assert_eq!(a.as_ref(), "A");
        assert!(matches!(a, Cow::Borrowed(_)));
        let ab = fast_oob.normalize("AB").unwrap();
        assert_eq!(ab.as_ref(), "AX");
        assert!(matches!(ab, Cow::Owned(_)));

        let mid_utf8 = build_charsmap_raw(&[(b"A", 1), (b"B", 0)], "日\0".as_bytes());
        let fast_mid = PrecompiledNormalizer::from_charsmap(&mid_utf8).unwrap();
        assert_eq!(fast_mid.compiled.ascii[b'A' as usize], SingleOp::Identity);
        let a = fast_mid.normalize("A").unwrap();
        assert_eq!(a.as_ref(), "A");
        assert!(matches!(a, Cow::Borrowed(_)));
        let ab = fast_mid.normalize("AB").unwrap();
        assert_eq!(ab.as_ref(), "A日");
        assert!(matches!(ab, Cow::Owned(_)));

        // Malformed `b"\r"` leaf + valid `b"\n"` leaf: `first_match(b"\r\n") == None`, so
        // `b"\r"` stays identity and `b"\n"` transforms via precomputed `map.ascii[b'\n']`.
        let bad_cr_good_lf = build_charsmap_raw(&[(b"\r", 999), (b"\n", 0)], b"N\0");
        let fast_crlf = PrecompiledNormalizer::from_charsmap(&bad_cr_good_lf).unwrap();
        let a = fast_crlf.normalize("a\r\nb").unwrap();
        assert_eq!(a.as_ref(), "a\rNb");
        assert!(matches!(a, Cow::Owned(_)));
    }

    #[cfg(any(feature = "unigram", feature = "wordpiece"))]
    #[test]
    fn long_regional_indicator_sequence_matches_oracle() {
        // Long Regional Indicator sequence (4,096 `"🇦"` = 8,192 RI codepoints): reusing one
        // `GraphemeCursor` keeps `ris_count` state across consecutive fallback graphemes so
        // segmentation stays O(N) rather than O(N^2).
        let blob = build_charsmap(&[
            (b"\n", "LF"),
            ("日".as_bytes(), "JI"),
            ("🇦".as_bytes(), "RI"),
        ]);
        let fast = PrecompiledNormalizer::from_charsmap(&blob).unwrap();
        let oracle = Precompiled::from(&blob).unwrap();

        let even_ri = "🇦".repeat(4096);
        let odd_ri = "🇦".repeat(4095);
        for s in [&even_ri, &odd_ri] {
            let a = fast.normalize(s).unwrap();
            let b = oracle.normalize(s).unwrap();
            assert_eq!(a.as_ref(), b.as_ref());
            assert_eq!(a.as_ref(), "RI".repeat(s.chars().count()));
            assert!(matches!(a, Cow::Owned(_)));
            assert!(matches!(b, Cow::Owned(_)));
        }

        // Borrowed parity when no RI rule exists, plus fast-path -> fallback transitions
        // exercising `set_cursor` after CR+LF, ASCII, 2-byte Arabic, and 3-byte CJK jumps.
        let blob_no_ri = build_charsmap(&[(b"\n", "LF")]);
        let fast_no_ri = PrecompiledNormalizer::from_charsmap(&blob_no_ri).unwrap();
        let oracle_no_ri = Precompiled::from(&blob_no_ri).unwrap();
        let a_borrow = fast_no_ri.normalize(&even_ri).unwrap();
        let b_borrow = oracle_no_ri.normalize(&even_ri).unwrap();
        assert_eq!(a_borrow.as_ref(), b_borrow.as_ref());
        assert!(matches!(a_borrow, Cow::Borrowed(_)));
        assert!(matches!(b_borrow, Cow::Borrowed(_)));

        let mixed = "a\r\n日🇦🇦ب🇦🇦🇦\r\n日🇦".repeat(128);
        let a_mixed = fast.normalize(&mixed).unwrap();
        let b_mixed = oracle.normalize(&mixed).unwrap();
        assert_eq!(a_mixed.as_ref(), b_mixed.as_ref());
        assert_eq!(
            a_mixed.as_ref(),
            mixed
                .replace('\n', "LF")
                .replace('日', "JI")
                .replace('🇦', "RI")
        );
    }

    #[test]
    fn rejects_malformed_charsmap() {
        assert!(PrecompiledNormalizer::from_charsmap(&[]).is_err());
        assert!(PrecompiledNormalizer::from_charsmap(&[1, 2, 3]).is_err());
        assert!(PrecompiledNormalizer::from_charsmap(&100u32.to_le_bytes()).is_err());
        // Invalid UTF-8 in normalized pool
        let mut bad = 0u32.to_le_bytes().to_vec();
        bad.extend_from_slice(&[0xFF, 0xFE]);
        assert!(PrecompiledNormalizer::from_charsmap(&bad).is_err());
    }
}
