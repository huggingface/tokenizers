//! Context-guarded multi-byte character atoms + char-bigram cut filter for byte-level BPE.
//!
//! `SparseFold` only folds a character when *no* vocab token anywhere can steal its boundary bytes
//! (a global guard). On vocabularies like Llama-3, stray partial-UTF-8 fragment tokens disqualify
//! almost every CJK character globally, forcing 30-90 byte CJK pretokens to merge from raw bytes.
//!
//! [`CharAtoms`] relaxes that guard to a per-occurrence check:
//! 1. A 2..=4-byte UTF-8 character `c` is an atom if its bytes self-assemble via BPE to a single
//!    token `t` at max rank `r`, and `t` participates in no merge with rank `<= r`.
//! 2. Its [`AtomRule`] records every fragment token in the vocab that could span across `c`'s left
//!    or right boundary (`heads` / `tails`), filtered by 256-bit `before` / `after` byte sets (one
//!    bit test per side, false >99% of the time).
//! 3. [`CharAtoms::bigrams`] is a 64 KB Bloom filter of every adjacent complete-character pair
//!    appearing inside any vocab token. Whenever two adjacent atoms are not joinable, no merge can
//!    cross between them, so a long CJK run splits into independent 1-3 atom segments.
//!
//! # Credit
//!
//! Inspired by [`fastokens`](https://github.com/crusoecloud/fastokens) (`CharAtoms` and
//! `merge_with_atoms` in `crusoecloud/fastokens#74` and `#98`), which showed where our global
//! `SparseFold` guard was leaving multi-byte CJK/non-Latin throughput on the table.

use ahash::AHashMap;

use crate::models::bpe::tables::{BpeTables, ID_MASK, NO_SYMBOL};
use crate::models::bpe::{MergeMap, Vocab};
use crate::utils::byte_level::char_to_byte;

const ATOM_ID_BITS: u32 = 18;
const ATOM_ID_MASK: u32 = (1 << ATOM_ID_BITS) - 1;
const ATOM_SEG_MAX: usize = 32;
const LONG_ATOM_RUN: usize = 32;
const FRAG_MAX: usize = 8;

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct AtomRule {
    before: [u64; 4],
    after: [u64; 4],
    head_km: Vec<(u64, u64)>,
    tail_km: Vec<(u64, u64)>,
    long_heads: Vec<Box<[u8]>>,
    long_tails: Vec<Box<[u8]>>,
}

pub(crate) struct CharAtoms {
    /// BMP codepoint -> `rule_ix << ATOM_ID_BITS | internal_id`, or `u32::MAX`. Empty when disabled.
    bmp: Box<[u32]>,
    /// Astral codepoints (> 0xFFFF) -> `(internal_id, rule_ix)`.
    astral: AHashMap<u32, (u32, u32)>,
    /// Deduplicated boundary rules; `rules[0]` is empty (unconditional atom).
    rules: Vec<AtomRule>,
    /// 64 KB (512K-bit) Bloom filter of adjacent char pairs appearing in any vocab token.
    bigrams: Box<[u64]>,
    /// Per-64-codepoint BMP block heuristics (mirrors `fastokens::CharAtoms`).
    good: [u64; 16],
    fair: [u64; 16],
    some: [u64; 16],
}

impl CharAtoms {
    pub(crate) fn empty() -> Self {
        Self {
            bmp: Box::new([]),
            astral: AHashMap::default(),
            rules: vec![AtomRule::default()],
            bigrams: Box::new([0]),
            good: [0; 16],
            fair: [0; 16],
            some: [0; 16],
        }
    }

    pub(crate) fn build(
        vocab: &Vocab,
        merges: &MergeMap,
        internal_id_map: &[u32],
        byte_internal: &[u32; 256],
        min_rank_left: &[u32],
        min_rank_right: &[u32],
        unmap: &[u32],
    ) -> Self {
        let mut heads: AHashMap<Vec<u8>, Vec<Box<[u8]>>> = AHashMap::new();
        let mut tails: AHashMap<Vec<u8>, Vec<Box<[u8]>>> = AHashMap::new();
        let mut candidates: Vec<(u32, u32, Vec<u8>)> = Vec::new();

        // 512K-bit (64 KB) Bloom filter for adjacent complete UTF-8 char bigrams in the vocab.
        const BIGRAM_BITS: usize = 1 << 19;
        let mut bigrams = vec![0u64; BIGRAM_BITS / 64].into_boxed_slice();

        for (tok, &ext_id) in vocab.iter() {
            let Some(r) = tok.chars().map(char_to_byte).collect::<Option<Vec<u8>>>() else {
                continue;
            };
            if r.is_empty() {
                continue;
            }
            // Record leading continuation bytes (fragment tails)
            let lead_cont = r.iter().take_while(|&&x| x & 0xC0 == 0x80).count().min(3);
            if lead_cont > 0 && lead_cont < r.len() {
                tails
                    .entry(r[..lead_cont].to_vec())
                    .or_default()
                    .push(r[lead_cont..].into());
            }
            // Record trailing incomplete UTF-8 char (fragment heads)
            if let Some(p) = r.iter().rposition(|&x| x & 0xC0 != 0x80) {
                let need = match r[p] {
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF7 => 4,
                    _ => 1,
                };
                if r.len() - p < need && p > 0 {
                    heads
                        .entry(r[p..].to_vec())
                        .or_default()
                        .push(r[..p].into());
                }
            }
            // Record char bigrams for any valid UTF-8 sub-runs inside `r`
            let mut pos = lead_cont;
            let mut prev_cp = u32::MAX;
            while pos < r.len() {
                let b0 = r[pos];
                let clen = match b0 {
                    0x00..=0x7F => 1,
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => {
                        prev_cp = u32::MAX;
                        pos += 1;
                        continue;
                    }
                };
                if pos + clen > r.len() {
                    break;
                }
                if let Ok(s) = std::str::from_utf8(&r[pos..pos + clen]) {
                    let cp = s.chars().next().unwrap() as u32;
                    if prev_cp != u32::MAX {
                        let bit =
                            Self::bigram_bit(((prev_cp as u64) << 21) | (cp as u64), BIGRAM_BITS);
                        bigrams[bit >> 6] |= 1u64 << (bit & 63);
                    }
                    prev_cp = cp;
                    pos += clen;
                } else {
                    prev_cp = u32::MAX;
                    pos += 1;
                }
            }
            // Single multi-byte UTF-8 character candidate
            if (2..=4).contains(&r.len())
                && let Ok(sch) = std::str::from_utf8(&r)
                && sch.chars().count() == 1
            {
                candidates.push((ext_id, sch.chars().next().unwrap() as u32, r));
            }
        }

        if candidates.is_empty() {
            return Self::empty();
        }

        let iid = |external: u32| -> u32 {
            internal_id_map
                .get(external as usize)
                .copied()
                .unwrap_or(NO_SYMBOL)
        };

        let mut rules = vec![AtomRule::default()];
        let mut rule_ix: AHashMap<AtomRule, u32> = AHashMap::new();
        let mut bmp = vec![u32::MAX; 0x10000];
        let mut astral: AHashMap<u32, (u32, u32)> = AHashMap::new();
        let mut rule_head_counts: Vec<usize> = vec![0];

        let pack8 = |f: &[u8]| {
            let mut x = [0u8; 8];
            x[..f.len()].copy_from_slice(f);
            u64::from_le_bytes(x)
        };
        let low_mask = |l: usize| {
            if l == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * l)) - 1
            }
        };

        for (ext_id, cp, r) in candidates {
            let target_int = iid(ext_id);
            if target_int == NO_SYMBOL {
                continue;
            }
            // Replay BPE over the character's raw bytes
            let mut w: Vec<u32> = r.iter().map(|&b| byte_internal[b as usize]).collect();
            if w.contains(&NO_SYMBOL) {
                continue;
            }
            let mut max_rank = 0u32;
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..w.len().saturating_sub(1) {
                    let pair = (unmap[w[i] as usize], unmap[w[i + 1] as usize]);
                    if let Some(&(rk, prod)) = merges.get(&pair)
                        && best.is_none_or(|(brk, _, _)| rk < brk)
                    {
                        best = Some((rk, i, iid(prod)));
                    }
                }
                let Some((rk, i, prod)) = best else { break };
                max_rank = max_rank.max(rk);
                w[i] = prod;
                w.remove(i + 1);
            }
            let min_op =
                min_rank_left[target_int as usize].min(min_rank_right[target_int as usize]);
            if w != [target_int] || min_op <= max_rank {
                continue;
            }

            let mut raw_heads: Vec<Box<[u8]>> = Vec::new();
            let mut raw_tails: Vec<Box<[u8]>> = Vec::new();
            let mut before = [0u64; 4];
            let mut after = [0u64; 4];
            for k in 1..r.len() {
                if let Some(hs) = heads.get(&r[..k]) {
                    for h in hs {
                        let last = h[h.len() - 1];
                        before[(last >> 6) as usize] |= 1u64 << (last & 63);
                        raw_heads.push(h.clone());
                    }
                }
                if let Some(ts) = tails.get(&r[k..]) {
                    for tl in ts {
                        let first = tl[0];
                        after[(first >> 6) as usize] |= 1u64 << (first & 63);
                        raw_tails.push(tl.clone());
                    }
                }
            }
            raw_heads.sort();
            raw_heads.dedup();
            raw_tails.sort();
            raw_tails.dedup();

            let head_count = raw_heads.len();
            let ix = if raw_heads.is_empty() && raw_tails.is_empty() {
                0u32
            } else {
                let head_km: Vec<(u64, u64)> = raw_heads
                    .iter()
                    .filter(|h| h.len() <= FRAG_MAX)
                    .map(|h| {
                        let sh = 64 - 8 * h.len() as u32;
                        (pack8(h) << sh, low_mask(h.len()) << sh)
                    })
                    .collect();
                let tail_km: Vec<(u64, u64)> = raw_tails
                    .iter()
                    .filter(|t| t.len() <= FRAG_MAX)
                    .map(|t| (pack8(t), low_mask(t.len())))
                    .collect();
                let long_heads: Vec<Box<[u8]>> = raw_heads
                    .into_iter()
                    .filter(|h| h.len() > FRAG_MAX)
                    .collect();
                let long_tails: Vec<Box<[u8]>> = raw_tails
                    .into_iter()
                    .filter(|t| t.len() > FRAG_MAX)
                    .collect();
                let rule = AtomRule {
                    before,
                    after,
                    head_km,
                    tail_km,
                    long_heads,
                    long_tails,
                };
                *rule_ix.entry(rule.clone()).or_insert_with(|| {
                    rules.push(rule);
                    rule_head_counts.push(head_count);
                    (rules.len() - 1) as u32
                })
            };

            if cp < 0x10000 {
                if target_int <= ATOM_ID_MASK && ix < (u32::MAX >> ATOM_ID_BITS) {
                    bmp[cp as usize] = (ix << ATOM_ID_BITS) | target_int;
                }
            } else {
                astral.insert(cp, (target_int, ix));
            }
        }

        let mut good = [0u64; 16];
        let mut fair = [0u64; 16];
        let mut some = [0u64; 16];
        for block in 0..1024usize {
            let (mut atoms, mut head_sum) = (0usize, 0usize);
            for &e in &bmp[block << 6..(block + 1) << 6] {
                if e == u32::MAX {
                    continue;
                }
                atoms += 1;
                let rix = (e >> ATOM_ID_BITS) as usize;
                if rules[rix].before[2] != 0 {
                    head_sum += rule_head_counts[rix];
                }
            }
            if atoms > 0 {
                some[block >> 6] |= 1u64 << (block & 63);
            }
            if atoms >= 8 && head_sum <= 8 * atoms {
                good[block >> 6] |= 1u64 << (block & 63);
            }
            if atoms >= 8 && head_sum <= 32 * atoms {
                fair[block >> 6] |= 1u64 << (block & 63);
            }
        }

        Self {
            bmp: bmp.into_boxed_slice(),
            astral,
            rules,
            bigrams,
            good,
            fair,
            some,
        }
    }

    #[inline(always)]
    fn bigram_bit(key: u64, bits: usize) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (bits - 1)
    }

    #[inline(always)]
    pub(crate) fn joinable(&self, a: u32, b: u32) -> bool {
        let bit = Self::bigram_bit(((a as u64) << 21) | (b as u64), self.bigrams.len() * 64);
        // SAFETY: `bit < self.bigrams.len() * 64`.
        unsafe { (*self.bigrams.get_unchecked(bit >> 6) >> (bit & 63)) & 1 != 0 }
    }

    #[inline(always)]
    pub(crate) fn pays_off(&self, bytes: &[u8]) -> bool {
        if self.bmp.is_empty() {
            return false;
        }
        let Some(k) = bytes.iter().position(|&b| b >= 0x80) else {
            return false;
        };
        let b0 = bytes[k] as u32;
        let at = |j: usize| bytes.get(k + j).map_or(0, |&b| (b as u32) & 0x3F);
        let cp = match b0 {
            0xC0..=0xDF => ((b0 & 0x1F) << 6) | at(1),
            0xE3..=0xED => return true, // CJK / Kana / Hangul
            0xE0..=0xEF => ((b0 & 0x0F) << 12) | (at(1) << 6) | at(2),
            _ => return bytes.len() > LONG_ATOM_RUN,
        };
        let (w, bit) = ((cp >> 12) as usize, (cp >> 6) & 63);
        (self.good[w] >> bit) & 1 != 0
            || (bytes.len() > 16 && (self.fair[w] >> bit) & 1 != 0)
            || (bytes.len() > LONG_ATOM_RUN && (self.some[w] >> bit) & 1 != 0)
    }

    #[inline(always)]
    fn bit(set: &[u64; 4], k: u8) -> bool {
        (set[(k >> 6) as usize] >> (k & 63)) & 1 != 0
    }

    #[inline(always)]
    fn head_at(r: &AtomRule, b: &[u8], i: usize) -> bool {
        let w = if i >= 8 {
            u64::from_le_bytes(b[i - 8..i].try_into().unwrap())
        } else {
            let mut x = [0u8; 8];
            x[8 - i..].copy_from_slice(&b[..i]);
            u64::from_le_bytes(x)
        };
        r.head_km
            .iter()
            .fold(false, |hit, &(k, m)| hit | ((w & m) == k))
            || r.long_heads
                .iter()
                .any(|h| h.len() <= i && b[i - h.len()..i] == h[..])
    }

    #[inline(always)]
    fn tail_at(r: &AtomRule, b: &[u8], j: usize) -> bool {
        let left = b.len() - j;
        let w = if left >= 8 {
            u64::from_le_bytes(b[j..j + 8].try_into().unwrap())
        } else {
            let mut x = [0u8; 8];
            x[..left].copy_from_slice(&b[j..]);
            u64::from_le_bytes(x)
        };
        r.tail_km
            .iter()
            .fold(false, |hit, &(k, m)| hit | ((w & m) == k))
            || r.long_tails
                .iter()
                .any(|t| t.len() <= left && b[j..j + t.len()] == t[..])
    }

    #[inline(always)]
    pub(crate) fn atom_at(&self, b: &[u8], i: usize, len: usize, cp: u32) -> Option<u32> {
        let (c, rule_ix) = if cp < 0x10000 {
            // SAFETY: caller checked `!self.bmp.is_empty()` and `cp < 0x10000`.
            let e = unsafe { *self.bmp.get_unchecked(cp as usize) };
            if e == u32::MAX {
                return None;
            }
            (e & ATOM_ID_MASK, e >> ATOM_ID_BITS)
        } else {
            *self.astral.get(&cp)?
        };
        // SAFETY: `rule_ix` is an index into `self.rules`.
        let r = unsafe { self.rules.get_unchecked(rule_ix as usize) };
        let j = i + len;
        let before = i > 0 && Self::bit(&r.before, b[i - 1]);
        let after = j < b.len() && Self::bit(&r.after, b[j]);
        if (before && Self::head_at(r, b, i)) || (after && Self::tail_at(r, b, j)) {
            return None;
        }
        Some(c)
    }
}

/// Merge a small sub-segment of `n <= ATOM_SEG_MAX` internal symbols, appending the merged
/// internal ids to `out`.
#[inline(always)]
fn merge_atom_segment(
    tables: &BpeTables,
    seg: &mut [u32; ATOM_SEG_MAX],
    n: usize,
    out: &mut Vec<u32>,
) {
    match n {
        0 => {}
        1 => out.push(seg[0]),
        2 => {
            let v = tables.get_value(&seg[0], &seg[1]);
            if v == u64::MAX {
                out.push(seg[0]);
                out.push(seg[1]);
            } else {
                out.push((v & ID_MASK) as u32);
            }
        }
        _ => {
            let mut next = [0u8; ATOM_SEG_MAX];
            let mut prev = [0u8; ATOM_SEG_MAX];
            let mut vals = [u64::MAX; ATOM_SEG_MAX];
            for i in 0..n {
                next[i] = (i + 1) as u8;
                prev[i] = (i as u8).wrapping_sub(1);
            }
            for i in 0..n - 1 {
                vals[i] = tables.get_value(&seg[i], &seg[i + 1]);
            }
            loop {
                let mut best = u64::MAX;
                let mut i = 0usize;
                for (j, &v) in vals[..n - 1].iter().enumerate() {
                    if v < best {
                        best = v;
                        i = j;
                    }
                }
                if best == u64::MAX {
                    break;
                }
                let product = (best & ID_MASK) as u32;
                let dead = next[i] as usize;
                let new_right = next[dead] as usize;
                let left = prev[i] as usize;
                seg[i] = product;
                next[i] = new_right as u8;
                vals[dead] = u64::MAX;
                vals[i] = if new_right < n {
                    prev[new_right] = i as u8;
                    tables.get_value(&product, &seg[new_right])
                } else {
                    u64::MAX
                };
                if left < n {
                    vals[left] = tables.get_value(&seg[left], &product);
                }
            }
            let mut cur = 0usize;
            while cur < n {
                out.push(seg[cur]);
                cur = next[cur] as usize;
            }
        }
    }
}

/// Try merging `sequence` (byte-level, no affixes) using [`CharAtoms`] + bigram cuts.
/// Returns `true` if `symbols_out` was populated; `false` if no char folded or a sub-segment
/// overflowed `ATOM_SEG_MAX` (caller falls back to normal byte merging).
#[inline(never)]
pub(crate) fn merge_with_atoms(
    tables: &BpeTables,
    sequence: &str,
    symbols_out: &mut Vec<u32>,
) -> bool {
    let atoms = &tables.char_atoms;
    let bytes = sequence.as_bytes();
    let mut seg = [0u32; ATOM_SEG_MAX];
    let mut n = 0usize;
    let mut i = 0usize;
    let mut any = false;
    let mut prev_cp = u32::MAX;
    symbols_out.clear();

    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            let sym = tables.byte_internal[b0 as usize];
            if sym == NO_SYMBOL {
                return false;
            }
            if n == ATOM_SEG_MAX {
                return false;
            }
            seg[n] = sym;
            n += 1;
            prev_cp = u32::MAX;
            i += 1;
            continue;
        }
        let len = match b0 {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            _ => 4,
        };
        let at = |k: usize| (bytes[i + k] as u32) & 0x3F;
        let cp = match len {
            2 => ((b0 as u32 & 0x1F) << 6) | at(1),
            3 => ((b0 as u32 & 0x0F) << 12) | (at(1) << 6) | at(2),
            _ => ((b0 as u32 & 0x07) << 18) | (at(1) << 12) | (at(2) << 6) | at(3),
        };
        if let Some(c) = atoms.atom_at(bytes, i, len, cp) {
            if prev_cp != u32::MAX && !atoms.joinable(prev_cp, cp) {
                merge_atom_segment(tables, &mut seg, n, symbols_out);
                n = 0;
            }
            if n == ATOM_SEG_MAX {
                return false;
            }
            seg[n] = c;
            n += 1;
            any = true;
            prev_cp = cp;
        } else {
            for &x in &bytes[i..i + len] {
                let sym = tables.byte_internal[x as usize];
                if sym == NO_SYMBOL {
                    return false;
                }
                if n == ATOM_SEG_MAX {
                    return false;
                }
                seg[n] = sym;
                n += 1;
            }
            prev_cp = u32::MAX;
        }
        i += len;
    }

    if !any {
        return false;
    }
    merge_atom_segment(tables, &mut seg, n, symbols_out);
    true
}
