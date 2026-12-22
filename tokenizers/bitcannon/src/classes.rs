//! The class-run family: `\w+|[^\w\s]+`, BERT's basic split, digit runs, punctuation isolation.
//! Not regex-shaped -- these cut where the atom class changes, so one shape
//! (`class_runs_into<DROP, ISOLATE, KEEP_A>`) covers all of them. Plus `CharDelimiterSplit`, the
//! only one that keys on a literal char rather than an atom class.

use crate::classify::safe::classify_ascii_byte;
use crate::classify::{CONT, mask};
use crate::simd::safe::{ascii_letter64_arr, eq64_arr, is_all_ascii64, range64_arr};
use crate::{AUX_NONE, Out, Span, TagBlk, blocks, build_block_tags, build_block_tags_fused, emit};

/// Which bit-planes of the bit-field tag are needed to evaluate a `u16` class mask.
const fn plane_mask(m: u16) -> u8 {
    match m {
        0 => 0,
        mask::WORD => 0x20,    // bit 5 (FLAG_WORD)
        mask::NUMERIC => 0x10, // bit 4 (FLAG_NUMERIC)
        mask::PUNCT => 0x0E,   // bits 1, 2, 3 (p3 & !p2 & !p1)
        mask::WS => 0x0F,      // bits 0..3 (!p3 & p2 & (p1 | p0))
        _ => 0x3F,             // arbitrary custom mask: all lo4 + WORD + NUMERIC
    }
}

/// Evaluate a `const` class mask directly from the extracted tag bit-planes (zero LUT).
#[inline(always)]
fn eval_mask<const M: u16>(b: &TagBlk, valid: u64) -> u64 {
    match M {
        0 => 0,
        mask::WORD => b.p5,
        mask::NUMERIC => b.p4,
        mask::PUNCT => b.p3 & !b.p2 & !b.p1,
        mask::WS => !b.p3 & b.p2 & (b.p1 | b.p0),
        _ => {
            // General fallback for arbitrary user masks over the 15 coarse bits.
            let (p0, p1, p2, p3, p4, p5) = (b.p0, b.p1, b.p2, b.p3, b.p4, b.p5);
            let mut acc = 0u64;
            let lm = !p3 & !p2 & valid;
            if M & (1 << 0) != 0 { acc |= lm & !p1 & !p0; }
            if M & (1 << 1) != 0 { acc |= lm & !p1 & p0; }
            if M & (1 << 2) != 0 { acc |= lm & p1 & !p0; }
            if M & (1 << 3) != 0 { acc |= (lm & p1 & p0) | (p3 & !p2 & p1 & p5); }
            let num = !p3 & p2 & !p1 & !p0;
            if M & (1 << 4) != 0 { acc |= num & p5; }
            if M & (1 << 5) != 0 { acc |= !p3 & p2 & !p1 & p0; }
            if M & (1 << 6) != 0 { acc |= !p3 & p2 & p1 & !p0; }
            if M & (1 << 7) != 0 { acc |= !p3 & p2 & p1 & p0; }
            if M & (1 << 8) != 0 { acc |= p3 & !p2 & !p1 & !p0; }
            let punct = p3 & !p2 & !p1 & p0;
            if M & (1 << 9) != 0 { acc |= punct & !p5; }
            if M & (1 << 10) != 0 { acc |= p3 & !p2 & p1 & !p0 & !p5; }
            let ctrl = p3 & !p2 & p1 & p0;
            if M & (1 << 11) != 0 { acc |= ctrl & !p5 & !p4; }
            if M & (1 << 12) != 0 { acc |= (num & !p5) | (ctrl & p4); }
            if M & (1 << 13) != 0 { acc |= punct & p5; }
            acc
        }
    }
}

streams!(
    /// One block's class streams.
    Cls {
        lead,
        cont,
        dropped,
        isolate,
        keep_a,
        other
    }
);

const fn is_standard_mask(m: u16) -> bool {
    matches!(m, 0 | mask::WORD | mask::NUMERIC | mask::PUNCT | mask::WS)
}

#[inline(always)]
fn eval_mask_ascii<const M: u16>(chunk: &[u8; 64]) -> u64 {
    match M {
        0 => 0,
        mask::WS => range64_arr(chunk, 0x09, 4) | eq64_arr(chunk, b' '),
        mask::NUMERIC => range64_arr(chunk, b'0', 9),
        mask::WORD => ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9) | eq64_arr(chunk, b'_'),
        mask::PUNCT => {
            range64_arr(chunk, 0x21, 0x5D)
                & !(ascii_letter64_arr(chunk) | range64_arr(chunk, b'0', 9))
        }
        _ => unreachable!(),
    }
}

/// Decode the class streams directly from bit-field tags (when `!FUSED`) or directly from `text`
/// (when `FUSED`, using the pure-ASCII 64B range→bitmask fast path).
fn cls<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (Cls, u8) {
    if FUSED
        && len == 64
        && is_standard_mask(DROP)
        && is_standard_mask(ISOLATE)
        && is_standard_mask(KEEP_A)
    {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let dropped = eval_mask_ascii::<DROP>(chunk);
            let isolate = eval_mask_ascii::<ISOLATE>(chunk) & !dropped;
            let keep_a = eval_mask_ascii::<KEEP_A>(chunk) & !(dropped | isolate);
            let c = Cls {
                lead: !0u64,
                cont: 0,
                dropped,
                isolate,
                keep_a,
                other: !(dropped | isolate | keep_a),
            };
            return (c, classify_ascii_byte(chunk[63]));
        }
    }
    let mask = plane_mask(DROP) | plane_mask(ISOLATE) | plane_mask(KEEP_A);
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (b, last_tag) = if FUSED {
        build_block_tags_fused::<{ AUX_NONE }>(text, base, len, mask, cur_tag, false)
    } else {
        build_block_tags::<{ AUX_NONE }>(text, tags, base, len, mask, cur_tag, false)
    };
    let dropped = eval_mask::<DROP>(&b, valid);
    let isolate = eval_mask::<ISOLATE>(&b, valid) & !dropped;
    let keep_a = eval_mask::<KEEP_A>(&b, valid) & !(dropped | isolate);
    let c = Cls {
        lead: valid & !b.cont,
        cont: b.cont,
        dropped,
        isolate,
        keep_a,
        other: valid & !(dropped | isolate | keep_a),
    };
    (c, last_tag)
}

/// No-`push` class-family pre-tokenizer core: writes spans into the preallocated `out` slice and
/// returns the count. Pass `tags = &[]` (or call [`class_runs_into_fused`]) to skip `classify`.
#[must_use]
pub fn class_runs_into<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        class_runs_inner::<DROP, ISOLATE, KEEP_A, true>(text, tags, starts, fake, out)
    } else {
        class_runs_inner::<DROP, ISOLATE, KEEP_A, false>(text, tags, starts, fake, out)
    }
}

/// Fused class-family pre-tokenizer core with zero `tags` buffer.
#[must_use]
pub fn class_runs_into_fused<const DROP: u16, const ISOLATE: u16, const KEEP_A: u16>(
    text: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
    out: &mut [Span],
) -> usize {
    class_runs_inner::<DROP, ISOLATE, KEEP_A, true>(text, &[], starts, fake, out)
}

fn class_runs_inner<
    const DROP: u16,
    const ISOLATE: u16,
    const KEEP_A: u16,
    const FUSED: bool,
>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    fake: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(
        (FUSED || tags.len() >= ntext)
            && starts.len() >= nblk
            && fake.len() >= nblk
            && out.len() >= ntext
    );
    blocks(
        ntext,
        &mut *starts,
        Some(fake),
        CONT,
        |base, len, seed| cls::<DROP, ISOLATE, KEEP_A, FUSED>(text, tags, base, len, seed),
        |x, _| {
            let (cur, bk) = (&x.cur, &x.bk);
            Out {
                // a token opens at each run start — and at every ISOLATE char, since there one char
                // is one token. A dropped run opens one too, so that whatever preceded it closes
                // there; `flag` marks it as not a token of its own.
                st: (cur.keep_a & !bk.keep_a)
                    | (cur.other & !bk.other)
                    | (cur.dropped & !bk.dropped)
                    | cur.isolate,
                patch: 0,
                flag: cur.dropped,
            }
        },
    );
    emit(starts, fake, nblk, ntext, out)
}

/// `Split(char, Removed)` — the only pre-tokenizer that keys on a *literal char* rather than an atom
/// class, so it scans bytes directly (no classify pass). UTF-8 is self-synchronizing, so the
/// delimiter's byte pattern only matches on char boundaries.
pub struct CharDelimiterSplit(pub char);
impl CharDelimiterSplit {
    /// Split on the literal char (`Removed`): writes the gaps between delimiters into `out`
    /// (len >= `text.len()`) and returns the count. Straight off [`crate::literal`] — no atom
    /// classification, UTF-8 is self-synchronising so the char's bytes only match on boundaries.
    #[inline]
    #[must_use]
    pub fn pre_tokenize(&self, text: &[u8], _tags: &mut [u8], out: &mut [Span]) -> usize {
        debug_assert!(out.len() >= text.len());
        let mut buf = [0u8; 4];
        let delim = self.0.encode_utf8(&mut buf).as_bytes();
        let Ok(lit) = crate::literal::Literal::new(delim) else {
            return 0;
        };
        let (n, dl) = (text.len(), delim.len());
        let (mut start, mut w) = (0usize, 0usize);
        for m in lit.matches(text) {
            if m > start {
                out[w] = Span::new(start as u32, m as u32);
                w += 1;
            }
            start = m + dl;
        }
        if start < n {
            out[w] = Span::new(start as u32, n as u32);
            w += 1;
        }
        w
    }
}
