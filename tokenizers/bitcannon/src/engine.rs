//! Block-wise bitstream execution engine: block driver, fused tag-plane builder, and span emitters.

use crate::Span;
use crate::bitops::shr1;
use crate::classify::Tag;

/// A grammar's compact per-block bit-planes passed through [`blocks`].
///
/// Storing only compact bit-planes (5–8 `u64`s) instead of 15–16 derived class streams, and
/// keeping only `pv_cont` + scalar edge bits instead of a full previous-block struct, cuts live
/// register state across block builders by >75% (eliminating stack spills on aarch64 and x86_64).
pub(crate) trait Block: Copy + Default {
    fn cont(&self) -> u64;
}

/// Everything a rule needs about one block, prepared once by [`blocks`] instead of re-derived by
/// every grammar: the current and next compact planes, the previous block's continuation bits, and
/// the block geometry.
pub(crate) struct Ctx<C> {
    pub cur: C,
    /// the next block's compact planes (all-zero past the last)
    pub nx: C,
    /// previous block's continuation bits (only the top 3 bits are read by `to_lead`)
    pub pv_cont: u64,
    pub bi: usize,
    pub base: usize,
    pub len: usize,
    /// bits inside this block (`!0` for a full one)
    pub valid: u64,
    pub last_blk: bool,
    /// lead bytes inside this block (`valid & !cur.cont()`)
    pub lead: u64,
    /// this position is the LAST byte of its char (the input's final byte counts)
    pub lb: u64,
    /// the input's final byte as a bit, else 0
    pub eof: u64,
}

/// What a rule returns for its block: the token-start bitmap and a patch OR-ed into the *previous*
/// block (a char straddling the edge lands its lead in the word already written).
pub(crate) struct Out {
    pub st: u64,
    pub patch: u64,
}

/// Drive a grammar block by block with one block of lookahead.
///
/// This owns everything that is *not* grammar — block geometry, the fill-seed threading, the
/// current/next rotation, `lead`, `lb`, the eof bit, and the starts assembly. `rule` also gets
/// `starts` because `anl` retracts a start it committed in an earlier block.
#[inline]
pub(crate) fn blocks<C, S, B, R>(
    ntext: usize,
    starts: &mut [u64],
    seed0: S,
    mut build: B,
    mut rule: R,
) where
    C: Block,
    B: FnMut(usize, usize, S) -> (C, S),
    R: FnMut(&Ctx<C>, &mut [u64]) -> Out,
{
    let mut seed = seed0;
    let nblk = ntext.div_ceil(64);
    let blen = |bi: usize| (ntext - bi * 64).min(64);
    let mut pv_cont = 0u64;
    let (mut cur, s) = build(0, blen(0), seed);
    seed = s;

    for bi in 0..nblk {
        let base = bi * 64;
        let len = blen(bi);
        let last_blk = base + len == ntext;
        // built BEFORE this block is processed, which is what makes `nx` bit-0 lookahead exact
        let nx = if last_blk {
            C::default()
        } else {
            let (c, s) = build(base + 64, blen(bi + 1), seed);
            seed = s;
            c
        };
        let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
        let eof = if last_blk { 1u64 << (len - 1) } else { 0 };
        let lead = valid & !cur.cont();
        let nx_lead0 = !last_blk && (nx.cont() & 1 == 0);
        let lb = (shr1(lead, nx_lead0) & valid) | eof;
        let ctx = Ctx {
            cur,
            nx,
            pv_cont,
            bi,
            base,
            len,
            valid,
            last_blk,
            lead,
            lb,
            eof,
        };
        let o = rule(&ctx, starts);
        let mut st = o.st & lead;
        if bi == 0 {
            st |= 1; // position 0 always opens a token
        }
        starts[bi] = st;
        if bi > 0 {
            starts[bi - 1] |= o.patch;
        }
        pv_cont = cur.cont();
        cur = nx;
    }
}

/// Named bit-plane selection masks for [`build_block_tags`].
pub(crate) mod plane {
    /// Low 4 bits (`p0..p3`, the `lo4` atom discriminant).
    pub const LO4: u8 = 0x0F;
    /// Planes `p1` and `p3` (sufficient for `ClassMask::PUNCT = p3 & !p1`).
    pub const PUNCT: u8 = 0x0A;
    /// Plane `p4` (`FLAG_NUMERIC`).
    pub const NUMERIC: u8 = 0x10;
    /// Plane `p5` (`FLAG_WORD`).
    pub const WORD: u8 = 0x20;
    /// Plane `p6` (`FLAG_HAN`).
    pub const HAN: u8 = 0x40;
}

/// Bit-planes extracted directly from filled bit-field tags (zero dynamic LUT).
/// `p0..p3` = bits 0..3 (`lo4`), `p4` = `FLAG_NUMERIC`, `p5` = `FLAG_WORD`, `p6` = `FLAG_HAN`.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TagBlk {
    pub cont: u64,
    pub p0: u64,
    pub p1: u64,
    pub p2: u64,
    pub p3: u64,
    pub p4: u64,
    pub p5: u64,
    pub p6: u64,
    pub aux: u64,
}

/// Fused LUT-free block builder: classifies `text[base..base+len]` into a stack `[u8; 64]` on the
/// fly (zero heap `tags` buffer), skipping `any64`/`fill_cont16`/CJK checks on pure-ASCII 64B blocks.
#[inline]
pub(crate) fn build_block_tags<const NEED_CJK: bool>(
    text: &[u8],
    base: usize,
    len: usize,
    mask: u8,
    cur_tag: Tag,
    cur_aux: bool,
) -> (TagBlk, Tag) {
    let mut local_tags = [0u8; 64];
    if len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if crate::simd::is_all_ascii64(chunk) {
            crate::classify::classify_ascii64(chunk, &mut local_tags);
            return crate::simd::build64_tags_ascii(&local_tags, mask);
        }
        crate::classify::classify_block_into(text, base, 64, &mut local_tags);
        return crate::simd::build64_tags_arr::<NEED_CJK>(
            text,
            base,
            &local_tags,
            mask,
            cur_tag,
            cur_aux,
        );
    }
    crate::classify::classify_block_into(text, base, len, &mut local_tags);
    build_block_tags_slice::<NEED_CJK>(text, &local_tags[..len], base, mask, cur_tag, cur_aux)
}

#[inline]
fn build_block_tags_slice<const NEED_CJK: bool>(
    text: &[u8],
    tag_slice: &[u8],
    base: usize,
    mask: u8,
    cur_tag: Tag,
    cur_aux: bool,
) -> (TagBlk, Tag) {
    let mut b = TagBlk::default();
    let mut tag = cur_tag.to_u8();
    let mut aux = cur_aux;
    for (i, &t) in tag_slice.iter().enumerate() {
        let p = base + i;
        let bit = 1u64 << i;
        if t == Tag::CONT.to_u8() {
            b.cont |= bit;
        } else {
            tag = t;
            aux = NEED_CJK && is_cjk_at(text, p);
        }
        if mask & 0x01 != 0 {
            b.p0 |= bit * u64::from(tag & 0x01 != 0);
        }
        if mask & 0x02 != 0 {
            b.p1 |= bit * u64::from(tag & 0x02 != 0);
        }
        if mask & 0x04 != 0 {
            b.p2 |= bit * u64::from(tag & 0x04 != 0);
        }
        if mask & 0x08 != 0 {
            b.p3 |= bit * u64::from(tag & 0x08 != 0);
        }
        if mask & 0x10 != 0 {
            b.p4 |= bit * u64::from(tag & 0x10 != 0);
        }
        if mask & 0x20 != 0 {
            b.p5 |= bit * u64::from(tag & 0x20 != 0);
        }
        if mask & 0x40 != 0 {
            b.p6 |= bit * u64::from(tag & 0x40 != 0);
        }
        if NEED_CJK {
            b.aux |= bit * u64::from(aux);
        }
    }
    (b, Tag::from_raw(tag))
}

/// DeepSeek Split-2's isolated range: Han U+4E00..9FA5 ∪ Hiragana/Katakana U+3040..30FF
/// (all 3-byte UTF-8, lead bytes `0xE3..=0xE9`).
#[inline]
pub(crate) fn is_cjk_at(text: &[u8], p: usize) -> bool {
    let b = text[p];
    if !(0xE3..=0xE9).contains(&b) || p + 2 >= text.len() {
        return false;
    }
    let cp = ((b as u32 & 0x0F) << 12)
        | ((text[p + 1] as u32 & 0x3F) << 6)
        | (text[p + 2] as u32 & 0x3F);
    (0x4E00..=0x9FA5).contains(&cp) || (0x3040..=0x30FF).contains(&cp)
}

/// Emit `dst.len()` spans for one 64-byte block's non-zero `starts` word using a 4-way unrolled
/// `trailing_zeros` loop with an exact 0..3 remainder switch.
///
/// Why `chunks_exact_mut(4)` + exact `match` tail: 4-way unrolling exposes `trailing_zeros` ILP
/// (`m0..m3` clear sequentially while `tzcnt` executes in parallel), and the exact remainder switch
/// eliminates data-dependent loop-exit branch mispredicts (+24–69%).
#[inline(always)]
fn emit_word(mut m: u64, base: u32, open: &mut u32, dst: &mut [Span]) {
    let mut cur = *open;
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for c in chunks {
        let m0 = m;
        let m1 = m0 & (m0 - 1);
        let m2 = m1 & (m1 - 1);
        let m3 = m2 & (m2 - 1);
        m = m3 & (m3 - 1);
        let p0 = base + m0.trailing_zeros();
        let p1 = base + m1.trailing_zeros();
        let p2 = base + m2.trailing_zeros();
        let p3 = base + m3.trailing_zeros();
        c[0] = Span::new(cur, p0);
        c[1] = Span::new(p0, p1);
        c[2] = Span::new(p1, p2);
        c[3] = Span::new(p2, p3);
        cur = p3;
    }
    match rem {
        [r0] => {
            let p0 = base + m.trailing_zeros();
            *r0 = Span::new(cur, p0);
            cur = p0;
        }
        [r0, r1] => {
            let m1 = m & (m - 1);
            let p0 = base + m.trailing_zeros();
            let p1 = base + m1.trailing_zeros();
            *r0 = Span::new(cur, p0);
            *r1 = Span::new(p0, p1);
            cur = p1;
        }
        [r0, r1, r2] => {
            let m1 = m & (m - 1);
            let m2 = m1 & (m1 - 1);
            let p0 = base + m.trailing_zeros();
            let p1 = base + m1.trailing_zeros();
            let p2 = base + m2.trailing_zeros();
            *r0 = Span::new(cur, p0);
            *r1 = Span::new(p0, p1);
            *r2 = Span::new(p1, p2);
            cur = p2;
        }
        _ => {}
    }
    *open = cur;
}

/// Convert a `starts` bitmap into contiguous `[start, end)` token spans (used by all 8 regex
/// grammars, where every start opens a real token and bit 0 is always set).
pub(crate) fn emit_spans(starts: &[u64], nblk: usize, n: usize, out: &mut [Span]) -> usize {
    let (mut w, mut open) = (0usize, 0u32);
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let m = if bi == 0 { word & !1 } else { word };
        if m == 0 {
            continue;
        }
        let cnt = m.count_ones() as usize;
        emit_word(m, (bi * 64) as u32, &mut open, &mut out[w..w + cnt]);
        w += cnt;
    }
    out[w] = Span::new(open, n as u32);
    w + 1
}

/// Append contiguous `[start, end)` token spans from `starts` directly into `out`, staging each
/// 64-byte block in an L1-resident `[Span; 64]` buffer (100% safe, zero full-buffer memset,
/// zero intermediate DRAM copy).
pub(crate) fn emit_spans_vec(starts: &[u64], nblk: usize, n: usize, out: &mut Vec<Span>) {
    out.reserve(n);
    let mut buf = [Span::default(); 64];
    let mut open = 0u32;
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let m = if bi == 0 { word & !1 } else { word };
        if m == 0 {
            continue;
        }
        let cnt = m.count_ones() as usize;
        emit_word(m, (bi * 64) as u32, &mut open, &mut buf[..cnt]);
        out.extend_from_slice(&buf[..cnt]);
    }
    out.push(Span::new(open, n as u32));
}

/// Convert a `starts` bitmap into spans where bits also set in `fake` close the previous token
/// without opening a new one (how [`crate::ClassSplit`] drops whitespace/punctuation runs).
pub(crate) fn emit_spans_masked(
    starts: &[u64],
    fake: &[u64],
    nblk: usize,
    n: usize,
    out: &mut [Span],
) -> usize {
    let (mut w, mut open) = (0usize, u32::MAX);
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let mut m = word;
        let fw = fake[bi];
        let base = (bi * 64) as u32;
        while m != 0 {
            let t = m.trailing_zeros();
            let pos = base + t;
            if open != u32::MAX {
                out[w] = Span::new(open, pos);
                w += 1;
            }
            open = if (fw >> t) & 1 != 0 { u32::MAX } else { pos };
            m &= m - 1;
        }
    }
    if open != u32::MAX {
        out[w] = Span::new(open, n as u32);
        w += 1;
    }
    w
}

/// Append masked spans from `(starts, fake)` directly into `out` (100% safe, zero DRAM copy).
pub(crate) fn emit_spans_masked_vec(
    starts: &[u64],
    fake: &[u64],
    nblk: usize,
    n: usize,
    out: &mut Vec<Span>,
) {
    out.reserve(n);
    let mut buf = [Span::default(); 64];
    let mut open = u32::MAX;
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let mut m = word;
        let fw = fake[bi];
        let base = (bi * 64) as u32;
        let mut k = 0usize;
        while m != 0 {
            let t = m.trailing_zeros();
            let pos = base + t;
            if open != u32::MAX {
                buf[k] = Span::new(open, pos);
                k += 1;
            }
            open = if (fw >> t) & 1 != 0 { u32::MAX } else { pos };
            m &= m - 1;
        }
        if k != 0 {
            out.extend_from_slice(&buf[..k]);
        }
    }
    if open != u32::MAX {
        out.push(Span::new(open, n as u32));
    }
}

/// Lazy iterator over token [`Span`]s yielded directly from a [`crate::Scratch`] bitmap.
///
/// Returned by [`crate::Splitter::spans`]. Avoids materializing an intermediate `Vec<Span>` when
/// the consumer can process tokens in a single pass.
///
/// # Example
/// ```
/// use bitcannon::{Grammar, Scratch, Splitter};
///
/// let mut scratch = Scratch::new();
/// let text = "Hello, world!";
/// let tokens: Vec<&str> = Grammar::O200k
///     .spans(text, &mut scratch)
///     .map(|s| s.as_str(text))
///     .collect();
/// assert_eq!(tokens, ["Hello", ",", " world", "!"]);
/// ```
#[derive(Debug, Clone)]
pub struct Spans<'a>(SpansInner<'a>);

#[derive(Debug, Clone)]
enum SpansInner<'a> {
    Empty,
    Contiguous {
        starts: &'a [u64],
        bi: usize,
        word: u64,
        open: u32,
        end: u32,
    },
    Masked {
        starts: &'a [u64],
        fake: &'a [u64],
        bi: usize,
        word: u64,
        fw: u64,
        open: u32,
        end: u32,
        done: bool,
    },
    Slice(core::slice::Iter<'a, Span>),
}

impl<'a> Spans<'a> {
    #[inline]
    pub(crate) fn empty() -> Self {
        Self(SpansInner::Empty)
    }

    #[inline]
    pub(crate) fn from_contiguous(starts: &'a [u64], n: usize) -> Self {
        if n == 0 {
            return Self::empty();
        }
        let nblk = n.div_ceil(64);
        let starts = &starts[..nblk];
        Self(SpansInner::Contiguous {
            starts,
            bi: 0,
            word: starts[0] & !1,
            open: 0,
            end: n as u32,
        })
    }

    #[inline]
    pub(crate) fn from_masked(starts: &'a [u64], fake: &'a [u64], n: usize) -> Self {
        if n == 0 {
            return Self::empty();
        }
        let nblk = n.div_ceil(64);
        let starts = &starts[..nblk];
        let fake = &fake[..nblk];
        Self(SpansInner::Masked {
            starts,
            fake,
            bi: 0,
            word: starts[0],
            fw: fake[0],
            open: u32::MAX,
            end: n as u32,
            done: false,
        })
    }

    #[inline]
    pub(crate) fn from_slice(spans: &'a [Span]) -> Self {
        Self(SpansInner::Slice(spans.iter()))
    }
}

impl Iterator for Spans<'_> {
    type Item = Span;

    #[inline]
    fn next(&mut self) -> Option<Span> {
        match &mut self.0 {
            SpansInner::Empty => None,
            SpansInner::Contiguous {
                starts,
                bi,
                word,
                open,
                end,
            } => {
                if *open == u32::MAX {
                    return None;
                }
                while *word == 0 {
                    *bi += 1;
                    if *bi >= starts.len() {
                        let span = Span::new(*open, *end);
                        *open = u32::MAX;
                        return Some(span);
                    }
                    *word = starts[*bi];
                }
                let pos = ((*bi * 64) as u32) + word.trailing_zeros();
                *word &= *word - 1;
                let span = Span::new(*open, pos);
                *open = pos;
                Some(span)
            }
            SpansInner::Masked {
                starts,
                fake,
                bi,
                word,
                fw,
                open,
                end,
                done,
            } => {
                if *done {
                    return None;
                }
                loop {
                    while *word != 0 {
                        let t = word.trailing_zeros();
                        *word &= *word - 1;
                        let pos = ((*bi * 64) as u32) + t;
                        let prev_open = *open;
                        *open = if (*fw >> t) & 1 != 0 { u32::MAX } else { pos };
                        if prev_open != u32::MAX {
                            return Some(Span::new(prev_open, pos));
                        }
                    }
                    *bi += 1;
                    if *bi >= starts.len() {
                        *done = true;
                        if *open != u32::MAX {
                            let span = Span::new(*open, *end);
                            *open = u32::MAX;
                            return Some(span);
                        }
                        return None;
                    }
                    *word = starts[*bi];
                    *fw = fake[*bi];
                }
            }
            SpansInner::Slice(iter) => iter.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.0 {
            SpansInner::Empty => (0, Some(0)),
            SpansInner::Contiguous { open, end, .. } => {
                if *open == u32::MAX {
                    (0, Some(0))
                } else {
                    (1, Some((*end - *open) as usize))
                }
            }
            SpansInner::Masked {
                done, open, end, ..
            } => {
                if *done {
                    (0, Some(0))
                } else if *open != u32::MAX {
                    (1, Some((*end - *open) as usize))
                } else {
                    (0, Some(*end as usize))
                }
            }
            SpansInner::Slice(iter) => iter.size_hint(),
        }
    }
}

impl core::iter::FusedIterator for Spans<'_> {}
