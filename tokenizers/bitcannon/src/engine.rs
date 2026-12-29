//! Block-wise bitstream execution engine: block driver, fused tag-plane builder, and span emitters.

use crate::Span;
use crate::bitops::shr1;
use crate::classify::Tag;

/// A grammar's compact per-block bit-planes passed through [`blocks`].
///
/// Storing only compact bit-planes (5–8 `u64`s) instead of 15–16 derived class streams, and
/// keeping only `prev_cont` + scalar edge bits instead of a full previous-block struct, cuts live
/// register state across block builders by >75% (eliminating stack spills on aarch64 and x86_64).
pub(crate) trait Block: Copy + Default {
    fn cont(&self) -> u64;
}

/// Everything a rule needs about one 64-byte block, prepared once by [`blocks`] instead of
/// re-derived by every grammar: the current and next compact planes, the previous block's
/// continuation bits, and the block geometry.
pub(crate) struct BlockCtx<B> {
    pub current: B,
    /// The next block's compact planes (all-zero past the last block).
    pub next: B,
    /// Previous block's continuation bits (only the top 3 bits are read by `to_lead`).
    pub prev_cont: u64,
    pub block_idx: usize,
    pub block_start: usize,
    pub block_len: usize,
    /// Bits inside this block (`!0` for a full 64-byte block).
    pub valid_mask: u64,
    pub is_last_block: bool,
    /// Lead bytes inside this block (`valid_mask & !current.cont()`).
    pub lead_mask: u64,
    /// This position is the LAST byte of its UTF-8 char (the input's final byte counts).
    pub last_byte_mask: u64,
    /// The input's final byte as a bit, else 0.
    pub eof_mask: u64,
}

/// What a rule returns for its block: the token-start bitmap and a patch OR-ed into the *previous*
/// block (a char straddling the edge lands its lead in the word already written).
pub(crate) struct BlockOut {
    pub starts: u64,
    pub prev_block_patch: u64,
}

/// Drive a grammar block by block with one block of lookahead.
///
/// Owns everything that is *not* grammar — block geometry, carry-state threading, current/next
/// rotation, `lead_mask`, `last_byte_mask`, `eof_mask`, and starts assembly. `rule` also gets
/// `starts` because `TrailingNewline` retracts a start committed in an earlier block.
#[inline]
pub(crate) fn blocks<B, S, Build, Rule>(
    text_len: usize,
    starts: &mut [u64],
    initial_carry: S,
    mut build: Build,
    mut rule: Rule,
) where
    B: Block,
    Build: FnMut(usize, usize, S) -> (B, S),
    Rule: FnMut(&BlockCtx<B>, &mut [u64]) -> BlockOut,
{
    let mut carry_state = initial_carry;
    let num_blocks = text_len.div_ceil(64);
    // Why pre-slice: lets LLVM prove `block_idx` and `block_idx - 1` are in-bounds inside the
    // loop, eliminating per-block `starts[block_idx]` / `starts[block_idx - 1]` bounds checks.
    let starts = &mut starts[..num_blocks];
    let calc_block_len = |block_idx: usize| (text_len - block_idx * 64).min(64);
    let mut prev_cont = 0u64;
    let (mut current, next_carry) = build(0, calc_block_len(0), carry_state);
    carry_state = next_carry;

    for block_idx in 0..num_blocks {
        let block_start = block_idx * 64;
        let block_len = calc_block_len(block_idx);
        let is_last_block = block_start + block_len == text_len;
        // Built BEFORE this block is processed, which makes `next` bit-0 lookahead exact.
        let next = if is_last_block {
            B::default()
        } else {
            let (next_block, next_carry) =
                build(block_start + 64, calc_block_len(block_idx + 1), carry_state);
            carry_state = next_carry;
            next_block
        };
        let valid_mask = if block_len == 64 {
            !0u64
        } else {
            (1u64 << block_len) - 1
        };
        let eof_mask = if is_last_block {
            1u64 << (block_len - 1)
        } else {
            0
        };
        let lead_mask = valid_mask & !current.cont();
        let next_is_lead0 = !is_last_block && (next.cont() & 1 == 0);
        let last_byte_mask = (shr1(lead_mask, next_is_lead0) & valid_mask) | eof_mask;
        let ctx = BlockCtx {
            current,
            next,
            prev_cont,
            block_idx,
            block_start,
            block_len,
            valid_mask,
            is_last_block,
            lead_mask,
            last_byte_mask,
            eof_mask,
        };
        let out = rule(&ctx, starts);
        let mut block_starts = out.starts & lead_mask;
        if block_idx == 0 {
            block_starts |= 1; // position 0 always opens a token
        }
        starts[block_idx] = block_starts;
        if block_idx > 0 {
            starts[block_idx - 1] |= out.prev_block_patch;
        }
        prev_cont = current.cont();
        current = next;
    }
}

/// Named bit-plane selection masks for [`build_block_tags`].
pub(crate) mod plane {
    /// Low 4 bits (`code_bit0..code_bit3`, the `code_nibble` atom discriminant).
    pub const LO4: u8 = 0x0F;
    /// Planes `code_bit1` and `code_bit3` (sufficient for `ClassMask::PUNCT = code_bit3 & !code_bit1`).
    pub const PUNCT: u8 = 0x0A;
    /// Plane `is_numeric` (`FLAG_NUMERIC`).
    pub const NUMERIC: u8 = 0x10;
    /// Plane `is_word` (`FLAG_WORD`).
    pub const WORD: u8 = 0x20;
    /// Plane `is_han` (`FLAG_HAN`).
    pub const HAN: u8 = 0x40;
}

/// Bit-planes extracted directly from filled bit-field tags (zero dynamic LUT).
/// `code_bit0..code_bit3` = bits 0..3 (`code_nibble`), `is_numeric` = `FLAG_NUMERIC`,
/// `is_word` = `FLAG_WORD`, `is_han` = `FLAG_HAN`.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TagPlanes {
    pub is_cont: u64,
    pub code_bit0: u64,
    pub code_bit1: u64,
    pub code_bit2: u64,
    pub code_bit3: u64,
    pub is_numeric: u64,
    pub is_word: u64,
    pub is_han: u64,
    pub cjk_mask: u64,
}

/// Fused LUT-free block builder: classifies `text[block_start..block_start+block_len]` into a
/// stack `[u8; 64]` on the fly (zero heap `tags` buffer), skipping `any64`/`fill_cont16`/CJK
/// checks on pure-ASCII 64B blocks.
#[inline]
pub(crate) fn build_block_tags<const NEED_CJK: bool>(
    text: &[u8],
    block_start: usize,
    block_len: usize,
    plane_mask: u8,
    prev_tag: Tag,
    prev_cjk: bool,
) -> (TagPlanes, Tag) {
    let mut local_tags = [0u8; 64];
    if block_len == 64 {
        let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
        if crate::simd::is_all_ascii64(chunk) {
            crate::classify::classify_ascii64(chunk, &mut local_tags);
            return crate::simd::build64_tags_ascii(&local_tags, plane_mask);
        }
        crate::classify::classify_block_into(text, block_start, 64, &mut local_tags);
        return crate::simd::build64_tags_arr::<NEED_CJK>(
            text,
            block_start,
            &local_tags,
            plane_mask,
            prev_tag,
            prev_cjk,
        );
    }
    crate::classify::classify_block_into(text, block_start, block_len, &mut local_tags);
    build_block_tags_slice::<NEED_CJK>(
        text,
        &local_tags[..block_len],
        block_start,
        plane_mask,
        prev_tag,
        prev_cjk,
    )
}

#[inline]
fn build_block_tags_slice<const NEED_CJK: bool>(
    text: &[u8],
    tag_slice: &[u8],
    block_start: usize,
    plane_mask: u8,
    prev_tag: Tag,
    prev_cjk: bool,
) -> (TagPlanes, Tag) {
    let mut planes = TagPlanes::default();
    let mut tag = prev_tag.to_u8();
    let mut is_cjk = prev_cjk;
    for (lane, &raw_tag) in tag_slice.iter().enumerate() {
        let byte_pos = block_start + lane;
        let bit = 1u64 << lane;
        if raw_tag == Tag::CONT.to_u8() {
            planes.is_cont |= bit;
        } else {
            tag = raw_tag;
            is_cjk = NEED_CJK && is_cjk_at(text, byte_pos);
        }
        if plane_mask & 0x01 != 0 {
            planes.code_bit0 |= bit * u64::from(tag & 0x01 != 0);
        }
        if plane_mask & 0x02 != 0 {
            planes.code_bit1 |= bit * u64::from(tag & 0x02 != 0);
        }
        if plane_mask & 0x04 != 0 {
            planes.code_bit2 |= bit * u64::from(tag & 0x04 != 0);
        }
        if plane_mask & 0x08 != 0 {
            planes.code_bit3 |= bit * u64::from(tag & 0x08 != 0);
        }
        if plane_mask & 0x10 != 0 {
            planes.is_numeric |= bit * u64::from(tag & 0x10 != 0);
        }
        if plane_mask & 0x20 != 0 {
            planes.is_word |= bit * u64::from(tag & 0x20 != 0);
        }
        if plane_mask & 0x40 != 0 {
            planes.is_han |= bit * u64::from(tag & 0x40 != 0);
        }
        if NEED_CJK {
            planes.cjk_mask |= bit * u64::from(is_cjk);
        }
    }
    (planes, Tag::from_raw(tag))
}

/// DeepSeek Split-2's isolated range: Han U+4E00..9FA5 ∪ Hiragana/Katakana U+3040..30FF
/// (all 3-byte UTF-8, lead bytes `0xE3..=0xE9`).
#[inline]
pub(crate) fn is_cjk_at(text: &[u8], byte_pos: usize) -> bool {
    let lead = text[byte_pos];
    if !(0xE3..=0xE9).contains(&lead) || byte_pos + 2 >= text.len() {
        return false;
    }
    let codepoint = ((lead as u32 & 0x0F) << 12)
        | ((text[byte_pos + 1] as u32 & 0x3F) << 6)
        | (text[byte_pos + 2] as u32 & 0x3F);
    (0x4E00..=0x9FA5).contains(&codepoint) || (0x3040..=0x30FF).contains(&codepoint)
}

/// Emit `dst.len()` spans for one 64-byte block's non-zero `starts` word using a 4-way unrolled
/// `trailing_zeros` loop with an exact 0..3 remainder switch.
///
/// Why `as_chunks_mut::<4>()` + exact `match` tail: 4-way unrolling exposes `trailing_zeros` ILP
/// (`mask0..mask3` clear sequentially while `tzcnt` executes in parallel), and the exact remainder
/// switch eliminates data-dependent loop-exit branch mispredicts (+24–69%).
#[inline(always)]
fn emit_word(mut mask: u64, block_start: u32, open: &mut u32, dst: &mut [Span]) {
    let mut token_start = *open;
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for chunk in chunks {
        let mask0 = mask;
        let mask1 = mask0 & (mask0 - 1);
        let mask2 = mask1 & (mask1 - 1);
        let mask3 = mask2 & (mask2 - 1);
        mask = mask3 & (mask3 - 1);
        let pos0 = block_start + mask0.trailing_zeros();
        let pos1 = block_start + mask1.trailing_zeros();
        let pos2 = block_start + mask2.trailing_zeros();
        let pos3 = block_start + mask3.trailing_zeros();
        chunk[0] = Span::new(token_start, pos0);
        chunk[1] = Span::new(pos0, pos1);
        chunk[2] = Span::new(pos1, pos2);
        chunk[3] = Span::new(pos2, pos3);
        token_start = pos3;
    }
    match rem {
        [slot0] => {
            let pos0 = block_start + mask.trailing_zeros();
            *slot0 = Span::new(token_start, pos0);
            token_start = pos0;
        }
        [slot0, slot1] => {
            let mask1 = mask & (mask - 1);
            let pos0 = block_start + mask.trailing_zeros();
            let pos1 = block_start + mask1.trailing_zeros();
            *slot0 = Span::new(token_start, pos0);
            *slot1 = Span::new(pos0, pos1);
            token_start = pos1;
        }
        [slot0, slot1, slot2] => {
            let mask1 = mask & (mask - 1);
            let mask2 = mask1 & (mask1 - 1);
            let pos0 = block_start + mask.trailing_zeros();
            let pos1 = block_start + mask1.trailing_zeros();
            let pos2 = block_start + mask2.trailing_zeros();
            *slot0 = Span::new(token_start, pos0);
            *slot1 = Span::new(pos0, pos1);
            *slot2 = Span::new(pos1, pos2);
            token_start = pos2;
        }
        _ => {}
    }
    *open = token_start;
}

/// Convert a `starts` bitmap into contiguous `[start, end)` token spans (used by all 8 regex
/// grammars, where every start opens a real token and bit 0 is always set).
pub(crate) fn emit_spans(
    starts: &[u64],
    num_blocks: usize,
    text_len: usize,
    out: &mut [Span],
) -> usize {
    let (mut written, mut open) = (0usize, 0u32);
    for (block_idx, &word) in starts.iter().enumerate().take(num_blocks) {
        let mask = if block_idx == 0 { word & !1 } else { word };
        if mask == 0 {
            continue;
        }
        let count = mask.count_ones() as usize;
        emit_word(
            mask,
            (block_idx * 64) as u32,
            &mut open,
            &mut out[written..written + count],
        );
        written += count;
    }
    out[written] = Span::new(open, text_len as u32);
    written + 1
}

/// Append contiguous `[start, end)` token spans from `starts` directly into `out`, staging each
/// 64-byte block in an L1-resident `[Span; 64]` buffer (100% safe, zero full-buffer memset,
/// zero intermediate DRAM copy).
pub(crate) fn emit_spans_vec(
    starts: &[u64],
    num_blocks: usize,
    text_len: usize,
    out: &mut Vec<Span>,
) {
    out.reserve(text_len);
    let mut buf = [Span::default(); 64];
    let mut open = 0u32;
    for (block_idx, &word) in starts.iter().enumerate().take(num_blocks) {
        let mask = if block_idx == 0 { word & !1 } else { word };
        if mask == 0 {
            continue;
        }
        let count = mask.count_ones() as usize;
        emit_word(mask, (block_idx * 64) as u32, &mut open, &mut buf[..count]);
        out.extend_from_slice(&buf[..count]);
    }
    out.push(Span::new(open, text_len as u32));
}

/// Convert a `starts` bitmap into spans where bits also set in `fake` close the previous token
/// without opening a new one (how [`crate::ClassSplit`] drops whitespace/punctuation runs).
pub(crate) fn emit_spans_masked(
    starts: &[u64],
    fake: &[u64],
    num_blocks: usize,
    text_len: usize,
    out: &mut [Span],
) -> usize {
    let (mut written, mut open) = (0usize, u32::MAX);
    for (block_idx, &word) in starts.iter().enumerate().take(num_blocks) {
        let mut mask = word;
        let fake_word = fake[block_idx];
        let block_start = (block_idx * 64) as u32;
        while mask != 0 {
            let bit_idx = mask.trailing_zeros();
            let pos = block_start + bit_idx;
            if open != u32::MAX {
                out[written] = Span::new(open, pos);
                written += 1;
            }
            open = if (fake_word >> bit_idx) & 1 != 0 {
                u32::MAX
            } else {
                pos
            };
            mask &= mask - 1;
        }
    }
    if open != u32::MAX {
        out[written] = Span::new(open, text_len as u32);
        written += 1;
    }
    written
}

/// Append masked spans from `(starts, fake)` directly into `out` (100% safe, zero DRAM copy).
pub(crate) fn emit_spans_masked_vec(
    starts: &[u64],
    fake: &[u64],
    num_blocks: usize,
    text_len: usize,
    out: &mut Vec<Span>,
) {
    out.reserve(text_len);
    let mut buf = [Span::default(); 64];
    let mut open = u32::MAX;
    for (block_idx, &word) in starts.iter().enumerate().take(num_blocks) {
        let mut mask = word;
        let fake_word = fake[block_idx];
        let block_start = (block_idx * 64) as u32;
        let mut buffered = 0usize;
        while mask != 0 {
            let bit_idx = mask.trailing_zeros();
            let pos = block_start + bit_idx;
            if open != u32::MAX {
                buf[buffered] = Span::new(open, pos);
                buffered += 1;
            }
            open = if (fake_word >> bit_idx) & 1 != 0 {
                u32::MAX
            } else {
                pos
            };
            mask &= mask - 1;
        }
        if buffered != 0 {
            out.extend_from_slice(&buf[..buffered]);
        }
    }
    if open != u32::MAX {
        out.push(Span::new(open, text_len as u32));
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
        block_idx: usize,
        word: u64,
        open: u32,
        end: u32,
    },
    Masked {
        starts: &'a [u64],
        fake: &'a [u64],
        block_idx: usize,
        word: u64,
        fake_word: u64,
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
    pub(crate) fn from_contiguous(starts: &'a [u64], text_len: usize) -> Self {
        if text_len == 0 {
            return Self::empty();
        }
        let num_blocks = text_len.div_ceil(64);
        let starts = &starts[..num_blocks];
        Self(SpansInner::Contiguous {
            starts,
            block_idx: 0,
            word: starts[0] & !1,
            open: 0,
            end: text_len as u32,
        })
    }

    #[inline]
    pub(crate) fn from_masked(starts: &'a [u64], fake: &'a [u64], text_len: usize) -> Self {
        if text_len == 0 {
            return Self::empty();
        }
        let num_blocks = text_len.div_ceil(64);
        let starts = &starts[..num_blocks];
        let fake = &fake[..num_blocks];
        Self(SpansInner::Masked {
            starts,
            fake,
            block_idx: 0,
            word: starts[0],
            fake_word: fake[0],
            open: u32::MAX,
            end: text_len as u32,
            done: false,
        })
    }

    #[inline]
    pub(crate) fn from_slice(spans: &'a [Span]) -> Self {
        Self(SpansInner::Slice(spans.iter()))
    }

    /// Fallible internal iteration over the remaining [`Span`]s, hoisting the internal variant
    /// dispatch and slice bounds checks once outside the loop.
    // Why: `Iterator::try_for_each` delegates to `try_fold` (unstable to override on stable Rust),
    // which otherwise falls back to `next()` with a 4-way enum branch and `starts[block_idx]`
    // bounds check per token. This inherent method short-circuits on `Err` with zero per-token
    // dispatch or bounds-check overhead.
    #[inline]
    pub fn try_for_each<E>(&mut self, mut f: impl FnMut(Span) -> Result<(), E>) -> Result<(), E> {
        match &mut self.0 {
            SpansInner::Empty => Ok(()),
            SpansInner::Contiguous {
                starts,
                block_idx,
                word,
                open,
                end,
            } => {
                if *open == u32::MAX {
                    return Ok(());
                }
                let end_val = *end;
                let mut cur_open = *open;
                let mut cur_word = *word;
                let start_bi = *block_idx;
                let mut bi = start_bi;
                while cur_word != 0 {
                    let pos = ((bi * 64) as u32) + cur_word.trailing_zeros();
                    cur_word &= cur_word - 1;
                    let span = Span::new(cur_open, pos);
                    cur_open = pos;
                    if let Err(err) = f(span) {
                        *block_idx = bi;
                        *word = cur_word;
                        *open = cur_open;
                        return Err(err);
                    }
                }
                for &next_word in &starts[start_bi + 1..] {
                    bi += 1;
                    let mut w = next_word;
                    let base = (bi * 64) as u32;
                    while w != 0 {
                        let pos = base + w.trailing_zeros();
                        w &= w - 1;
                        let span = Span::new(cur_open, pos);
                        cur_open = pos;
                        if let Err(err) = f(span) {
                            *block_idx = bi;
                            *word = w;
                            *open = cur_open;
                            return Err(err);
                        }
                    }
                }
                *block_idx = starts.len();
                *word = 0;
                *open = u32::MAX;
                f(Span::new(cur_open, end_val))
            }
            SpansInner::Masked {
                starts,
                fake,
                block_idx,
                word,
                fake_word,
                open,
                end,
                done,
            } => {
                if *done {
                    return Ok(());
                }
                let end_val = *end;
                let mut cur_open = *open;
                let mut cur_word = *word;
                let cur_fw = *fake_word;
                let start_bi = *block_idx;
                let mut bi = start_bi;
                while cur_word != 0 {
                    let bit_idx = cur_word.trailing_zeros();
                    cur_word &= cur_word - 1;
                    let pos = ((bi * 64) as u32) + bit_idx;
                    let prev_open = cur_open;
                    cur_open = if (cur_fw >> bit_idx) & 1 != 0 {
                        u32::MAX
                    } else {
                        pos
                    };
                    if prev_open != u32::MAX
                        && let Err(err) = f(Span::new(prev_open, pos))
                    {
                        *block_idx = bi;
                        *word = cur_word;
                        *open = cur_open;
                        return Err(err);
                    }
                }
                for (&next_word, &next_fw) in
                    starts[start_bi + 1..].iter().zip(&fake[start_bi + 1..])
                {
                    bi += 1;
                    let mut w = next_word;
                    let base = (bi * 64) as u32;
                    while w != 0 {
                        let bit_idx = w.trailing_zeros();
                        w &= w - 1;
                        let pos = base + bit_idx;
                        let prev_open = cur_open;
                        cur_open = if (next_fw >> bit_idx) & 1 != 0 {
                            u32::MAX
                        } else {
                            pos
                        };
                        if prev_open != u32::MAX
                            && let Err(err) = f(Span::new(prev_open, pos))
                        {
                            *block_idx = bi;
                            *word = w;
                            *fake_word = next_fw;
                            *open = cur_open;
                            return Err(err);
                        }
                    }
                }
                *block_idx = starts.len();
                *word = 0;
                *done = true;
                *open = u32::MAX;
                if cur_open != u32::MAX {
                    f(Span::new(cur_open, end_val))?;
                }
                Ok(())
            }
            SpansInner::Slice(iter) => iter.try_for_each(|&span| f(span)),
        }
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
                block_idx,
                word,
                open,
                end,
            } => {
                if *open == u32::MAX {
                    return None;
                }
                while *word == 0 {
                    *block_idx += 1;
                    if *block_idx >= starts.len() {
                        let span = Span::new(*open, *end);
                        *open = u32::MAX;
                        return Some(span);
                    }
                    *word = starts[*block_idx];
                }
                let pos = ((*block_idx * 64) as u32) + word.trailing_zeros();
                *word &= *word - 1;
                let span = Span::new(*open, pos);
                *open = pos;
                Some(span)
            }
            SpansInner::Masked {
                starts,
                fake,
                block_idx,
                word,
                fake_word,
                open,
                end,
                done,
            } => {
                if *done {
                    return None;
                }
                loop {
                    while *word != 0 {
                        let bit_idx = word.trailing_zeros();
                        *word &= *word - 1;
                        let pos = ((*block_idx * 64) as u32) + bit_idx;
                        let prev_open = *open;
                        *open = if (*fake_word >> bit_idx) & 1 != 0 {
                            u32::MAX
                        } else {
                            pos
                        };
                        if prev_open != u32::MAX {
                            return Some(Span::new(prev_open, pos));
                        }
                    }
                    *block_idx += 1;
                    if *block_idx >= starts.len() {
                        *done = true;
                        if *open != u32::MAX {
                            let span = Span::new(*open, *end);
                            *open = u32::MAX;
                            return Some(span);
                        }
                        return None;
                    }
                    *word = starts[*block_idx];
                    *fake_word = fake[*block_idx];
                }
            }
            SpansInner::Slice(iter) => iter.next().copied(),
        }
    }

    // Why custom `fold` / `for_each`: hoists the 4-way `SpansInner` match once outside the loop
    // and iterates slices directly, eliminating per-token enum branches and `starts[block_idx]`
    // bounds checks (~2–3× faster span streaming on BPE and BERT `Masked`).
    #[inline]
    fn fold<Acc, F>(self, mut acc: Acc, mut f: F) -> Acc
    where
        F: FnMut(Acc, Span) -> Acc,
    {
        match self.0 {
            SpansInner::Empty => acc,
            SpansInner::Contiguous {
                starts,
                block_idx,
                mut word,
                mut open,
                end,
            } => {
                if open == u32::MAX {
                    return acc;
                }
                let mut base = (block_idx * 64) as u32;
                while word != 0 {
                    let pos = base + word.trailing_zeros();
                    word &= word - 1;
                    acc = f(acc, Span::new(open, pos));
                    open = pos;
                }
                for &next_word in &starts[block_idx + 1..] {
                    base += 64;
                    let mut w = next_word;
                    while w != 0 {
                        let pos = base + w.trailing_zeros();
                        w &= w - 1;
                        acc = f(acc, Span::new(open, pos));
                        open = pos;
                    }
                }
                f(acc, Span::new(open, end))
            }
            SpansInner::Masked {
                starts,
                fake,
                block_idx,
                mut word,
                fake_word,
                mut open,
                end,
                done,
            } => {
                if done {
                    return acc;
                }
                let mut base = (block_idx * 64) as u32;
                while word != 0 {
                    let bit_idx = word.trailing_zeros();
                    word &= word - 1;
                    let pos = base + bit_idx;
                    if open != u32::MAX {
                        acc = f(acc, Span::new(open, pos));
                    }
                    open = if (fake_word >> bit_idx) & 1 != 0 {
                        u32::MAX
                    } else {
                        pos
                    };
                }
                for (&next_word, &next_fw) in
                    starts[block_idx + 1..].iter().zip(&fake[block_idx + 1..])
                {
                    base += 64;
                    let mut w = next_word;
                    while w != 0 {
                        let bit_idx = w.trailing_zeros();
                        w &= w - 1;
                        let pos = base + bit_idx;
                        if open != u32::MAX {
                            acc = f(acc, Span::new(open, pos));
                        }
                        open = if (next_fw >> bit_idx) & 1 != 0 {
                            u32::MAX
                        } else {
                            pos
                        };
                    }
                }
                if open != u32::MAX {
                    acc = f(acc, Span::new(open, end));
                }
                acc
            }
            SpansInner::Slice(iter) => iter.copied().fold(acc, f),
        }
    }

    #[inline]
    fn for_each<F>(self, mut f: F)
    where
        F: FnMut(Span),
    {
        self.fold((), |(), span| f(span));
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
