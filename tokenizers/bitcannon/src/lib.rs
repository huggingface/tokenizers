#![forbid(unsafe_code)]

//! `bitcannon` — GPT-family pre-tokenization as a **bitstream program**, replacing the scalar FSMs.
//!
//! Follows *Interleaved Bitstream Execution for Multi-Pattern Regex Matching on GPUs*
//! (MICRO'25, doi 10.1145/3725843.3756052). The paper's two ideas that carry over to a CPU:
//!
//!   1. **Bit-parallel regex.** Compile the grammar into character-class *bitstreams* (one bit per
//!      input byte) plus boolean ops and carry-propagating adds. 64 input bytes are decided per
//!      64-bit register op, branchlessly — the FSM's per-token unpredictable branch disappears.
//!   2. **Interleaved execution.** Do NOT run one loop per bitstream instruction over the whole
//!      input (that is the "sequential" baseline the paper beats: every intermediate stream is
//!      materialised and re-read). Instead fuse *all* instructions into ONE block-wise loop, so an
//!      intermediate stream lives in a register for the ~100 ops it is needed and dies there. The
//!      only thing that reaches memory is the final `starts` bitmap (n/8 bytes).
//!
//! The paper's third contribution (dependency-aware thread-data mapping) is a GPU concern — it
//! resolves cross-block dependencies by recomputing them on other SMs. On one core the blocks are
//! visited in order, so those dependencies are carried in a handful of scalar registers and, for
//! the one genuinely backward-in-time rule, patched into the already-written bitmap.
//!
//! We do not re-derive character classes: [`classify`] already emits one `Atom` tag per byte. The
//! builder folds those 16 atoms into a grammar-specific **dense 3-bit code** and extracts 3
//! bit-planes of it; every class stream is then a 2–3 op boolean function of the planes.
//!
//! Grammars: [`bitcannon_deepseek`], [`bitcannon_byte_level`] (GPT-2), [`bitcannon_cl100k`]. All three
//! byte-exact with the oniguruma oracle over a block-phase sweep — see `tests/parity.rs`.

/// Declares a grammar's block-local class streams, and with them the two carried shifts every
/// rule needs: `back` — what held one position earlier, carrying in the previous block's last
/// bit — and `fwd`, one position later, carrying in the next block's first bit.
///
/// This is the whole cross-block story. Keeping the carry in the *stream* instead of passing it at
/// every call site is what lets a rule read as plain stream algebra: "a run starts where this class
/// holds and the position before it did not" is `x & lead & !bk.x`, exact at a block edge. Before
/// this, each grammar rebuilt the edge byte's class into a `u16` mask (`code_bits`/`bits_at`) and
/// threaded it through every shift by hand — so the boundary byte got classified twice, once by the
/// builder and again scalar-side.
/// A grammar's compact per-block bit-planes passed through [`blocks`].
///
/// Storing only the raw bit-planes (5–6 `u64`s) instead of 15–16 derived class streams, and
/// keeping only `pv_cont` + scalar edge bits instead of a full `pv: C`, cuts live register state
/// across `build_block_tags` by >75% (eliminating stack spills on aarch64 and x86_64).
pub(crate) trait Block: Copy + Default {
    fn cont(&self) -> u64;
}

/// Shift stream `cur` one position later, carrying in a 1-bit `prev` from bit 63 of the previous block.
#[inline(always)]
pub(crate) const fn shl1(cur: u64, prev: bool) -> u64 {
    (cur << 1) | (prev as u64)
}

/// Shift stream `cur` one position earlier, carrying in a 1-bit `next` from bit 0 of the next block.
#[inline(always)]
pub(crate) const fn shr1(cur: u64, next: bool) -> u64 {
    (cur >> 1) | ((next as u64) << 63)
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

pub mod classes;
pub mod classify;
pub mod literal;
mod models;
pub mod regexes;
mod simd;

pub use models::cl100k::{
    bitcannon_cl100k, bitcannon_cl100k_fused, bitcannon_qwen, bitcannon_qwen_fused,
    bitcannon_qwen35, bitcannon_qwen35_fused,
};
pub use models::deepseek::{bitcannon_deepseek, bitcannon_deepseek_fused};
pub use models::gpt2::{bitcannon_byte_level, bitcannon_byte_level_fused};
pub use models::kimi::{bitcannon_kimi, bitcannon_kimi_fused};
pub use models::o200k::{bitcannon_o200k, bitcannon_o200k_fused};
pub use models::tekken::{bitcannon_tekken, bitcannon_tekken_fused};

/// A token span: byte offsets `[start, end)` into the input. `#[repr(C)]` so the output buffer has a
/// stable `[start, end]` layout — the pipeline reuses it with zero conversion, and it can be
/// reinterpreted as bytes / handed across the crate boundary.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash, PartialOrd, Ord)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    #[inline]
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    /// `[start, end)` as a `usize` range — for slicing the input text.
    #[inline]
    #[must_use]
    pub fn range(self) -> core::ops::Range<usize> {
        self.start as usize..self.end as usize
    }
}

impl PartialEq<(u32, u32)> for Span {
    fn eq(&self, other: &(u32, u32)) -> bool {
        self.start == other.0 && self.end == other.1
    }
}

pub(crate) const CONT: u8 = 15; // Atom::Cont

/// What a grammar wants in the text-derived `TagBlk::aux` stream. Tag-derived classes come directly
/// from bit-field tags; `AUX_CJK` is the only remaining raw-byte predicate.
pub const AUX_NONE: u8 = 0;
pub const AUX_CJK: u8 = 1; // deepseek Split-2: Han U+4E00..9FA5 ∪ kana U+3040..30FF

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

/// LUT-free block builder: when `FUSED` is false, reads pre-classified `tags[base..base+len]`;
/// when `FUSED` is true, classifies `text[base..base+len]` into a stack `[u8; 64]` on the fly
/// (zero heap `tags` buffer, with a fast path skipping `any64`/`fill_cont16`/`AUX_CJK` on
/// pure-ASCII 64B blocks).
#[inline]
pub(crate) fn build_block_tags<const AUX: u8, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {
    if FUSED {
        let mut local_tags = [0u8; 64];
        if len == 64 {
            let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
            if crate::simd::safe::is_all_ascii64(chunk) {
                crate::classify::safe::classify_ascii64(chunk, &mut local_tags);
                return crate::simd::safe::build64_tags_ascii(&local_tags, mask);
            }
            crate::classify::safe::classify_block_into(text, base, 64, &mut local_tags);
            return crate::simd::safe::build64_tags_arr::<AUX>(
                text, base, &local_tags, mask, cur_tag, cur_aux,
            );
        }
        crate::classify::safe::classify_block_into(text, base, len, &mut local_tags);
        return build_block_tags_slice::<AUX>(
            text,
            &local_tags[..len],
            base,
            len,
            mask,
            cur_tag,
            cur_aux,
        );
    }
    if len == 64 {
        return crate::simd::safe::build64_tags::<AUX>(text, tags, base, mask, cur_tag, cur_aux);
    }
    build_block_tags_slice::<AUX>(text, &tags[base..base + len], base, len, mask, cur_tag, cur_aux)
}

#[inline]
fn build_block_tags_slice<const AUX: u8>(
    text: &[u8],
    tag_slice: &[u8],
    base: usize,
    len: usize,
    mask: u8,
    cur_tag: u8,
    cur_aux: bool,
) -> (TagBlk, u8) {
    let mut b = TagBlk::default();
    let mut tag = cur_tag;
    let mut aux = cur_aux;
    for i in 0..len {
        let p = base + i;
        let bit = 1u64 << i;
        if tag_slice[i] == CONT {
            b.cont |= bit;
        } else {
            tag = tag_slice[i];
            aux = AUX != AUX_NONE && aux_at::<AUX>(text, p);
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
        if AUX != AUX_NONE {
            b.aux |= bit * u64::from(aux);
        }
    }
    (b, tag)
}

/// deepseek Split-2's isolated range: Han U+4E00..9FA5 ∪ Hiragana/Katakana U+3040..30FF (all
/// 3-byte, leads E3..E9). Same predicate as `fsm_deepseek`'s `ds_is_cjk_at`.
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

/// The `AUX` predicate at a lead byte.
#[inline]
pub(crate) fn aux_at<const AUX: u8>(text: &[u8], p: usize) -> bool {
    match AUX {
        AUX_CJK => is_cjk_at(text, p),
        _ => false,
    }
}

// ── bitstream primitives ────────────────────────────────────────────────────────────────────────

/// `ScanThru`: move every marker in `m` forward past the run of `c` it sits in, landing on the
/// first position not in `c`. The classic Parabix carry-propagation trick — one add. Done in `u128`
/// so a run reaching bit 63 puts its landing bit at 64 instead of vanishing: that bit *is* the
/// block's carry-out, and `e - m` still yields the right in-block span.
#[inline]
pub(crate) const fn scanthru(m: u128, c: u128) -> u128 {
    m.wrapping_add(c) & !c
}

/// Advance markers by ONE CHAR: shift one byte, then scan through the continuation bytes. Markers
/// that leave the block are dropped — their state is reconstructed from the scalar carry instead.
#[inline]
pub(crate) const fn adv(m: u64, cont: u64) -> u64 {
    scanthru((m as u128) << 1, cont as u128) as u64
}

/// Move each bit back to the lead byte of its char. Rules that look at the *next* char are stated
/// at a char's last byte; token starts must sit on leads. ≤3 steps (UTF-8 chars are ≤4 bytes).
/// Returns `(in-block, patch for the previous word)` — a char straddling the block boundary lands
/// its lead in the word we already wrote.
#[inline]
pub(crate) fn to_lead(x: u64, cont: u64, prev_cont: u64) -> (u64, u64) {
    if x & cont == 0 {
        return (x, 0);
    }
    let c = ((cont as u128) << 64) | prev_cont as u128;
    let mut y = (x as u128) << 64;
    for _ in 0..3 {
        let m = y & c;
        if m == 0 {
            break;
        }
        y = (y & !c) | (m >> 1);
    }
    ((y >> 64) as u64, y as u64)
}

/// The span from each marker of `m` forward to the END of the run of `c` it sits in, landing
/// EXCLUDED. `c` may be any combination of class streams — it is just a bitmask.
///
/// This is the closure operator, and the one the spec called `MatchStar`. Its doc used to have the
/// direction backwards ("fill from the run start through the LAST marker"), which is why callers
/// reached for it through `reverse_bits` pairs and hand-rolled their smears instead of calling it.
/// Reversed, "forward to the end of the run" reads as "is there a marker at or after me, still
/// inside this run?" — that is [`later_in_run`].
///
/// Parabix's `MatchStar` includes the position the run stops on. No rule here wants that: a rule
/// needs either the span without the landing (this) or the landing alone ([`scanthru`]). Should one
/// ever need both, it is `fill_to_last(m, c) | scanthru(m, c) as u64`.
#[inline]
pub(crate) fn fill_to_last(m: u64, c: u64) -> u64 {
    if m == 0 {
        return 0;
    }
    let (m128, c128) = (m as u128, c as u128);
    (scanthru(m128, c128).wrapping_sub(m128) | m128) as u64
}

/// **Backward.** For every position, is there a marker of `m` at or after it, inside the same run of
/// `c`? [`fill_to_last`] spans forward from a marker, so reversed it answers exactly this. All three
/// grammars spelled it out as a `reverse_bits` triple.
#[inline]
pub(crate) fn later_in_run(m: u64, c: u64) -> u64 {
    if m == 0 {
        return 0;
    }
    fill_to_last(m.reverse_bits(), c.reverse_bits()).reverse_bits()
}

/// Absolute position of the highest set bit of `x`, for a block starting at `base` (`x != 0`).
#[inline]
pub(crate) fn last_pos(base: usize, x: u64) -> usize {
    base + 63 - x.leading_zeros() as usize
}

/// `\p{N}{1,cap}` across a block edge: how many digits of the current group the run has consumed by
/// the time it leaves this block. `groups` are this block's group starts, `tn` its trailing digit
/// run. Identical in cl100k and the o200k family, so it lives here.
#[inline]
fn digits_since(groups: u64, tn: u64, n: u64, lead: u64, since: u32, cap: usize) -> u32 {
    let g = groups & tn;
    let counted = if g == 0 {
        since + (n & lead & tn).count_ones()
    } else {
        (n & lead & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
    };
    if cap == 0 || cap >= 64 {
        counted
    } else {
        counted % cap as u32
    }
}

/// `\p{N}{1,cap}` across block edges: whether a digit run is still open at the edge, and how far
/// into its current group it got. All three grammars kept exactly this pair, recomputed it with the
/// same `trail_run`, and two of them spelled the counter out identically.
#[derive(Default)]
pub(crate) struct Digits {
    open: bool,
    since: u32,
}

impl Digits {
    /// This block's group starts: a boundary every `cap` chars from the run start.
    pub(crate) fn starts(
        &self,
        cap: usize,
        n: u64,
        lead: u64,
        cont: u64,
        prev_is_digit: bool,
    ) -> u64 {
        digit_groups(cap, n, lead, cont, prev_is_digit, self.open, self.since)
    }

    /// Carry the run into the next block. `next_is_digit` is that block's first byte.
    // Every one of these is a live bitstream register at the call site; bundling them into a
    // struct would only put an indirection between the driver and the carry it just computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        cap: usize,
        groups: u64,
        n: u64,
        lead: u64,
        valid: u64,
        len: usize,
        next_is_digit: bool,
    ) {
        if !next_is_digit || cap <= 1 || cap >= 64 {
            self.open = false;
            self.since = 0;
            return;
        }
        let tn = trail_run(n, valid, len);
        self.open = tn != 0;
        self.since = if self.open {
            digits_since(groups, tn, n, lead, self.since, cap)
        } else {
            0
        };
    }
}

/// `\s*[\r\n]+` versus `\s+(?!\S)`: the one backward-in-time rule these grammars have. `\s*[\r\n]+`
/// runs through a whitespace run's LAST newline, so a token opens right after it — but a newline
/// arriving in a LATER block moves which newline is last, retracting a start already written. All
/// three grammars carried this verbatim, comments included; it lives here instead.
#[derive(Default)]
pub(crate) struct Anl(Option<usize>);

impl Anl {
    /// Top of a block: a newline has arrived inside the run that was open at the edge, so the start
    /// committed for it is no longer after the last newline.
    pub(crate) fn retract(
        &mut self,
        starts: &mut [u64],
        prev_ws: bool,
        ws: u64,
        nl: u64,
        valid: u64,
    ) {
        if let Some(p) = self.0
            && prev_ws
            && ws & 1 != 0
            && nl & lead_run(ws, valid) != 0
        {
            starts[p / 64] &= !(1u64 << (p % 64));
            self.0 = None;
        }
    }

    /// Bottom of a block: remember the start a later newline could still retract. `absorbed` is what
    /// a punct run's `[\r\n]*` tail already claimed — a bit that tail made a run start cannot be
    /// reached back past, because the absorption cut the whitespace run.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        base: usize,
        after_nl: u64,
        ws: u64,
        valid: u64,
        len: usize,
        absorbed: u64,
        ws_next: bool,
        prev_ws: bool,
    ) {
        if !ws_next {
            self.0 = None;
            return;
        }
        let tws = trail_run(ws, valid, len);
        if tws != 0 {
            let a = after_nl & tws & !absorbed;
            if a != 0 {
                self.0 = Some(last_pos(base, a));
            } else if !(tws & 1 != 0 && prev_ws) {
                self.0 = None; // a fresh run with no newline yet — nothing left to retract
            }
        } else {
            self.0 = None;
        }
    }
}

/// Run of `x` that starts at bit 0.
#[inline]
pub(crate) fn lead_run(x: u64, valid: u64) -> u64 {
    let z = !x & valid;
    if z == 0 {
        valid
    } else {
        (z & z.wrapping_neg()) - 1
    }
}

/// Run of `x` that ends at bit `len - 1` (0 if that bit is clear).
#[inline]
pub(crate) fn trail_run(x: u64, valid: u64, len: usize) -> u64 {
    if x & (1u64 << (len - 1)) == 0 {
        return 0;
    }
    let z = !x & valid;
    if z == 0 {
        valid
    } else {
        valid & !((1u64 << (64 - z.leading_zeros())) - 1)
    }
}

/// `\p{N}{1,cap}` — a group boundary every `cap` chars from the run start. The one non-local rule
/// in every tiktoken-family grammar, so it lives here rather than three times over.
///
/// `cap == 0` or `>= 64` means an unbounded `\p{N}+`: the run is one token and there is nothing to
/// do (and the shifts below would be UB). `dig_since` resumes a run that crossed the block edge —
/// re-masking with `n` at every hop matters, because the carry only says the byte *at* the edge was
/// a digit, not that the run survived it.
#[inline]
fn digit_groups(
    cap: usize,
    n: u64,
    lead: u64,
    cont: u64,
    prev_is_digit: bool,
    dig_run: bool,
    dig_since: u32,
) -> u64 {
    if n == 0 {
        return 0;
    }
    if cap == 1 {
        return n & lead;
    }
    let mut m = n & lead & !((n << 1) | u64::from(prev_is_digit));
    if cap == 0 || cap >= 64 {
        return m; // an unbounded `\p{N}+`: the run is one token
    }
    let capu = cap as u32;
    if dig_run && prev_is_digit {
        let mut s = lead & lead.wrapping_neg() & n; // first lead of the block
        for _ in 0..((capu - dig_since % capu) % capu) {
            s = adv(s, cont) & n & lead;
        }
        m |= s;
    }
    let mut groups = m;
    if n & cont == 0 {
        // Fast path: every digit here is single-byte, so "CAP chars on" is a plain shift against a
        // mask asking that the skipped positions were digits too — what the `adv` chain checks.
        let mut nk = n;
        let mut k = 1;
        while k < cap {
            nk &= n << k;
            k += 1;
        }
        while m != 0 {
            m = (m << cap) & nk;
            groups |= m;
        }
    } else {
        while m != 0 {
            let mut e = m;
            for _ in 0..cap {
                e = adv(e, cont) & n & lead;
            }
            if e == 0 {
                break;
            }
            groups |= e;
            m = e;
        }
    }
    groups
}

// ── emit ────────────────────────────────────────────────────────────────────────────────────────

/// `starts` bitmap → spans. Each set bit closes the previous token and opens the next; `tzcnt`
/// walks them at ~3 ops per token. A bit also set in `fake` closes but opens nothing — that is how
/// the class-run family expresses a *dropped* run: it is a boundary, not a token. Pass `&[]` when
/// every start is a real one.
pub(crate) fn emit(starts: &[u64], fake: &[u64], nblk: usize, n: usize, out: &mut [Span]) -> usize {
    if fake.is_empty() {
        let (mut w, mut open) = (0usize, 0u32);
        for (bi, &word) in starts.iter().enumerate().take(nblk) {
            let mut m = if bi == 0 { word & !1 } else { word };
            if m == 0 {
                continue;
            }
            let cnt = m.count_ones() as usize;
            let base = (bi * 64) as u32;
            let dst = &mut out[w..w + cnt];
            let mut chunks = dst.chunks_exact_mut(4);
            for c in &mut chunks {
                let m0 = m;
                let m1 = m0 & (m0 - 1);
                let m2 = m1 & (m1 - 1);
                let m3 = m2 & (m2 - 1);
                m = m3 & (m3 - 1);
                let p0 = base + m0.trailing_zeros();
                let p1 = base + m1.trailing_zeros();
                let p2 = base + m2.trailing_zeros();
                let p3 = base + m3.trailing_zeros();
                c[0] = Span::new(open, p0);
                c[1] = Span::new(p0, p1);
                c[2] = Span::new(p1, p2);
                c[3] = Span::new(p2, p3);
                open = p3;
            }
            match chunks.into_remainder() {
                [r0] => {
                    let p0 = base + m.trailing_zeros();
                    *r0 = Span::new(open, p0);
                    open = p0;
                }
                [r0, r1] => {
                    let m1 = m & (m - 1);
                    let p0 = base + m.trailing_zeros();
                    let p1 = base + m1.trailing_zeros();
                    *r0 = Span::new(open, p0);
                    *r1 = Span::new(p0, p1);
                    open = p1;
                }
                [r0, r1, r2] => {
                    let m1 = m & (m - 1);
                    let m2 = m1 & (m1 - 1);
                    let p0 = base + m.trailing_zeros();
                    let p1 = base + m1.trailing_zeros();
                    let p2 = base + m2.trailing_zeros();
                    *r0 = Span::new(open, p0);
                    *r1 = Span::new(p0, p1);
                    *r2 = Span::new(p1, p2);
                    open = p2;
                }
                _ => {}
            }
            w += cnt;
        }
        out[w] = Span::new(open, n as u32);
        return w + 1;
    }
    let (mut w, mut open) = (0usize, u32::MAX);
    for (bi, &word) in starts.iter().enumerate().take(nblk) {
        let mut m = word;
        let fw = fake.get(bi).copied().unwrap_or(0);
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

/// Byte length of the contraction at `i` (2 or 3), or 0. `ci` picks cl100k/o200k's `(?i:)` form
/// over GPT-2's case-sensitive one.
#[inline]
pub(crate) fn contr_len(text: &[u8], i: usize, ci: bool) -> usize {
    // Unicode case folding also maps long s (U+017F) to s.
    if ci && text.get(i..i + 3) == Some(b"'\xC5\xBF".as_slice()) {
        return 3;
    }
    let n = text.len();
    if i + 1 >= n || text[i] != b'\'' || text[i + 1] >= 0x80 {
        return 0;
    }
    let c1 = if ci { text[i + 1] | 0x20 } else { text[i + 1] };
    match c1 {
        b's' | b't' | b'm' | b'd' => 2,
        b'r' | b'v' | b'l' if i + 2 < n && text[i + 2] < 0x80 => {
            let c2 = if ci { text[i + 2] | 0x20 } else { text[i + 2] };
            usize::from((matches!(c1, b'r' | b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l')) * 3
        }
        _ => 0,
    }
}

#[cfg(test)]
mod op_tests {
    use super::{fill_to_last, scanthru};

    /// Brute force: from every marker, walk forward while `c` holds, marking what we cross.
    fn star_ref(m: u64, c: u64) -> u64 {
        let mut out = 0u64;
        for p in 0..64 {
            if m >> p & 1 == 0 {
                continue;
            }
            out |= 1 << p;
            let mut q = p;
            while q < 63 && c >> (q + 1) & 1 != 0 {
                q += 1;
                out |= 1 << q;
            }
        }
        out
    }

    /// The smear shape the grammars use: step into the run, span to its end, add the marker back.
    #[test]
    fn fill_to_last_is_the_closure() {
        for &(m, c) in &[
            (0b0001u64, 0b1110u64),
            (0b0010, 0b1110),
            (0b0001, 0b0000),
            (1, !0u64 >> 1),
            (0x0000_0001_0000_0100, 0x0000_00FE_0000_FE00),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
        ] {
            let stepped = (m << 1) & c;
            let got = fill_to_last(stepped, c) | m;
            assert_eq!(got, star_ref(m, c), "m={m:#018x} c={c:#018x}");
        }
    }

    /// The two operators against each other, so the distinction stays pinned.
    #[test]
    fn scanthru_lands_and_fill_to_last_spans() {
        let (m, c) = (0b0010u64, 0b1110u64);
        assert_eq!(
            scanthru(m as u128, c as u128) as u64,
            0b10000,
            "landing only"
        );
        assert_eq!(fill_to_last(m, c), 0b01110, "span, landing excluded");
    }
}
