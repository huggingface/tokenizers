//! Shared block builder and contraction state machine for **GPT-2 / ByteLevel** and **cl100k_base**.
//!
//! Both grammars decode the same core character classes (`l`, `n`, `sp`, `ws`, `apo`, plus `nl` for
//! cl100k). Their rules genuinely differ (cl100k has `\s*[\r\n]+` and a `[^\r\n\p{L}\p{N}]?` letter
//! prefix; GPT-2 has neither and treats newlines as ordinary whitespace), so they stay in their own
//! modules while sharing [`build_block`] and [`ContractionCarry`].

use crate::classify::classify_ascii_byte;
use crate::simd::safe::{
    ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr,
};
use crate::{AUX_NONE, Block, build_block_tags, contr_len};

/// Compact per-block class streams for GPT-2 / cl100k (`other = valid & !(l | n | ws)`).
#[derive(Clone, Copy, Default)]
pub(crate) struct GptBlk {
    pub cont: u64,
    pub l: u64,
    pub n: u64,
    pub nl: u64,
    pub sp: u64,
    pub ws: u64,
    pub apo: u64,
}

impl Block for GptBlk {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Extract one block's class streams directly from raw bytes on pure-ASCII 64B blocks, or from
/// orthogonal bit-field tags on non-ASCII / tail blocks.
///
/// When `INCLUDE_MARK` is true (Qwen3.5/3.8), `\p{M}` joins `l` instead of `other`.
/// When `NEED_NL` is false (GPT-2), `nl` constant-folds to `0`.
#[inline]
pub(crate) fn build_block<const INCLUDE_MARK: bool, const NEED_NL: bool>(
    text: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (GptBlk, u8) {
    if len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let l = ascii_letter64_arr(chunk);
            let n = range64_arr(chunk, b'0', 9);
            let sp = eq64_arr(chunk, b' ');
            let ws = sp | range64_arr(chunk, 0x09, 4);
            // Why unconditional `nl64_arr` / `eq64_arr`: English prose has `\n` in ~43% and `'`
            // in ~78% of 64B blocks; gating on `if ws_ctrl != 0` or `if any64_arr` triggers
            // 50/50 branch mispredicts (-12% to -19% on Apple M3).
            let nl = if NEED_NL { nl64_arr(chunk) } else { 0 };
            let apo = eq64_arr(chunk, b'\'');
            return (
                GptBlk {
                    cont: 0,
                    l,
                    n,
                    nl,
                    sp,
                    ws,
                    apo,
                },
                classify_ascii_byte(chunk[63]),
            );
        }
    }
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (b, last_tag) = build_block_tags::<{ AUX_NONE }>(text, base, len, 0x0F, cur_tag, false);
    let lm = !b.p3 & !b.p2 & valid;
    let mark = lm & b.p1 & b.p0;
    let w = !b.p3 & b.p2;
    (
        GptBlk {
            cont: b.cont,
            l: if INCLUDE_MARK { lm } else { lm & !mark },
            n: w & !b.p1 & !b.p0,
            nl: if NEED_NL { w & !b.p1 & b.p0 } else { 0 },
            sp: w & b.p1 & !b.p0,
            ws: w & (b.p1 | b.p0),
            apo: b.p3 & !b.p2 & !b.p1 & !b.p0,
        },
        last_tag,
    )
}

/// Cross-block carry for the contraction **alternative** `(?i:)?'s|'t|'re|'ve|'m|'ll|'d`.
///
/// When a 2- or 3-byte contraction straddles a 64-byte block boundary, its suppressed interior
/// positions (`inner`) and the forced token start just past it (`opens`) spill into the next block.
#[derive(Clone, Copy, Default)]
pub(crate) struct ContractionCarry {
    opens: u64,
    inner: u64,
}

impl ContractionCarry {
    /// Apply any carried contraction spillover and resolve contractions starting at `st & apo`
    /// in this block, returning the updated token-start bitmap.
    #[inline]
    pub(crate) fn apply(
        &mut self,
        text: &[u8],
        st: u64,
        apo: u64,
        base: usize,
        ntext: usize,
        ci: bool,
    ) -> u64 {
        let (mut opens, mut inner) = (self.opens, self.inner);
        *self = Self::default();
        let mut a = st & apo;
        while a != 0 {
            let j = a.trailing_zeros() as usize;
            a &= a - 1;
            let p = base + j;
            let k = contr_len(text, p, ci);
            if k == 0 {
                continue;
            }
            let hi = j + k; // one past the literal
            // the interior `(p, p + k)` opens nothing
            if j + 1 < 64 {
                let up = if hi >= 64 { !0u64 } else { (1u64 << hi) - 1 };
                inner |= up & !((1u64 << (j + 1)) - 1);
            }
            if hi > 64 {
                self.inner |= (1u64 << (hi - 64)) - 1;
            }
            // ...and the char after it starts the next token
            if p + k < ntext {
                if hi < 64 {
                    opens |= 1u64 << hi;
                } else {
                    self.opens |= 1u64 << (hi - 64);
                }
            }
        }
        (st & !inner) | opens
    }
}
