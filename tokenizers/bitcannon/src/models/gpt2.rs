//! **GPT-2 / ByteLevel**:
//! `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//!
//! Contractions are an ALTERNATIVE here (`don't` -> `don`, `'t`), and case-sensitive -- unlike
//! cl100k's `(?i:)`. They go to `emit_contr`'s scalar escape: a variable-length, case-optional
//! literal alternation that outranks every other arm is miserable in bit algebra and trivial there.
//!
//! The atom table and the class decode are shared with cl100k in [`super::family_gpt`].

use super::family_gpt::{contractions, planes};
use crate::classify::safe::classify_ascii_byte;
use crate::simd::safe::{any64_arr, ascii_letter64_arr, eq64_arr, is_all_ascii64, range64_arr};
use crate::{Block, CONT, Out, Span, blocks, emit, shl1, shr1, to_lead};

#[derive(Clone, Copy, Default)]
struct GptBlk {
    cont: u64,
    l: u64,
    n: u64,
    sp: u64,
    ws: u64,
    apo: u64,
}

impl Block for GptBlk {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

#[inline]
fn build_gpt<const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (GptBlk, u8) {
    if FUSED && len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let l = ascii_letter64_arr(chunk);
            let n = range64_arr(chunk, b'0', 9);
            let sp = eq64_arr(chunk, b' ');
            let ws = sp | range64_arr(chunk, 0x09, 4);
            let apo = if any64_arr(chunk, b'\'') {
                eq64_arr(chunk, b'\'')
            } else {
                0
            };
            return (
                GptBlk {
                    cont: 0,
                    l,
                    n,
                    sp,
                    ws,
                    apo,
                },
                classify_ascii_byte(chunk[63]),
            );
        }
    }
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (p, last_tag) = planes::<FUSED>(text, tags, base, len, cur_tag);
    let lm = !p.p3 & !p.p2 & valid;
    let mark = lm & p.p1 & p.p0;
    let w = !p.p3 & p.p2;
    (
        GptBlk {
            cont: p.cont,
            l: lm & !mark,
            n: w & !p.p1 & !p.p0,
            sp: w & p.p1 & !p.p0,
            ws: w & (p.p1 | p.p0),
            apo: p.p3 & !p.p2 & !p.p1 & !p.p0,
        },
        last_tag,
    )
}

/// GPT-2 / byte-level pre-tokenization. `starts` is a scratch bitmap (len ≥ `div_ceil(64)`).
/// Pass `tags = &[]` (or call [`bitcannon_byte_level_fused`]) to skip the separate `classify` pass.
#[must_use]
pub fn bitcannon_byte_level(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        byte_level_inner::<true>(text, tags, starts, out)
    } else {
        byte_level_inner::<false>(text, tags, starts, out)
    }
}

/// Fused GPT-2 / byte-level pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_byte_level_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    byte_level_inner::<true>(text, &[], starts, out)
}

fn byte_level_inner<const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!((FUSED || tags.len() >= ntext) && starts.len() >= nblk && out.len() >= ntext);
    let mut carry = (0u64, 0u64);
    let (mut pv_l, mut pv_n, mut pv_other, mut pv_ws, mut pv_sp) =
        (false, false, false, false, false);
    blocks(
        ntext,
        &mut *starts,
        CONT,
        |base, len, seed| build_gpt::<FUSED>(text, tags, base, len, seed),
        |x, _| {
            let (l, n, sp, ws, apo, cont) = (
                x.cur.l, x.cur.n, x.cur.sp, x.cur.ws, x.cur.apo, x.cur.cont,
            );
            let other = x.valid & !(l | n | ws);

            let nx_ws = (x.nx.ws & 1) != 0;
            let bk_sp = shl1(sp, pv_sp);
            let (steal, patch) =
                to_lead(ws & x.lb & !x.eof & !shr1(ws, nx_ws), cont, x.pv_cont);
            let mut st = ((l & !shl1(l, pv_l) & !bk_sp)
                | (n & !shl1(n, pv_n) & !bk_sp)
                | (other & !shl1(other, pv_other) & !bk_sp)
                | (ws & !shl1(ws, pv_ws))
                | steal)
                & x.lead;
            if x.bi == 0 {
                st |= 1;
            }
            if (st & apo) != 0 || carry.0 != 0 || carry.1 != 0 {
                let (opens, inner) = contractions(text, st, apo, x.base, ntext, false, &mut carry);
                st = (st & !inner) | opens;
            }

            pv_l = l >> 63 != 0;
            pv_n = n >> 63 != 0;
            pv_other = other >> 63 != 0;
            pv_ws = ws >> 63 != 0;
            pv_sp = sp >> 63 != 0;
            Out { st, patch }
        },
    );
    emit(starts, &[], nblk, ntext, out)
}
