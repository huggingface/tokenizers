//! DeepSeek-V3/V4 pre-tokenization: the `Sequence` of `\p{N}{1,3}` → `[一-龥぀-ゟ゠-ヿ]+` →
//! the big regex, all `Isolated`, as one bitstream program. Byte-exact with
//! `bitcannon::bitcannon_deepseek`.

use crate::{
    AUX_CJK, Anl, Block, CONT, Digits, Out, Span, blocks, build_block_tags, emit, later_in_run,
    scanthru, shl1, shr1, to_lead,
};

/// Compact raw bit-planes for one 64-byte block (6 `u64`s instead of 15 derived streams).
#[derive(Clone, Copy, Default)]
struct Planes {
    cont: u64,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    cjk: u64,
}

impl Block for Planes {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Packed previous-block bit-63 carries (10 bits in a single `u16` register instead of 15 `u64`s).
const PV_LM: u16 = 1 << 0;
const PV_PREFIX: u16 = 1 << 1;
const PV_WS: u16 = 1 << 2;
const PV_GAP: u16 = 1 << 3;
const PV_PS: u16 = 1 << 4;
const PV_SP: u16 = 1 << 5;
const PV_CJK_L: u16 = 1 << 6;
const PV_CJK_P: u16 = 1 << 7;
const PV_NL: u16 = 1 << 8;
const PV_NUM: u16 = 1 << 9;

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    aa_run: bool, // an alt-1 `[A-Za-z]+` run is still open
    nl_run: bool, // a `[\p{P}\p{S}]+[\r\n]*` newline tail is still open
    pv: u16,      // previous block's bit-63 class flags
    dig: Digits,
    anl: Anl,
}

/// Extract one block's raw bit-planes directly from bit-field tags (or fused from `text`).
#[inline]
fn planes<const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
    cjk_in: bool,
) -> (Planes, u8, bool) {
    let (b, last_tag) =
        build_block_tags::<{ AUX_CJK }, FUSED>(text, tags, base, len, 0x0F, cur_tag, cjk_in);
    let cjk = b.aux;
    (
        Planes {
            cont: b.cont,
            p0: b.p0,
            p1: b.p1,
            p2: b.p2,
            p3: b.p3,
            cjk,
        },
        last_tag,
        cjk >> (len - 1) & 1 != 0,
    )
}

/// Pre-tokenize `text` (well-formed UTF-8) with the DeepSeek grammar: writes token spans into `out`
/// and returns the count. Pass `tags = &[]` (or call [`bitcannon_deepseek_fused`]) to skip `classify`.
#[must_use]
pub fn bitcannon_deepseek(text: &[u8], tags: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    if tags.is_empty() {
        deepseek_inner::<true>(text, tags, starts, out)
    } else {
        deepseek_inner::<false>(text, tags, starts, out)
    }
}

/// Fused DeepSeek-V3/V4 pre-tokenization with zero `tags` buffer.
#[must_use]
pub fn bitcannon_deepseek_fused(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    deepseek_inner::<true>(text, &[], starts, out)
}

fn deepseek_inner<const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    assert!(
        (FUSED || tags.len() >= ntext) && starts.len() >= ntext.div_ceil(64) && out.len() >= ntext
    );
    let nblk = ntext.div_ceil(64);
    let mut cy = Carry::default();

    blocks(
        ntext,
        &mut *starts,
        (CONT, false),
        |base, len, (code, cjk_in)| {
            let (c, last, last_cjk) = planes::<FUSED>(text, tags, base, len, code, cjk_in);
            (c, (last, last_cjk))
        },
        |x, starts| {
            let (valid, len, lead) = (x.valid, x.len, x.lead);
            let (p0, p1, p2, p3, cont, cjk) = (
                x.cur.p0, x.cur.p1, x.cur.p2, x.cur.p3, x.cur.cont, x.cur.cjk,
            );
            let lm_raw = !p3 & !p2 & valid;
            let w = !p3 & p2;
            let n_raw = w & !p1 & !p0;
            let nl = w & !p1 & p0;
            let sp = w & p1 & !p0;
            let ws = w & (p1 | p0);
            let ps_raw = p3 & !(p1 & p0);
            let cjk_l = cjk & lm_raw;
            let cjk_p = cjk & !lm_raw;
            let num = n_raw & !cjk;
            let lm = lm_raw & !cjk;
            let ps = ps_raw & !cjk;
            let gap = valid & !(n_raw | lm_raw | ps_raw | ws | cjk);
            // `[^\r\n\p{L}\p{P}\p{S}]?` — the letter alternative's optional one-char prefix.
            let prefix = (ws & !nl) | gap;

            let nx_valid = u64::from(!x.last_blk);
            let nx_w = (!x.nx.p3 & x.nx.p2) & 1;
            let nx_n_raw = (nx_w & !x.nx.p1 & !x.nx.p0) != 0;
            let nx_ws = (nx_w & (x.nx.p1 | x.nx.p0)) != 0;
            let nx_cjk = (x.nx.cjk & 1) != 0;
            let nx_num = nx_n_raw && !nx_cjk;
            let nx_lm = ((!x.nx.p3 & !x.nx.p2 & nx_valid) & !x.nx.cjk & 1) != 0;

            let pv = cy.pv;
            let pv_ws = pv & PV_WS != 0;

            // a char that is both its own first and last byte is single-byte, i.e. ASCII; an ASCII
            // char in `\p{L}∪\p{M}` is exactly `[A-Za-z]` (ASCII has no marks).
            let ascii = lead & x.lb;
            let aa = lm_raw & ascii;

            // ── run starts. All purely backward-looking, so the carry alone makes them exact. ──
            let bk_ps = shl1(ps, pv & PV_PS != 0);
            let lm_start = lm & lead & !shl1(lm, pv & PV_LM != 0) & !shl1(prefix, pv & PV_PREFIX != 0);
            let ws_start = ws & lead & !shl1(ws, pv_ws);
            let gap_start = gap & lead & !shl1(gap, pv & PV_GAP != 0);
            let ps_start = ps & lead & !bk_ps & !shl1(sp, pv & PV_SP != 0);
            let cjk_start = (cjk_l & lead & !shl1(cjk_l, pv & PV_CJK_L != 0))
                | (cjk_p & lead & !shl1(cjk_p, pv & PV_CJK_P != 0));

            // ── Split-1 `\p{N}{1,3}`
            let groups = cy.dig.starts(3, num, lead, cont, pv & PV_NUM != 0);

            // ── whitespace: `\s*[\r\n]+ | \s+(?!\S) | \s+`.
            let anl = shl1(nl, pv & PV_NL != 0) & ws & lead;
            let after_nl = if anl != 0 {
                anl & !later_in_run(nl, ws)
            } else {
                0
            };
            let steal_lb = ws
                & !nl
                & x.lb
                & !x.eof
                & !shr1(ws, nx_ws)
                & !(shr1(n_raw, nx_n_raw) | shr1(cjk, nx_cjk));
            let (steal, steal_patch) = to_lead(steal_lb, cont, x.pv_cont);
            let (gap_steal, gap_patch) = to_lead(gap & x.lb & shr1(lm, nx_lm), cont, x.pv_cont);

            // ── alt-1 `[ascii_punct][A-Za-z]+`
            let nb_aa = !x.last_blk && text[x.base + len].is_ascii_alphabetic();
            let alt1 = ps_start & ascii & shr1(aa, nb_aa);
            let aa_m = ((alt1 as u128) << 1) | u128::from(cy.aa_run);
            let aa_e = scanthru(aa_m, aa as u128);
            let aa_span = aa_e.wrapping_sub(aa_m);
            // ── a punct run's `[\r\n]*` tail swallows the newlines directly behind it.
            let nl_m = ((bk_ps & nl & lead) as u128) | u128::from(cy.nl_run);
            let nl_e = scanthru(nl_m, nl as u128);
            let nl_span = nl_e.wrapping_sub(nl_m);

            cy.anl.retract(starts, pv_ws, ws, nl, valid);

            let mut st = groups
                | lm_start
                | ws_start
                | gap_start
                | ps_start
                | cjk_start
                | after_nl
                | steal
                | gap_steal;
            st &= !(aa_span as u64) & !(nl_span as u64);
            st |= aa_e as u64 | nl_e as u64;

            // ── carries ───────────────────────────────────────────────────────────────────────
            cy.aa_run = aa_e >> 64 != 0;
            cy.nl_run = nl_e >> 64 != 0;
            cy.dig.commit(3, groups, num, lead, valid, len, nx_num);
            cy.anl.commit(
                x.base,
                after_nl,
                ws,
                valid,
                len,
                nl_e as u64,
                nx_ws,
                pv_ws,
            );
            cy.pv = (u16::from(lm >> 63 != 0) * PV_LM)
                | (u16::from(prefix >> 63 != 0) * PV_PREFIX)
                | (u16::from(ws >> 63 != 0) * PV_WS)
                | (u16::from(gap >> 63 != 0) * PV_GAP)
                | (u16::from(ps >> 63 != 0) * PV_PS)
                | (u16::from(sp >> 63 != 0) * PV_SP)
                | (u16::from(cjk_l >> 63 != 0) * PV_CJK_L)
                | (u16::from(cjk_p >> 63 != 0) * PV_CJK_P)
                | (u16::from(nl >> 63 != 0) * PV_NL)
                | (u16::from(num >> 63 != 0) * PV_NUM);

            Out {
                st,
                patch: steal_patch | gap_patch,
            }
        },
    );

    emit(starts, &[], nblk, ntext, out)
}
