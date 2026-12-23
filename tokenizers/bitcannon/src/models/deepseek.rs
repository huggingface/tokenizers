//! DeepSeek-V3/V4 pre-tokenization: the `Sequence` of `\p{N}{1,3}` → `[一-龥぀-ゟ゠-ヿ]+` →
//! the big regex, all `Isolated`, as one bitstream program.

use crate::classify::classify_ascii_byte;
use crate::simd::safe::{
    ascii_gap64_arr, ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr,
};
use crate::{
    AUX_CJK, Block, CONT, DigitRun, Out, Span, TrailingNewline, blocks, build_block_tags,
    emit_spans, later_in_run, scanthru, shl1, shr1, to_lead,
};

/// Compact per-block class streams for DeepSeek (`ps = valid & !(lm_raw|n_raw|ws|gap|cjk)`).
#[derive(Clone, Copy, Default)]
struct DsBlk {
    cont: u64,
    lm_raw: u64,
    n_raw: u64,
    nl: u64,
    sp: u64,
    ws: u64,
    gap: u64,
    cjk: u64,
}

impl Block for DsBlk {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Packed previous-block bit-63 carries (10 flags in one `u16` register so they never spill).
#[derive(Clone, Copy, Default)]
struct PrevEdge(u16);

impl PrevEdge {
    const LM: u16 = 1 << 0;
    const PREFIX: u16 = 1 << 1;
    const WS: u16 = 1 << 2;
    const GAP: u16 = 1 << 3;
    const PS: u16 = 1 << 4;
    const SP: u16 = 1 << 5;
    const CJK_L: u16 = 1 << 6;
    const CJK_P: u16 = 1 << 7;
    const NL: u16 = 1 << 8;
    const NUM: u16 = 1 << 9;

    #[inline(always)]
    fn has(self, flag: u16) -> bool {
        self.0 & flag != 0
    }
}

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    aa_run: bool, // an alt-1 `[A-Za-z]+` run is still open
    nl_run: bool, // a `[\p{P}\p{S}]+[\r\n]*` newline tail is still open
    pv: PrevEdge,
    dig: DigitRun,
    anl: TrailingNewline,
}

/// Extract one block's streams directly from `text` on pure-ASCII 64B blocks, or from bit-field tags.
#[inline]
fn build_block(
    text: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
    cjk_in: bool,
) -> (DsBlk, u8, bool) {
    if len == 64 {
        let chunk: &[u8; 64] = text[base..base + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let lm_raw = ascii_letter64_arr(chunk);
            let n_raw = range64_arr(chunk, b'0', 9);
            let sp = eq64_arr(chunk, b' ');
            let ws = sp | range64_arr(chunk, 0x09, 4);
            // Why unconditional `nl64_arr` / `ascii_gap64_arr`: avoids 50/50 branch mispredicts
            // on English prose (-38% regression when gated on `ws_ctrl != 0`).
            let nl = nl64_arr(chunk);
            let gap = ascii_gap64_arr(chunk);
            return (
                DsBlk {
                    cont: 0,
                    lm_raw,
                    n_raw,
                    nl,
                    sp,
                    ws,
                    gap,
                    cjk: 0,
                },
                classify_ascii_byte(chunk[63]),
                false,
            );
        }
    }
    let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
    let (b, last_tag) = build_block_tags::<{ AUX_CJK }>(text, base, len, 0x0F, cur_tag, cjk_in);
    let (p0, p1, p2, p3, cjk) = (b.p0, b.p1, b.p2, b.p3, b.aux);
    let lm_raw = !p3 & !p2 & valid;
    let w = !p3 & p2;
    let n_raw = w & !p1 & !p0;
    let nl = w & !p1 & p0;
    let sp = w & p1 & !p0;
    let ws = w & (p1 | p0);
    let ps_raw = p3 & !(p1 & p0);
    let gap = valid & !(n_raw | lm_raw | ps_raw | ws | cjk);
    (
        DsBlk {
            cont: b.cont,
            lm_raw,
            n_raw,
            nl,
            sp,
            ws,
            gap,
            cjk,
        },
        last_tag,
        cjk >> (len - 1) & 1 != 0,
    )
}

/// DeepSeek-V3/V4 pre-tokenization. `starts` is a scratch bitmap (len ≥ `div_ceil(64)`).
pub(crate) fn split(text: &[u8], starts: &mut [u64], out: &mut [Span]) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(starts.len() >= nblk && out.len() >= ntext);
    let mut cy = Carry::default();

    blocks(
        ntext,
        starts,
        (CONT, false),
        |base, len, (code, cjk_in)| {
            let (c, last, last_cjk) = build_block(text, base, len, code, cjk_in);
            (c, (last, last_cjk))
        },
        |x, starts| {
            let (valid, len, lead) = (x.valid, x.len, x.lead);
            let (cont, lm_raw, n_raw, nl, sp, ws, gap, cjk) = (
                x.cur.cont,
                x.cur.lm_raw,
                x.cur.n_raw,
                x.cur.nl,
                x.cur.sp,
                x.cur.ws,
                x.cur.gap,
                x.cur.cjk,
            );
            let cjk_l = cjk & lm_raw;
            let cjk_p = cjk & !lm_raw;
            let num = n_raw & !cjk;
            let lm = lm_raw & !cjk;
            let ps = valid & !(n_raw | lm_raw | ws | gap | cjk);
            // `[^\r\n\p{L}\p{P}\p{S}]?` — the letter alternative's optional one-char prefix.
            let prefix = (ws & !nl) | gap;

            let nx_n_raw = (x.nx.n_raw & 1) != 0;
            let nx_ws = (x.nx.ws & 1) != 0;
            let nx_cjk = (x.nx.cjk & 1) != 0;
            let nx_num = nx_n_raw && !nx_cjk;
            let nx_lm = ((x.nx.lm_raw & !x.nx.cjk) & 1) != 0;

            let pv = cy.pv;
            let pv_ws = pv.has(PrevEdge::WS);

            // a char that is both its own first and last byte is single-byte, i.e. ASCII; an ASCII
            // char in `\p{L}∪\p{M}` is exactly `[A-Za-z]` (ASCII has no marks).
            let ascii = lead & x.lb;
            let aa = lm_raw & ascii;

            // ── run starts. All purely backward-looking, so the carry alone makes them exact. ──
            let bk_ps = shl1(ps, pv.has(PrevEdge::PS));
            let lm_start = lm
                & lead
                & !shl1(lm, pv.has(PrevEdge::LM))
                & !shl1(prefix, pv.has(PrevEdge::PREFIX));
            let ws_start = ws & lead & !shl1(ws, pv_ws);
            let gap_start = gap & lead & !shl1(gap, pv.has(PrevEdge::GAP));
            let ps_start = ps & lead & !bk_ps & !shl1(sp, pv.has(PrevEdge::SP));
            let cjk_start = (cjk_l & lead & !shl1(cjk_l, pv.has(PrevEdge::CJK_L)))
                | (cjk_p & lead & !shl1(cjk_p, pv.has(PrevEdge::CJK_P)));

            // ── Split-1 `\p{N}{1,3}`
            let groups = cy.dig.starts(3, num, lead, cont, pv.has(PrevEdge::NUM));

            // ── whitespace: `\s*[\r\n]+ | \s+(?!\S) | \s+`.
            let anl = shl1(nl, pv.has(PrevEdge::NL)) & ws & lead;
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
            cy.pv = PrevEdge(
                (u16::from(lm >> 63 != 0) * PrevEdge::LM)
                    | (u16::from(prefix >> 63 != 0) * PrevEdge::PREFIX)
                    | (u16::from(ws >> 63 != 0) * PrevEdge::WS)
                    | (u16::from(gap >> 63 != 0) * PrevEdge::GAP)
                    | (u16::from(ps >> 63 != 0) * PrevEdge::PS)
                    | (u16::from(sp >> 63 != 0) * PrevEdge::SP)
                    | (u16::from(cjk_l >> 63 != 0) * PrevEdge::CJK_L)
                    | (u16::from(cjk_p >> 63 != 0) * PrevEdge::CJK_P)
                    | (u16::from(nl >> 63 != 0) * PrevEdge::NL)
                    | (u16::from(num >> 63 != 0) * PrevEdge::NUM),
            );

            Out {
                st,
                patch: steal_patch | gap_patch,
            }
        },
    );

    emit_spans(starts, nblk, ntext, out)
}
