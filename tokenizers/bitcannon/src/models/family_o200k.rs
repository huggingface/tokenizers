//! The **o200k regex family** — one implementation, three regexes.
//!
//! o200k_base / GPT-4o (byte-for-byte what **Llama-4, gpt-oss and MiniMax-M2** ship), Mistral
//! `tekken`, and `kimi-k2` are the same grammar with three knobs:
//!
//! | knob | o200k | tekken | kimi |
//! |---|---|---|---|
//! | `CONTR` — letter tokens take a `(?i:'s\|'t\|…)` suffix | yes | no | yes |
//! | `DIGITS` — rule-3 cap, `\p{N}{1,DIGITS}` | 3 | 1 | 3 |
//! | `AUX` — rule-4 tail, and kimi's leading `[\p{Han}]+` arm | `[\r\n/]*` | `[\r\n/]*` | `[\r\n]*` |
//!
//! These were three files. The bitstream half was 97% identical between o200k and tekken and 91%
//! against kimi, and the atom table, `decode` and the whole scalar escape (`step`, `emit`) were
//! byte-identical — so a fix had to be applied three times to be a fix at all. What differs between
//! the three is named in that table and nowhere else.
//!
//! Two things are worth knowing before reading the algebra:
//!
//!  1. **The case split is a scalar escape, on purpose.** `[UC]*[LC]+ | [UC]+[LC]*` has no local
//!     form: `中Qz` is ONE token (a U after a C is not a boundary) but `ʰABC` is two (it is, when no
//!     L follows) — the difference is whether an L appears LATER in the run, so no `bk` decides it.
//!     The bit half instead computes a cheap gate: a letter token is escaped only if the block holds
//!     an interior upper or a trailing apostrophe, so all-lowercase and Capitalised text never pays.
//!  2. **The contraction is a SUFFIX here, not an alternative.** cl100k emits `'t` as its own token;
//!     o200k glues it onto the letter token before it. So this uses `emit_contr_suffix`, which
//!     *extends* the open token instead of opening one — the mirror image of `emit_contr`.

use crate::classify::{FLAG_HAN, char_len, classify_char_at};
use crate::{
    AUX_NONE, Block, CONT, DigitRun, Out, Span, TrailingNewline, blocks, build_block_tags,
    contr_len, emit_spans, fill_to_last, later_in_run, lead_run, scanthru, shl1, shr1, to_lead,
    trail_run,
};

/// Compact raw bit-planes for one 64-byte block (5 `u64`s for o200k/tekken, 6 for kimi — down
/// from 16 derived streams). Keeping `cur` and `nx` compact and collapsing `pv` to scalar carries
/// eliminates register spills across `build_block_tags`.
#[derive(Clone, Copy, Default)]
struct Planes {
    cont: u64,
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    han: u64,
}

impl Block for Planes {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Previous block's bit-63 class flags.
#[derive(Clone, Copy, Default)]
struct PrevEdge {
    sp: bool,
    ws: bool,
    nl: bool,
    cm: bool, // `c | mark`
    oth: bool,
    letter: bool,
    n: bool,
}

/// Cross-block carry for the contraction **suffix** `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`.
///
/// Unlike GPT-2/cl100k where contractions are their own token, o200k glues the suffix onto the
/// preceding letter token and opens a new token right after it (`a's's` → `a's`, `'s`, so `end`
/// prevents a second suffix from chaining onto the first).
#[derive(Clone, Copy, Default)]
struct SuffixCarry {
    carry: u64, // suffix bytes that spilled past the last block edge
    force: u64, // forced token start just past the suffix, if it landed in this block
    end: usize, // byte offset just past the last consumed suffix
}

impl SuffixCarry {
    /// Resolve any carried suffix spillover and contraction suffixes at `apo_after` in this block.
    /// Returns `(sfx_mask, sfx_open_mask)`.
    #[inline]
    fn apply(&mut self, text: &[u8], apo_after: u64, base: usize, ntext: usize) -> (u64, u64) {
        let mut sfx = self.carry;
        let mut sfx_open = self.force;
        self.carry = 0;
        self.force = 0;
        let mut a = apo_after;
        while a != 0 {
            let j = a.trailing_zeros() as usize;
            a &= a - 1;
            let p = base + j;
            if p == self.end {
                continue; // its predecessor is inside a suffix: `?` applies once
            }
            let k = contr_len(text, p, true);
            if k == 0 {
                continue;
            }
            self.end = p + k;
            let hi = j + k;
            let inb = if hi >= 64 { !0u64 } else { (1u64 << hi) - 1 };
            sfx |= inb & !((1u64 << j) - 1);
            if hi > 64 {
                self.carry |= (1u64 << (hi - 64)) - 1;
            }
            // the suffix ENDS its token, so the next char opens one (`a'sa` → `a's`, `a`).
            if p + k < ntext {
                if hi < 64 {
                    sfx_open |= 1u64 << hi;
                } else {
                    self.force |= 1u64 << (hi - 64);
                }
            }
        }
        (sfx, sfx_open)
    }
}

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    nl_run: bool,
    mark_oth_open: bool, // a mark stretch rule 4 took was still running at the last edge
    prev_osf: bool,
    prev_absorbed: bool, // the block's last byte was eaten by a `[\r\n/]*` tail
    lc_open: bool,       // an `lc` run was still open at the last block edge
    han_open: bool,      // a `[\p{Han}]+` token was still open at the last block edge
    pv: PrevEdge,
    dig: DigitRun,
    anl: TrailingNewline,
    sfx: SuffixCarry,
}

/// Extract one block's raw bit-planes directly from `text` via fused bit-field tags.
#[inline]
fn planes<const HAN: bool>(text: &[u8], base: usize, len: usize, cur_tag: u8) -> (Planes, u8) {
    let mask = if HAN { 0x4F } else { 0x0F };
    let (b, last_tag) = build_block_tags::<{ AUX_NONE }>(text, base, len, mask, cur_tag, false);
    (
        Planes {
            cont: b.cont,
            p0: b.p0,
            p1: b.p1,
            p2: b.p2,
            p3: b.p3,
            han: if HAN { b.p6 } else { 0 },
        },
        last_tag,
    )
}

/// Forward scan from `start` when a candidate `lt_cut` sits in the trailing letter run of a block.
/// Returns `true` if `l`, `c`, or `mark` appears before the letter run ends (suppressing the cut).
fn has_later_l_or_cm<const HAN: bool>(text: &[u8], start: usize) -> bool {
    let n = text.len();
    let mut i = start;
    while i < n {
        let b = text[i];
        if b & 0xC0 == 0x80 {
            i += 1;
            continue;
        }
        let t = classify_char_at(text, i);
        let lo = t & 0x0F;
        if lo == 0 {
            i += char_len(b);
            continue; // U: keep scanning
        }
        return lo <= 3 && (!HAN || (t & FLAG_HAN) == 0);
    }
    false
}

/// Run the o200k-family grammar (`o200k`, `tekken`, `kimi`).
pub(crate) fn run<const SLASH_TAIL: bool, const CONTR: bool, const DIGITS: usize, const HAN: bool>(
    text: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
) -> usize {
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
        CONT,
        |base, len, seed| planes::<HAN>(text, base, len, seed),
        |x, starts| {
            let (valid, len, lead) = (x.valid, x.len, x.lead);
            let (p0, p1, p2, p3, cont) = (x.cur.p0, x.cur.p1, x.cur.p2, x.cur.p3, x.cur.cont);
            let lm = !p3 & !p2 & valid;
            let u = lm & !p1 & !p0;
            let l = lm & !p1 & p0;
            let c_raw = lm & p1 & !p0;
            let mark_raw = lm & p1 & p0;
            let w = !p3 & p2;
            let n = w & !p1 & !p0;
            let nl = w & !p1 & p0;
            let sp = w & p1 & !p0;
            let ws = w & (p1 | p0);
            let apo = if CONTR { p3 & !p2 & !p1 & !p0 } else { 0 };
            let slash = if SLASH_TAIL { p3 & p2 } else { 0 };
            let (c, mark, oth_raw, han, dual, letter_base) = if HAN {
                let han = x.cur.han;
                (
                    c_raw & !han,
                    mark_raw & !han,
                    p3 | (han & mark_raw),
                    han,
                    han & !c_raw,
                    lm & !han,
                )
            } else {
                (c_raw, mark_raw, p3, 0, 0, lm)
            };

            let nx_w = (!x.nx.p3 & x.nx.p2) & 1;
            let nx_n = (nx_w & !x.nx.p1 & !x.nx.p0) != 0;
            let nx_ws = (nx_w & (x.nx.p1 | x.nx.p0)) != 0;

            let bk_sp = shl1(sp, cy.pv.sp);
            let bk_ws = shl1(ws, cy.pv.ws);
            let bk_nl = shl1(nl, cy.pv.nl);
            let fw_ws = shr1(ws, nx_ws);

            // Rule 4's `[\r\n/]*` tail. `/` is in BOTH the `+` body and the tail, so one tail run
            // can collect SEVERAL markers (`!\n/\n`: the `\n` after `!` and the `\n` after `/`).
            let tail_cls = nl | slash;

            // ── rule 4 ` ?[^\s\p{L}\p{N}]+[\r\n/]*` and rules 5-7 — identical to cl100k.
            let oth0 = oth_raw & !dual; // a Han "other" joins only via `hoth_in`
            let mut oth = oth0;
            let mut o_start;
            let mut osf;
            let mut mark_oth;
            let mut hoth_in = 0; // the Han `\p{P}\p{S}\p{M}` an open rule-4 run keeps eating
            let (mut nl_e, mut nl_span);
            loop {
                let bk_oth = shl1(oth, cy.pv.oth);
                let nl_m64 = (bk_oth & nl & lead) | u64::from(cy.nl_run);
                nl_e = scanthru(nl_m64 as u128, tail_cls as u128);
                nl_span = fill_to_last(nl_m64 & tail_cls, tail_cls);

                let o_prev = oth & !nl_span;
                o_start = oth
                    & lead
                    & !nl_span // a char INSIDE the tail never opens a run
                    & !shl1(o_prev, cy.pv.oth && !cy.prev_absorbed)
                    & !bk_sp;

                osf = fill_to_last(shl1(o_start, cy.prev_osf) & cont, cont) | o_start;

                mark_oth = if mark != 0 || cy.mark_oth_open {
                    let contested = fill_to_last(
                        shl1(o_prev, cy.pv.oth && !cy.prev_absorbed) & mark & lead,
                        mark,
                    );
                    let claimed = fill_to_last(shl1(osf, cy.prev_osf) & mark & lead, mark);
                    let mut m = contested & !claimed;
                    if cy.mark_oth_open {
                        m |= lead_run(mark, valid);
                    }
                    m
                } else {
                    0
                };
                if HAN {
                    let body = shl1(o_prev, cy.pv.oth && !cy.prev_absorbed);
                    let hoth = oth_raw & dual;
                    hoth_in = fill_to_last(hoth & (body | bk_sp), hoth);
                }
                let grown = oth0 | mark_oth | hoth_in;
                if grown == oth {
                    break;
                }
                oth = grown;
            }
            let letter = letter_base & !mark_oth;
            let bk_letter = shl1(letter, cy.pv.letter);

            let ws_start = ws & lead & !bk_ws;
            let (steal, steal_patch) =
                to_lead(ws & !nl & x.lb & !x.eof & !fw_ws, cont, x.pv_cont);
            let anl = bk_nl & ws & lead;
            let after_nl = if anl != 0 {
                anl & !later_in_run(nl, ws)
            } else {
                0
            };

            let l_start = letter
                & lead
                & !bk_letter
                & !(bk_ws & !bk_nl)
                & !shl1(osf, cy.prev_osf);
            // ── the contraction suffix `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`, resolved FIRST because its
            // letters belong to the token before it.
            let (sfx, sfx_open) = if CONTR {
                cy.sfx.apply(text, apo & lead & bk_letter, x.base, ntext)
            } else {
                (0, 0)
            };

            // ── the letter alternation `[UC]*[LC]+ | [UC]+[LC]*`, in bits.
            let lalt = letter & !sfx; // the suffix belongs to the token before it
            let case_gate = u & lead & bk_letter;
            let uc = lalt & !l; // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
            let lc = lalt & !u; // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
            let cm = (c | mark) & lalt; // in both classes
            let mm = ((l & lalt) as u128) | u128::from(cy.lc_open);
            let f = scanthru(mm, lc as u128);
            let lt_in = (f as u64) & lalt;
            cy.lc_open = f >> 64 != 0;

            let lt_cut = if case_gate == 0 {
                0
            } else {
                let cand = uc & lead & shl1(cm, cy.pv.cm);
                if cand == 0 {
                    0
                } else {
                    let uc_raw = letter_base & !l;
                    let cm_raw = (c | mark) & letter_base;
                    let la = later_in_run(l, letter_base);
                    let ca = later_in_run(cm_raw, uc_raw);
                    let mut cut = cand & !ca & !la;
                    if cut != 0 && !x.last_blk {
                        let t_let = trail_run(letter_base, valid, len);
                        if cut & t_let != 0 && has_later_l_or_cm::<HAN>(text, x.base + len) {
                            cut &= !t_let;
                        }
                    }
                    cut
                }
            };

            // ── kimi's `[\p{Han}]+`, ahead of everything else. Zero for the other two.
            let (groups, han_tok) = if dual == 0 {
                let groups = cy.dig.starts(DIGITS, n, lead, cont, cy.pv.n);
                (groups, han)
            } else {
                let han_in = if cy.han_open {
                    lead_run(han, valid)
                } else {
                    0
                };
                let n_all = n & !han_in;
                let mut groups = cy.dig.starts(DIGITS, n_all, lead, cont, cy.pv.n);
                let hnum = n & dual;
                let mut h = groups & hnum;
                while h != 0 {
                    let s = h & h.wrapping_neg();
                    let e = scanthru(s as u128, han as u128);
                    let after = if e >> 64 == 0 { !((e as u64) - 1) } else { 0 };
                    groups = groups & ((s << 1).wrapping_sub(1))
                        | DigitRun::Idle.starts(DIGITS, n_all & after, lead, cont, false);
                    h = groups & hnum & after;
                }
                let seeds = han & !dual | oth_raw & dual & !hoth_in | groups & hnum;
                (groups, han_in | fill_to_last(seeds & lead, han))
            };
            let han_start = han_tok & lead & !shl1(han_tok, cy.han_open);
            let n_eff = n & !han_tok;

            cy.anl.retract(starts, cy.pv.ws, ws, nl, valid);

            let mut st = groups
                | l_start
                | lt_in
                | lt_cut
                | han_start
                | o_start
                | ws_start
                | after_nl
                | steal;
            st &= !nl_span;
            st |= nl_e as u64;
            st &= !han_tok | han_start; // a digit group start inside `中〇` is not one
            st &= !sfx; // nothing inside a contraction suffix opens a token
            st |= sfx_open;

            // ── carries
            cy.nl_run = nl_e >> 64 != 0;
            cy.prev_absorbed = nl_span >> (len - 1) & 1 != 0;
            cy.dig.commit(DIGITS, groups, n_eff, lead, valid, len, nx_n);
            cy.han_open = han_tok >> (len - 1) & 1 != 0;
            cy.anl.commit(
                x.base,
                after_nl,
                ws,
                valid,
                len,
                nl_e as u64,
                nx_ws,
                cy.pv.ws,
            );
            cy.prev_osf = osf >> (len - 1) & 1 != 0;
            cy.mark_oth_open = mark_oth >> (len - 1) & 1 != 0;
            cy.pv = PrevEdge {
                sp: sp >> 63 != 0,
                ws: ws >> 63 != 0,
                nl: nl >> 63 != 0,
                cm: (c | mark) >> 63 != 0,
                oth: oth >> (len - 1) & 1 != 0,
                letter: letter >> (len - 1) & 1 != 0,
                n: n_eff >> (len - 1) & 1 != 0,
            };

            Out {
                st,
                patch: steal_patch,
            }
        },
    );

    emit_spans(starts, nblk, ntext, out)
}
