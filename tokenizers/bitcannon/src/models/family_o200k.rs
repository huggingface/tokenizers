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
    AUX_NONE, Anl, Block, CONT, Digits, Out, Span, blocks, build_block_tags, contr_len,
    fill_to_last, later_in_run, lead_run, scanthru, shl1, shr1, to_lead, trail_run,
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

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    nl_run: bool,
    oth_edge: bool,      // rule 4's effective `oth` at the previous block's last byte
    letter_edge: bool,   // ...and the adjusted `letter` there
    mark_oth_open: bool, // a mark stretch rule 4 took was still running at the last edge
    prev_osf: bool,
    prev_absorbed: bool, // the block's last byte was eaten by a `[\r\n/]*` tail
    pv_sp: bool,         // previous block's bit 63 of `sp`
    pv_ws: bool,         // previous block's bit 63 of `ws`
    pv_nl: bool,         // previous block's bit 63 of `nl`
    pv_cm: bool,         // previous block's bit 63 of `c | mark`
    dig: Digits,
    anl: Anl,
    sfx_carry: u64, // bytes of a contraction suffix that spilled past the last block edge
    force: u64,     // ...and the start it opens just past itself, if that landed past the edge
    sfx_end: usize, // just past the last consumed suffix: the apostrophe THERE is a prefix, not
    // a second suffix -- `(?i:...)?` applies once (`a's's` is `a's`, `'s`)
    lc_open: bool,  // an `lc` run was still open at the last block edge
    han_open: bool, // a `[\p{Han}]+` token was still open at the last block edge
    n_edge: bool,   // the previous block's last byte was in a digit group (not a Han token)
}

/// Extract one block's raw bit-planes directly from bit-field tags (or fused from `text`).
#[inline]
fn planes<const HAN: bool, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    len: usize,
    cur_tag: u8,
) -> (Planes, u8) {
    let mask = if HAN { 0x4F } else { 0x0F };
    let (b, last_tag) =
        build_block_tags::<{ AUX_NONE }, FUSED>(text, tags, base, len, mask, cur_tag, false);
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
fn has_later_l_or_cm<const HAN: bool, const FUSED: bool>(
    text: &[u8],
    tags: &[u8],
    start: usize,
) -> bool {
    if FUSED {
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
            if lo <= 3 && (!HAN || (t & FLAG_HAN) == 0) {
                return true;
            }
            return false;
        }
        return false;
    }
    for &t in &tags[start..] {
        if t == CONT {
            continue;
        }
        let lo = t & 0x0F;
        if lo == 0 {
            continue; // U: keep scanning
        }
        if lo <= 3 && (!HAN || (t & FLAG_HAN) == 0) {
            return true; // L, C, or Mark (non-Han when HAN): suppresses cut
        }
        return false; // non-letter: run ended as pure U
    }
    false
}

/// Run the family grammar. Pass `tags = &[]` (or call `run_fused`) to skip `classify`.
#[must_use]
pub(crate) fn run<const SLASH_TAIL: bool, const CONTR: bool, const DIGITS: usize, const HAN: bool>(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    _later: &mut [u64],
    out: &mut [Span],
) -> usize {
    if tags.is_empty() {
        run_inner::<SLASH_TAIL, CONTR, DIGITS, HAN, true>(text, tags, starts, out)
    } else {
        run_inner::<SLASH_TAIL, CONTR, DIGITS, HAN, false>(text, tags, starts, out)
    }
}

#[must_use]
pub(crate) fn run_fused<
    const SLASH_TAIL: bool,
    const CONTR: bool,
    const DIGITS: usize,
    const HAN: bool,
>(
    text: &[u8],
    starts: &mut [u64],
    out: &mut [Span],
) -> usize {
    run_inner::<SLASH_TAIL, CONTR, DIGITS, HAN, true>(text, &[], starts, out)
}

fn run_inner<
    const SLASH_TAIL: bool,
    const CONTR: bool,
    const DIGITS: usize,
    const HAN: bool,
    const FUSED: bool,
>(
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
    let mut cy = Carry::default();

    blocks(
        ntext,
        &mut *starts,
        CONT,
        |base, len, seed| planes::<HAN, FUSED>(text, tags, base, len, seed),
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

            let bk_sp = shl1(sp, cy.pv_sp);
            let bk_ws = shl1(ws, cy.pv_ws);
            let bk_nl = shl1(nl, cy.pv_nl);
            let fw_ws = shr1(ws, nx_ws);

            // Rule 4's `[\r\n/]*` tail. `/` is in BOTH the `+` body and the tail, so one tail run
            // can collect SEVERAL markers (`!\n/\n`: the `\n` after `!` and the `\n` after `/`).
            // That is exactly what `fill_to_last` is for -- `nl_e - nl_m` would span only from the
            // last one.
            let tail_cls = nl | slash;

            // ── rule 4 ` ?[^\s\p{L}\p{N}]+[\r\n/]*` and rules 5-7 — identical to cl100k.
            //
            // `oth` is a fixpoint because `\p{M}` is in BOTH the letter classes and rule 4's, so a
            // mark rule 4 keeps joins its run, which can suppress a later `o_start` and demote
            // further marks. Monotone (`oth` only grows) and bounded by the marks in the block; with
            // no marks it settles on the first pass.
            let oth0 = oth_raw & !dual; // a Han "other" joins only via `hoth_in`
            let mut oth = oth0;
            let mut o_start;
            let mut osf;
            let mut mark_oth;
            let mut hoth_in = 0; // the Han `\p{P}\p{S}\p{M}` an open rule-4 run keeps eating
            let (mut nl_e, mut nl_span);
            loop {
                let bk_oth = shl1(oth, cy.oth_edge);
                // The carried marker must NOT be masked with `tail_cls`: the carry says a tail was
                // in flight at the edge, so if bit 0 is not in the class the tail LANDED there and
                // that position opens a token. Masking it dropped the start whenever a tail ended
                // exactly on a block edge (`…!\n` | ` \r`). `nl_span` still masks, because a landing
                // is not *inside* the tail.
                let nl_m64 = (bk_oth & nl & lead) | u64::from(cy.nl_run);
                nl_e = scanthru(nl_m64 as u128, tail_cls as u128);
                nl_span = fill_to_last(nl_m64 & tail_cls, tail_cls);

                // A char absorbed by a `[\r\n/]*` tail is NOT part of the `+` body, so an "other"
                // after it opens a fresh run (`\u{1f600}\r\n/#` is the tail, then `#` starts again).
                let o_prev = oth & !nl_span;
                o_start = oth
                    & lead
                    & !nl_span // a char INSIDE the tail never opens a run
                    & !shl1(o_prev, cy.oth_edge && !cy.prev_absorbed)
                    & !bk_sp;

                // `[^\r\n\p{L}\p{N}]?` before a letter run: any token-opening non-newline
                // non-letter non-digit char, smeared across its char's continuation bytes so the
                // test downstream is a plain shift (see cl100k).
                osf = fill_to_last(shl1(o_start, cy.prev_osf) & cont, cont) | o_start;

                // Which arm claims a `\p{M}`?
                mark_oth = if mark != 0 || cy.mark_oth_open {
                    let contested = fill_to_last(
                        shl1(o_prev, cy.oth_edge && !cy.prev_absorbed) & mark & lead,
                        mark,
                    );
                    let claimed = fill_to_last(shl1(osf, cy.prev_osf) & mark & lead, mark);
                    let mut m = contested & !claimed;
                    if cy.mark_oth_open {
                        // a stretch rule 4 already took, still running at the last edge: its lead is in
                        // the previous block, so `contested`'s `& lead` cannot see it
                        m |= lead_run(mark, valid);
                    }
                    m
                } else {
                    0
                };
                if HAN {
                    // Han wins at a token start, so a Han "other" joins rule 4 only when the run is
                    // already open (`!⺀`) or took the space before it (` ⺀`). Monotone like
                    // `mark_oth`: it only adds `oth`, which only removes `o_start`s.
                    let body = shl1(o_prev, cy.oth_edge && !cy.prev_absorbed);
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
            let bk_letter = shl1(letter, cy.letter_edge);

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
            // letters belong to the token before it: leaving them in `letter` would make the
            // alternation below start its run on the suffix (`…'s中Ĳa中` would split after `中`).
            let apo_after = if CONTR { apo & lead & bk_letter } else { 0 };
            let mut sfx = cy.sfx_carry; // a suffix that spilled past the last edge
            let mut sfx_open = cy.force; // ...and the start it opens just past itself
            cy.sfx_carry = 0;
            cy.force = 0;
            if CONTR {
                let mut a = apo_after;
                while a != 0 {
                    let j = a.trailing_zeros() as usize;
                    a &= a - 1;
                    let p = x.base + j;
                    if p == cy.sfx_end {
                        continue; // its predecessor is inside a suffix: `?` applies once
                    }
                    let k = contr_len(text, p, true);
                    if k == 0 {
                        continue;
                    }
                    cy.sfx_end = p + k;
                    let hi = j + k;
                    let inb = if hi >= 64 { !0u64 } else { (1u64 << hi) - 1 };
                    sfx |= inb & !((1u64 << j) - 1);
                    if hi > 64 {
                        cy.sfx_carry |= (1u64 << (hi - 64)) - 1;
                    }
                    // the suffix ENDS its token, so the next char opens one -- nothing else would,
                    // since it sits mid-letter-run (`a'sa` is `a's`, `a`).
                    if p + k < ntext {
                        if hi < 64 {
                            sfx_open |= 1u64 << hi;
                        } else {
                            cy.force |= 1u64 << (hi - 64);
                        }
                    }
                }
            }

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

            // The one backtrack: alt-1 needs an `lc` AFTER `uc*`, so a `uc`-run that ENDS the letter
            // run cuts after its last `cm` (`ʰABC` -> `ʰ`,`ABC`). `中Qz` is untouched because an `l`
            // follows. Computed lazily only when a `cm -> u` candidate exists (identically 0 on ASCII).
            let lt_cut = if case_gate == 0 {
                0
            } else {
                let cand = uc & lead & shl1(cm, cy.pv_cm);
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
                        if cut & t_let != 0
                            && has_later_l_or_cm::<HAN, FUSED>(text, tags, x.base + len)
                        {
                            cut &= !t_let;
                        }
                    }
                    cut
                }
            };

            // ── kimi's `[\p{Han}]+`, ahead of everything else. Zero for the other two.
            let (groups, han_tok) = if dual == 0 {
                // Han letters only (or none): every Han byte is in a Han token.
                let groups = cy.dig.starts(DIGITS, n, lead, cont, cy.n_edge);
                (groups, han)
            } else {
                let han_in = if cy.han_open {
                    lead_run(han, valid)
                } else {
                    0
                };
                let n_all = n & !han_in;
                let mut groups = cy.dig.starts(DIGITS, n_all, lead, cont, cy.n_edge);
                // Rule 3 ran through the Han token as if it were digits: cut at each group start
                // on a Han digit and regroup after its Han run from a fresh counter.
                let hnum = n & dual;
                let mut h = groups & hnum;
                while h != 0 {
                    let s = h & h.wrapping_neg();
                    let e = scanthru(s as u128, han as u128);
                    let after = if e >> 64 == 0 { !((e as u64) - 1) } else { 0 };
                    groups = groups & ((s << 1).wrapping_sub(1))
                        | Digits::default().starts(DIGITS, n_all & after, lead, cont, false);
                    h = groups & hnum & after;
                }
                let seeds = han & !dual | oth_raw & dual & !hoth_in | groups & hnum;
                (groups, han_in | fill_to_last(seeds & lead, han))
            };
            let han_start = han_tok & lead & !shl1(han_tok, cy.han_open);
            let n_eff = n & !han_tok;

            cy.anl.retract(starts, cy.pv_ws, ws, nl, valid);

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
            cy.n_edge = n_eff >> (len - 1) & 1 != 0;
            cy.han_open = han_tok >> (len - 1) & 1 != 0;
            cy.anl.commit(
                x.base,
                after_nl,
                ws,
                valid,
                len,
                nl_e as u64,
                nx_ws,
                cy.pv_ws,
            );
            cy.prev_osf = osf >> (len - 1) & 1 != 0;
            cy.oth_edge = oth >> (len - 1) & 1 != 0;
            cy.letter_edge = letter >> (len - 1) & 1 != 0;
            cy.mark_oth_open = mark_oth >> (len - 1) & 1 != 0;
            cy.pv_sp = sp >> 63 != 0;
            cy.pv_ws = ws >> 63 != 0;
            cy.pv_nl = nl >> 63 != 0;
            cy.pv_cm = (c | mark) >> 63 != 0;

            Out {
                st,
                patch: steal_patch,
            }
        },
    );

    crate::emit(starts, &[], nblk, ntext, out)
}
