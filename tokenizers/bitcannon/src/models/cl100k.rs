//! **cl100k_base** (tiktoken) / Llama-3 -- and byte-for-byte the regex **GLM-4.6** ships:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Rule 3's digit cap is the family's only knob, so it is a plain argument: 3 = cl100k / Llama-3 /
//! GLM, 1 = **Qwen** (`\p{N}`), 0 or >= 64 = an unbounded `\p{N}+`.
//!
//! The atom table and the class decode are shared with GPT-2 in [`super::family_gpt`].

use super::family_gpt::{Cls, LUT_QWEN4, cls, contractions};
pub(crate) use super::family_gpt::cls_qwen4;
use crate::{
    Anl, CODE_CONT, Digits, Out, Span, blocks, blocks_range, emit, fill_to_last, later_in_run,
    scanthru, to_lead, trail_run, was, will,
};

/// cl100k_base / Llama-3 / GLM-4.6 — rule 3 is `\p{N}{1,3}`.
#[must_use]
pub fn bitcannon_cl100k(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    cl100k(text, tags, starts, flag, out, 3, cls)
}

/// Qwen2 / Qwen3 — cl100k character-for-character except rule 3 is a bare `\p{N}`.
#[must_use]
pub fn bitcannon_qwen(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    cl100k(text, tags, starts, flag, out, 1, cls)
}

/// Qwen4 — cl100k's rules with rule 3 a bare `\p{N}` *and* rule 2's run `[\p{L}\p{M}]+`:
/// the class decode folds Mark into the letter code ([`super::family_gpt::LUT_QWEN4`]), so the
/// rule algebra below is unchanged.
#[must_use]
pub fn bitcannon_qwen4(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    out: &mut [Span],
) -> usize {
    cl100k(text, tags, starts, flag, out, 1, cls_qwen4)
}

/// Qwen4 over `cursors` independent cursors at safe split points — the multi-cursor path of
/// milestone 6. See [`crate::multi`] for the safe-split argument and the straddling-token emit
/// chain. `cursors <= 1` is the single-cursor [`bitcannon_qwen4`]; the spans are identical
/// either way (the parity suite and the bench's span checksum check both pin it).
#[must_use]
pub fn bitcannon_qwen4_seg(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    flag: &mut [u64],
    out: &mut [Span],
    cursors: usize,
) -> usize {
    cl100k_seg(text, tags, starts, flag, out, 1, cls_qwen4, &LUT_QWEN4, cursors)
}

/// The cl100k-family rule + its five cross-block carries (`nl_run`, `dig`, `prev_osf`, `anl`,
/// the contraction carry), as a fresh closure per call. The segmented path builds one per
/// segment: at a safe split (see [`crate::multi`]) the default carry values ARE the
/// continuous-run state at the boundary, so a fresh closure needs no seeding.
/// The cl100k-family rule as a closure over fresh carries — one per call, which is what the
/// segmented paths need at every safe split. The algebra itself is [`cl100k_step`].
fn cl100k_rule<'a>(
    text: &'a [u8],
    ntext: usize,
    digit_cap: usize,
) -> impl FnMut(&crate::Ctx<Cls>, &mut [u64]) -> Out + 'a {
    let mut carries = Cl100kCarries::default();
    move |x: &crate::Ctx<Cls>, starts: &mut [u64]| {
        cl100k_step(&mut carries, text, ntext, digit_cap, x, starts)
    }
}
/// The cl100k-family cross-block carries. A safe split (see [`crate::multi`]) makes the default
/// values exactly the continuous-run state at the boundary, so the segmented paths start every
/// segment from `Cl100kCarries::default()`.
#[derive(Default)]
pub(crate) struct Cl100kCarries {
    /// the previous block's newline-run carry-out (the `\s*[\r\n]+` tail algebra)
    nl_run: bool,
    /// the `\p{N}{1,cap}` group phase
    dig: Digits,
    /// previous block's last byte belonged to a token-opening "other" char
    prev_osf: bool,
    /// the retractable start of the backward-in-time rule
    anl: Anl,
    /// contraction literal bits that landed past the block edge
    contractions: (u64, u64),
}

/// One rule step: the cl100k-family algebra over one block, advancing `carries`. Stateless apart
/// from `carries`, so the interleaved multi-cursor driver (one carry set per cursor, monomorphized)
/// and the closure factory below share exactly this code.
pub(crate) fn cl100k_step(
    carries: &mut Cl100kCarries,
    text: &[u8],
    ntext: usize,
    digit_cap: usize,
    x: &crate::Ctx<Cls>,
    starts: &mut [u64],
) -> Out {
    let (pv, cur, bk, fw) = (&x.pv, &x.cur, &x.bk, &x.fw);
    let (valid, len, lead) = (x.valid, x.len, x.cur.lead);

    // ── run starts ─────────────────────────────────────────────────────────────────────
    let o_start = cur.other & lead & !bk.other & !bk.sp; // ` ?[^\s\p{L}\p{N}]+`
    let ws_start = cur.ws & lead & !bk.ws;
    // `\s+(?!\S)`: the run's last char opens a token — but not a newline, which
    // `\s*[\r\n]+` has already swallowed.
    let (steal, steal_patch) =
        to_lead(cur.ws & !cur.nl & x.lb & !x.eof & !fw.ws, cur.cont, pv.cont);
    // `\s*[\r\n]+` runs through the run's LAST newline, so a token opens right after it
    // unless a further newline still follows inside the run (backward scan → reversal).
    let after_nl = bk.nl & cur.ws & lead & !later_in_run(cur.nl, cur.ws);

    // ── `[^\r\n\p{L}\p{N}]?\p{L}+`: the prefix is ANY non-newline non-letter non-digit
    // char, not just a space — so a punctuation char that opens a token is swallowed by a
    // following letter run (`x!abc` → `x`, `!abc`), while one in mid-run is not (`x!!abc`
    // → `x`, `!!`, `abc`), because the greedy other-run already owns it.
    //
    // Stated backward ("my predecessor opened a token") rather than forward ("my successor
    // is a letter"): the forward form needs an `adv`, which silently drops the marker when
    // the two chars straddle a block edge. Smearing `o_start` across its char's bytes makes
    // the test a plain shift, and the smear's only cross-block state is a shift carries.carry.
    // `osf`: each start smeared across its char's continuation bytes, so "my predecessor
    // opened a token" is a plain shift. That is `MatchStar` over `cont`, seeded at bit 0 as
    // well when the char's lead sat in the previous block.
    // A start smeared across its char's continuation bytes, so "my predecessor opened a
    // token" is a plain shift. `MatchStar` consumes `c` from the marker, and the marker is a
    // LEAD, so step into the run first; bit 0 is seeded too when the char's lead sat in the
    // previous block.
    let osf =
        fill_to_last(((o_start << 1) | u64::from(carries.prev_osf)) & cur.cont, cur.cont) | o_start;
    let l_start =
        cur.l & lead & !bk.l & !(bk.ws & !bk.nl) & !((osf << 1) | u64::from(carries.prev_osf));

    // ── rule 3 `\p{N}{1,digit_cap}`
    let groups = carries.dig.starts(digit_cap, cur.n, lead, cur.cont, was(pv.n));

    // ── the other-run's `[\r\n]*` tail swallows the newlines directly behind it.
    let nl_m = ((bk.other & cur.nl & lead) as u128) | u128::from(carries.nl_run);
    let nl_e = scanthru(nl_m, cur.nl as u128);
    let nl_span = nl_e.wrapping_sub(nl_m);

    carries.anl.retract(starts, was(pv.ws), cur.ws, cur.nl, valid);

    let mut st = groups | l_start | o_start | ws_start | after_nl | steal;
    st &= !(nl_span as u64);
    st |= nl_e as u64;

    // ── carries ────────────────────────────────────────────────────────────────────────
    carries.nl_run = nl_e >> 64 != 0;
    carries.dig.commit(digit_cap, groups, cur.n, lead, valid, len, will(x.nx.n));
    let tws = trail_run(cur.ws, valid, len);
    carries.anl.commit(
        x.base,
        after_nl,
        tws,
        nl_e as u64,
        will(x.nx.ws),
        was(pv.ws),
    );
    carries.prev_osf = osf >> (len - 1) & 1 != 0;

    st &= lead;
    if x.bi == 0 {
        st |= 1;
    }
    // the contraction alternative: `'s` is its own token, so the char after it opens one
    let (opens, inner) = contractions(text, st, cur.apo, x.base, ntext, true, &mut carries.contractions);
    st = (st & !inner) | opens;
    Out {
        st,
        patch: steal_patch,
        flag: 0,
    }
}

fn cl100k(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
    digit_cap: usize,
    cls_fn: fn(&[u8], &[u8], usize, usize, u8) -> (Cls, u8),
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(tags.len() >= ntext && starts.len() >= nblk && out.len() >= ntext);
    blocks(
        ntext,
        tags,
        &mut *starts,
        None,
        CODE_CONT,
        CODE_CONT,
        |base, len, seed| cls_fn(text, tags, base, len, seed),
        cl100k_rule(text, ntext, digit_cap),
    );
    emit(starts, &[], nblk, ntext, out)
}

/// The segmented twin of [`cl100k`]: one [`blocks_range`] per segment between safe split points
/// (`crate::multi::safe_splits`), each with a fresh [`cl100k_rule`], and one
/// [`crate::multi::emit_segments`] pass whose open-token chain carries straddling tokens across
/// the edges. Bit-identical to [`cl100k`] — the parity suite and the bench's span checksum pin it.
fn cl100k_seg(
    text: &[u8],
    tags: &[u8],
    starts: &mut [u64],
    _flag: &mut [u64],
    out: &mut [Span],
    digit_cap: usize,
    cls_fn: fn(&[u8], &[u8], usize, usize, u8) -> (Cls, u8),
    seed_lut: &[u8; 64],
    cursors: usize,
) -> usize {
    let ntext = text.len();
    if ntext == 0 {
        return 0;
    }
    let nblk = ntext.div_ceil(64);
    assert!(tags.len() >= ntext && starts.len() >= nblk && out.len() >= ntext);
    if cursors <= 1 {
        return cl100k(text, tags, starts, _flag, out, digit_cap, cls_fn);
    }
    let splits = crate::multi::safe_splits(tags, ntext, cursors);
    for (si, &e0) in splits.iter().enumerate().take(splits.len() - 1) {
        let e1 = splits[si + 1];
        // The last split is `text_len`, which need not be block-aligned: the final partial block
        // belongs to the last segment. Internal splits are block-aligned, where div_ceil == /64.
        let hi = e1.div_ceil(64);
        let rule = cl100k_rule(text, ntext, digit_cap);
        if si == 0 {
            // First segment: no halo — block 0 starts the text, position 0 always opens.
            blocks_range(
                ntext,
                tags,
                &mut *starts,
                None,
                CODE_CONT,
                CODE_CONT,
                |base, len, seed| cls_fn(text, tags, base, len, seed),
                rule,
                0,
                hi,
                Cls::default(),
                false,
            );
        } else {
            // Halo segment: `pv`-seed block `lo-2` built from its reconstructed seed; halo block
            // `lo-1` ruled for the carries only (its starts word is skipped — nothing reads it;
            // the straddling token's start comes from the previous segment's open-token chain).
            let lo = e0 / 64;
            let pv = cls_fn(
                text,
                tags,
                (lo - 2) * 64,
                64,
                crate::multi::reconstruct_seed(tags, seed_lut, (lo - 2) * 64),
            )
            .0;
            blocks_range(
                ntext,
                tags,
                &mut *starts,
                None,
                crate::multi::reconstruct_seed(tags, seed_lut, lo * 64 - 64),
                CODE_CONT,
                |base, len, seed| cls_fn(text, tags, base, len, seed),
                rule,
                lo - 1,
                hi,
                pv,
                true,
            );
        }
    }
    // SAFETY: `starts` covers the body words the segments wrote and every call site allocates
    // `out` with `ntext + 1` spans; emitted spans are non-empty, non-overlapping and inside
    // `[0, ntext]`, so at most `ntext` are written.
    unsafe { crate::multi::emit_segments(starts, &splits, ntext, out) }
}
