//! Milestone 6 — multi-cursor pretokenization: safe split points + segmented execution.
//!
//! The single-cursor [`crate::blocks`] driver is a sequential chain: block `bi+1`'s build needs
//! the fill seed of block `bi`, and every rule carries a handful of scalars (`nl_run`, `dig`,
//! `anl`, `prev_osf`, the contraction carry) across the edge. This module cuts the text at
//! **safe split points** — block edges where the entire cross-block state is reconstructible
//! from a bounded local window — so one independent cursor per segment can run without the
//! others' history, and the per-core throughput stops depending on one sequential chain.
//!
//! # The safe-split condition
//!
//! A 64-byte block boundary `B` (the start of segment `i+1`, written `E` below) is safe when:
//!
//! 1. `tags[E-1]` is not whitespace. The `anl` carry — the one backward-in-time rule
//!    (`\s*[\r\n]+` retracting a start a later newline moves) — commits `None` when the previous
//!    block has no trailing whitespace run, so the first body block after `E` can never retract a
//!    start committed in an earlier segment, and no cross-segment patch is ever needed.
//! 2. `tags[E-65]` is neither whitespace nor a digit. The segment's halo block `H = [E-64, E)`
//!    runs its rule with seeded carries (`nl_run = false`, `Digits::default`, `Anl::None`,
//!    `prev_osf = false`, contraction carry `(0,0)`) and an exact `pv` (block `E-128` built from
//!    a reconstructed seed). A whitespace byte at `E-65` would make a whitespace/newline run
//!    cross `E-64`, and a digit byte would make a digit run cross it — either would invalidate
//!    the seeded `nl_run`/`dig` carries, the one genuinely unbounded dependency (a digit run
//!    longer than a block resets its group phase). With both excluded:
//!
//!    - `nl_run` entering `H` is false exactly (no run can cross `E-64`), and `H`'s own `nl_e`
//!      algebra is exact, so the carry leaving `H` at `E` is exact.
//!    - `dig` entering `H` is `{open: false, since: 0}` exactly, so `H`'s group structure and the
//!      carry at `E` are exact.
//!    - `anl` entering `H` seeds `None`; the only retraction it could have caused targeted `H`'s
//!      own starts word, which the segmented path never writes or reads, and the carry at `E`
//!      comes from `H`'s commit, which does not depend on `H`'s incoming `anl` state.
//!    - `prev_osf` and the contraction carry seed errors smear only through continuation runs
//!      (≤3 bytes) and contractions (≤3 bytes), so they corrupt at most `H`'s bits `0..~18` —
//!      and `H`'s starts word is discarded. The carries leaving `H` at `E` (`prev_osf` = `H`'s
//!      osf bit 63, contraction carry = links with `hi > E`) are untouched by that zone.
//!
//!    So every carry entering the first body block at `E` is exact, the body is bit-identical to
//!    the single-cursor run, and [`crate::blocks_range`] reproduces it block for block.
//!
//! # Straddling tokens
//!
//! A token may still *straddle* `E` (a letter run has no length bound). The segment that owns the
//! straddling token's END emits it: the emit walks each segment's own body words seeded with the
//! previous segment's open token ([`emit_segments`]' `open` chain). The previous segment's open
//! token is its last body start — exact by induction, because each segment's body is exact — so
//! the straddling token's start is always found, however long the token. No repair pass exists
//! because none is needed: the only case a halo could not reconstruct (a start deeper than the
//! halo) is exactly the case the left chain already carries.

use crate::{CONT, Ctx, Out, Streams, Span};

/// Whitespace atom tags: Newline(3), Space(4), WsOther(5) — the classes the `ws` stream covers.
#[inline]
fn is_ws_tag(tag: u8) -> bool {
    matches!(tag & 0x0F, 3 | 4 | 5)
}

/// Whitespace or digit: the `nl_run`/`dig` carry classes (Newline 3, Space 4, WsOther 5, NumWord
/// 1, NumOther 2 — `HanNum` 0x31 folds into coarse 1 under the `& 0x0F` mask).
#[inline]
fn is_ws_or_digit_tag(tag: u8) -> bool {
    matches!(tag & 0x0F, 1 | 2 | 3 | 4 | 5)
}

/// The minimum segment body, in bytes: a halo segment needs `E >= 128` (its `pv`-seed block
/// starts at `E-128`), and a boundary needs room on both sides. Generous on purpose — segments
/// exist to amortize the halo, not to fragment the text.
const MIN_SEGMENT: usize = 512;

/// Pick up to `cursors` segment boundaries: block edges `E` with a safe split (see the module
/// docs), near the even division points, each at least [`MIN_SEGMENT`] from its neighbours.
/// Returns `[0, E_1, .., E_k, text_len]`. A candidate with no safe edge in its search window is
/// dropped — fewer segments is always correct, and the caller degrades to fewer cursors.
///
/// `tags` must cover `text_len` (one atom tag per byte, as [`crate::classify::classify`] emits).
pub(crate) fn safe_splits(tags: &[u8], text_len: usize, cursors: usize) -> Vec<usize> {
    let mut splits = vec![0usize];
    if cursors <= 1 || text_len < 3 * MIN_SEGMENT {
        splits.push(text_len);
        return splits;
    }
    let target = text_len / cursors;
    let mut prev = 0usize;
    for k in 1..cursors {
        // Candidate: the k-th even division, block-aligned. Walk down to a safe edge; the search
        // window is one target segment long, so a dense text still finds an edge near the target.
        let cand = (k * target).div_ceil(64) * 64;
        let lo_bound = (prev + MIN_SEGMENT).div_ceil(64) * 64;
        let hi_bound = ((text_len - MIN_SEGMENT) / 64) * 64;
        let mut found = None;
        let mut b = cand.min(hi_bound);
        while b >= lo_bound.max(128) {
            if !is_ws_tag(tags[b - 1]) && !is_ws_or_digit_tag(tags[b - 65]) {
                found = Some(b);
                break;
            }
            b -= 64;
        }
        if let Some(b) = found {
            splits.push(b);
            prev = b;
        }
    }
    splits.push(text_len);
    splits
}

/// The fill seed for the block starting at `x`: the dense code of the last lead byte before `x`
/// (a char straddling `x` sets its code on all its bytes, so the seed is its lead's code). A
/// multi-byte char is ≤4 bytes, so the walk back over continuation bytes stops in ≤3 steps; the
/// bound keeps a degenerate (invalid-UTF-8) input from looping forever — it then seeds
/// `CODE_CONT`, which is what the single-cursor path seeds before block 0 anyway.
pub(crate) fn reconstruct_seed(tags: &[u8], lut: &[u8; 64], x: usize) -> u8 {
    let mut j = x;
    let mut steps = 0;
    while j > 0 && tags[j - 1] == crate::CONT && steps < 4 {
        j -= 1;
        steps += 1;
    }
    if j == 0 || tags[j - 1] == crate::CONT {
        crate::CODE_CONT
    } else {
        lut[tags[j - 1] as usize]
    }
}

/// Emit spans for a segmented split: `splits` = `[0, E_1, .., n]` (block-aligned byte offsets),
/// each segment's body words `[E_i/64, E_{i+1}/64)` of the shared `starts` bitmap hold exactly
/// the starts the single-cursor run would have written there, and the `open` chain carries the
/// straddling token's start across the boundary (see the module docs). Returns the span count.
///
/// # Safety
/// `out` must hold at least `n` spans (callers allocate `n + 1`); emitted spans are non-empty,
/// non-overlapping and inside `[0, n]`, so at most `n` are written.
pub(crate) unsafe fn emit_segments(
    starts: &[u64],
    splits: &[usize],
    n: usize,
    out: &mut [Span],
) -> usize {
    debug_assert!(splits.windows(2).all(|w| w[0] < w[1])
        && splits[..splits.len() - 1].iter().all(|&b| b % 64 == 0));
    let mut w = 0usize;
    // Segment 0: the sentinel mirrors `emit_plain` — bit 0 of word 0 is always set (the driver
    // forces it), and it opens the first token without closing one. Every later segment starts
    // with the previous segment's open token: the straddling token's start, exact by induction.
    let mut open = u32::MAX;
    for (si, &e0) in splits.iter().enumerate().take(splits.len() - 1) {
        let e1 = splits[si + 1];
        let w0 = e0 / 64;
        // The last split is `text_len` — the final partial block belongs to the last segment.
        let w1 = e1.div_ceil(64);
        let mut bi = w0;
        while bi < w1 {
            let base = (bi * 64) as u32;
            let mut m = starts[bi];
            while m != 0 {
                let pos = base + m.trailing_zeros();
                if open != u32::MAX {
                    // SAFETY: see the function docs.
                    unsafe { out.as_mut_ptr().add(w).write(crate::Span::new(open, pos)) };
                    w += 1;
                }
                open = pos;
                m &= m - 1;
            }
            bi += 1;
        }
        // `open` is now this segment's tail token: the next segment emits it as its first span.
    }
    // SAFETY: see the function docs. `open < n`: the tail token's start is a real byte offset.
    unsafe { out.as_mut_ptr().add(w).write(crate::Span::new(open, n as u32)) };
    w + 1
}

/// One segment of a [`blocks_multi`] run: the block range `[lo, hi)` this cursor processes, the
/// `pv` streams seeding block `lo-1` (`C::default()` when `lo == 0`), the fill seed for block
/// `lo`, and whether the first block is a halo (its starts word skipped — nothing reads it).
pub(crate) struct MultiSeg<C, S> {
    pub lo: usize,
    pub hi: usize,
    pub pv0: C,
    pub seed0: S,
    pub skip_head: bool,
}

/// W independent cursors, interleaved at block granularity: every round, each active cursor
/// processes one of its blocks. This is the ILP lever of milestone 6 — the single-cursor driver
/// is one sequential chain (build→seed→build, rule→carry→rule, ~150 cycles/block measured), and
/// the OoO engine cannot overlap its phases across iterations; here each cursor is an independent
/// chain (the safe split makes the carry state at every boundary history-independent), so one
/// cursor's build latency hides under another's rule work. The per-cursor state lives in a Vec
/// (L1-resident); the writes stay disjoint per cursor (body words only — the safe-split condition
/// keeps the halo word and the `anl` retraction inside each segment), so the interleave is
/// race-free by construction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blocks_multi<C, S, CA, B, R>(
    ntext: usize,
    tags: &[u8],
    starts: &mut [u64],
    mut flag: Option<&mut [u64]>,
    guess: S,
    build: &mut B,
    rule_step: &mut R,
    segs: &mut [MultiSeg<C, S>],
) where
    C: Streams,
    S: Copy,
    CA: Default,
    B: FnMut(usize, usize, S) -> (C, S),
    R: FnMut(&mut CA, &Ctx<C>, &mut [u64]) -> Out,
{
    struct St<C, S, CA> {
        lo: usize,
        hi: usize,
        bi: usize,
        pv: C,
        cur: C,
        nx: C,
        seed: S,
        carries: CA,
        skip_head: bool,
    }
    let blen = |bi: usize| (ntext - bi * 64).min(64);
    let mut sts: Vec<St<C, S, CA>> = Vec::with_capacity(segs.len());
    for seg in segs.iter() {
        // Prologue: build the cursor's first block (the halo, for a halo segment).
        let (cur, s) = build(seg.lo * 64, blen(seg.lo), seg.seed0);
        sts.push(St {
            lo: seg.lo,
            hi: seg.hi,
            bi: seg.lo,
            pv: seg.pv0,
            cur,
            nx: C::default(),
            seed: s,
            carries: CA::default(),
            skip_head: seg.skip_head,
        });
    }
    loop {
        let mut any = false;
        for si in 0..sts.len() {
            let st = &mut sts[si];
            if st.bi >= st.hi {
                continue;
            }
            any = true;
            let bi = st.bi;
            let base = bi * 64;
            let len = blen(bi);
            let last_blk = base + len == ntext;
            // Speculative lookahead build + straddle repair — identical to `blocks_range`.
            let nx = if last_blk {
                C::default()
            } else {
                let nb = base + 64;
                let real = st.seed;
                let (c, s2) = build(nb, blen(bi + 1), guess);
                st.seed = s2;
                if tags[nb] == CONT {
                    build(nb, blen(bi + 1), real).0
                } else {
                    c
                }
            };
            let valid = if len == 64 { !0u64 } else { (1u64 << len) - 1 };
            let eof = if last_blk { 1u64 << (len - 1) } else { 0 };
            let bk = st.cur.back(&st.pv);
            let fw = st.cur.fwd(&nx);
            let ctx = Ctx {
                pv: st.pv,
                cur: st.cur,
                nx,
                bk,
                fw,
                bi,
                base,
                len,
                valid,
                last_blk,
                lb: (fw.lead() & valid) | eof,
                eof,
            };
            let o = rule_step(&mut st.carries, &ctx, starts);
            let mut stt = o.st & st.cur.lead();
            if bi == 0 {
                stt |= 1; // position 0 always opens a token
            }
            if !(st.skip_head && bi == st.lo) {
                starts[bi] = stt;
                if let Some(f) = flag.as_deref_mut() {
                    f[bi] = stt & o.flag;
                }
            }
            if bi > 0 {
                starts[bi - 1] |= o.patch;
            }
            st.pv = st.cur;
            st.cur = nx;
            st.bi += 1;
        }
        if !any {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classify::classify;
    use std::time::Instant;

    /// The segmented path must be bit-identical to the single-cursor one: same spans, same order,
    /// for every cursor count. Cases: the parity corpus shapes, adversarial constructs placed to
    /// straddle block edges (long runs, ws/newline mixes, contractions, digits, CJK), and seeded
    /// random fuzz. The safe-split condition is what makes this hold — see the module docs — and
    /// this test is its gate.
    #[test]
    fn segmented_matches_single_cursor() {
        let mut cases: Vec<Vec<u8>> = Vec::new();
        cases.push("The quick brown fox. Don't 12345 numbers, \u{00BD}\u{00B2}\u{00BC} \u{2168}! \u{00E9} caf\u{00E9} \u{4E2D}\u{6587} x_y a1b2c3 hello  world\ttabs\nnewlines   end ".as_bytes().to_vec());
        cases.push("IT'S O'Brien can't 'quoted' l'\u{00E9}t\u{00E9} rock'n'roll\r\n0 42 999 1000 1234567 v1.2.3 3.14159 1,000,000 end\n\n\nlines\r\n\r\n  \t  trailing   ".as_bytes().to_vec());
        // Long runs straddling many block edges — the straddling-token chain's real workload.
        cases.push(format!("{} x {}", "a".repeat(300), "\u{4e2d}".repeat(150)).into_bytes());
        cases.push(format!("{} {} {}", " ".repeat(200), "1".repeat(150), "!".repeat(120)).into_bytes());
        // ws/newline mixes — the `anl` retraction and `\s*[,\r\n]+` algebra at every phase.
        cases.push("a\n \n\n b  \t c\r\n".repeat(60).into_bytes());
        cases.push("x\n\n\n \n \n y".repeat(80).into_bytes());
        // Contractions and apostrophes — the scalar contraction walk at block edges.
        cases.push("don't y'all rock'n'roll l'\u{00E9}t\u{00E9} I've we've 're've ".repeat(40).into_bytes());
        // Digits — the `\p{N}` group rule (cap 1) across edges.
        cases.push(format!("{} {}", "1234567890 ".repeat(80), "9".repeat(100)).into_bytes());
        // A dense mixed unit, repeated: every block edge lands mid-construct at some phase.
        let unit = "The 42 dogs don't \"wait\" \u{2014} \u{4e2d}\u{6587} x_y\tfoo\r\nbar  ";
        cases.push(unit.repeat(60).into_bytes());
        // Printable-ASCII cycle — every class in rotation.
        cases.push((0x20u8..0x7Fu8).cycle().take(9000).collect());
        // Multibyte chars straddling the very first and last block edges.
        cases.push(format!("\u{4e2d}\u{6587}\u{1F600}{}end", "x".repeat(200)).into_bytes());

        // Seeded fuzz: weighted alphabets, random lengths, occasional long runs.
        let mut state: u64 = 0x2545F4914F6CDD1D;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..150 {
            let len = 64 + (rnd() % 16_000) as usize;
            let mut t = Vec::with_capacity(len);
            while t.len() < len {
                match rnd() % 10 {
                    0 | 1 | 2 => t.extend("abcXYZ ".bytes()),
                    3 => t.push(b'\n'),
                    4 => t.extend("0123456789".bytes()),
                    5 => t.extend("'!?,.-".bytes()),
                    6 => t.extend("\u{4e2d}\u{6587}".as_bytes()),
                    7 => t.extend("\u{e9}".as_bytes()),
                    8 => t.extend(" \t\r".bytes()),
                    _ => {
                        // a long run of one class — letter, digit, space or punct
                        let run = (1 + rnd() % 300) as usize;
                        let c = match rnd() % 4 {
                            0 => b'a',
                            1 => b'7',
                            2 => b' ',
                            _ => b'!',
                        };
                        t.extend(std::iter::repeat(c).take(run));
                    }
                }
            }
            cases.push(t);
        }

        for (ci, text) in cases.iter().enumerate() {
            let n = text.len();
            let mut tags = vec![0u8; n];
            classify(text, &mut tags);
            let nblk = n.div_ceil(64);
            let mut starts_a = vec![0u64; nblk + 2];
            let mut starts_b = vec![0u64; nblk + 2];
            let mut flags_a = vec![0u64; nblk + 2];
            let mut flags_b = vec![0u64; nblk + 2];
            let mut out_a = vec![Span::default(); n + 1];
            let mut out_b = vec![Span::default(); n + 1];
            let k1 = crate::bitcannon_qwen4(text, &tags, &mut starts_a, &mut flags_a, &mut out_a);
            for &cursors in &[1usize, 2, 3, 4, 5, 7, 8, 16] {
                for &interleaved in &[false, true] {
                    starts_b.fill(0);
                    let k2 = crate::bitcannon_qwen4_seg(
                        text,
                        &tags,
                        &mut starts_b,
                        &mut flags_b,
                        &mut out_b,
                        cursors,
                        interleaved,
                    );
                    assert_eq!(k1, k2, "case {ci} ({} bytes) cursors={cursors} interleaved={interleaved}: span count", n);
                    assert_eq!(
                        &out_a[..k1],
                        &out_b[..k2],
                        "case {ci} ({} bytes) cursors={cursors} interleaved={interleaved}: spans differ",
                        n
                    );
                }
            }
        }
    }

    /// The safe-split scan must actually find the requested cursors on realistic text (and degrade
    /// gracefully — to one segment — on tiny or pathological input).
    #[test]
    fn safe_splits_find_cursors_and_degrade() {
        let unit = "The 42 dogs don't \u{2014} \u{4e2d}\u{6587} x_y\tfoo\r\nbar  ";
        let text = unit.repeat(200); // ~12 KB
        let mut tags = vec![0u8; text.len()];
        classify(text.as_bytes(), &mut tags);
        let splits = safe_splits(&tags, text.len(), 4);
        assert!(splits.len() >= 3, "expected ~4 segments, got {splits:?}");
        assert_eq!(splits.first(), Some(&0));
        assert_eq!(splits.last(), Some(&text.len()));
        assert!(splits.windows(2).all(|w| w[1] >= w[0] + MIN_SEGMENT));
        // Tiny input: one segment.
        let tiny = b"hi there".to_vec();
        let mut tt = vec![0u8; tiny.len()];
        classify(&tiny, &mut tt);
        assert_eq!(safe_splits(&tt, tiny.len(), 8), vec![0, tiny.len()]);
    }

    /// The strongest check: the whole 200 MB enwik9 subset, segmented vs single-cursor, span
    /// checksums equal. Skipped when the corpus is not present.
    #[test]
    fn segmented_enwik9_checksum() {
        let path = format!("{}/.cache/bbt-corpus/enwik9-200m.txt", std::env::var("HOME").unwrap());
        let Ok(text) = std::fs::read(&path) else { return };
        let n = text.len();
        let mut tags = vec![0u8; n];
        classify(&text, &mut tags);
        let nblk = n.div_ceil(64);
        let mut starts = vec![0u64; nblk + 2];
        let mut flags = vec![0u64; nblk + 2];
        let mut out = vec![Span::default(); n + 1];
        let fold = |spans: &[Span]| -> (u64, u64) {
            let mut fnv: u64 = 0xcbf29ce484222325;
            for &s in spans {
                fnv = (fnv ^ u64::from(s.start)).wrapping_mul(0x100000001b3);
                fnv = (fnv ^ u64::from(s.end)).wrapping_mul(0x100000001b3);
            }
            (fnv, spans.len() as u64)
        };
        let k1 = crate::bitcannon_qwen4(&text, &tags, &mut starts, &mut flags, &mut out);
        let single = fold(&out[..k1]);
        for &cursors in &[2usize, 4, 8] {
            for &interleaved in &[false, true] {
                starts.fill(0);
                let k2 = crate::bitcannon_qwen4_seg(
                    &text,
                    &tags,
                    &mut starts,
                    &mut flags,
                    &mut out,
                    cursors,
                    interleaved,
                );
                assert_eq!(single, fold(&out[..k2]), "enwik9 cursors={cursors} interleaved={interleaved}");
            }
        }
        println!("enwik9 segmented checksums match: {single:?}");
    }

    /// Where the split stage's cycles actually go: build (NEON block builder + driver) vs rule
    /// (the grammar algebra) vs emit (bitmap -> spans walk). Run on demand:
    /// `cargo test -p bitcannon --release -- --ignored breakdown --nocapture`
    #[test]
    #[ignore]
    fn breakdown() {
        // Corpus: the enwik9 subset when present (the real workload), else a synthetic mix.
        let text = match std::fs::read(std::env::var("BBT_CORPUS").unwrap_or_else(|_| {
            format!("{}/.cache/bbt-corpus/enwik9-200m.txt", std::env::var("HOME").unwrap())
        })) {
            Ok(t) => t,
            Err(_) => {
                let mut t = String::new();
                for i in 0..200_000 {
                    t.push_str(&format!(
                        "The quick brown fox {} jumps over 12345 don't lazy dogs! café 中文 x_y\n",
                        i
                    ));
                }
                t.into_bytes()
            }
        };
        let n = text.len();
        let nblk = n.div_ceil(64);
        let mut tags = vec![0u8; n];
        let mut starts = vec![0u64; nblk + 2];
        let mut flags = vec![0u64; nblk + 2];
        let mut out = vec![Span::default(); n + 1];

        let reps = 5;
        // Warm-up rep, unmeasured: touches every buffer (the spans buffer alone is 8x the
        // corpus) so the measured reps do not carry first-touch page faults.
        classify(&text, &mut tags);
        crate::bitcannon_qwen4(&text, &tags, &mut starts, &mut flags, &mut out);
        let mut t_cls = std::time::Duration::ZERO;
        let mut t_full = std::time::Duration::ZERO;
        let mut t_build = std::time::Duration::ZERO;
        let mut t_emit = std::time::Duration::ZERO;
        let mut k_full = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            classify(&text, &mut tags);
            t_cls += t0.elapsed();

            let t0 = Instant::now();
            k_full = crate::bitcannon_qwen4(&text, &tags, &mut starts, &mut flags, &mut out);
            t_full += t0.elapsed();

            // Build + driver only: a null rule that writes no starts. `starts` keeps whatever the
            // full run left behind; the null rule overwrites every word with zeroes.
            let t0 = Instant::now();
            crate::blocks(
                n,
                &tags,
                &mut starts[..],
                None,
                crate::CODE_CONT,
                crate::CODE_CONT,
                |base, len, seed| crate::models::cl100k::cls_qwen4(&text, &tags, base, len, seed),
                |_, _| crate::Out { st: 0, patch: 0, flag: 0 },
            );
            t_build += t0.elapsed();

            // Emit alone, over the real bitmap the last full run produced: rebuild it first.
            crate::bitcannon_qwen4(&text, &tags, &mut starts, &mut flags, &mut out);
            let t0b = Instant::now();
            crate::emit(&starts[..nblk], &[], nblk, n, &mut out);
            t_emit += t0b.elapsed();
        }
        let gb = |d: std::time::Duration| n as f64 / d.as_secs_f64() / reps as f64 / 1e9;
        println!("corpus: {} bytes, {} blocks, {} reps", n, nblk, reps);
        println!("classify     : {:>9.3?}  {:>6.2} GB/s", t_cls / reps as u32, gb(t_cls));
        println!("split (full) : {:>9.3?}  {:>6.2} GB/s  spans={}", t_full / reps as u32, gb(t_full), k_full);
        println!("build+driver : {:>9.3?}  {:>6.2} GB/s", t_build / reps as u32, gb(t_build));
        println!("emit alone   : {:>9.3?}  {:>6.2} GB/s", t_emit / reps as u32, gb(t_emit));
        println!("=> rule      : {:>9.3?}  {:>6.2} GB/s (full - build - emit)", (t_full - t_build - t_emit) / reps as u32, gb(t_full - t_build - t_emit));
    }
}