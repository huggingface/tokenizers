//! Milestone 6 — multi-cursor pretokenization: safe split points + segmented execution.
//!
//! The single-cursor [`crate::blocks`] driver is a sequential chain: block `bi+1`'s build needs
//! the fill seed of block `bi`, and every rule carries a handful of scalars (`nl_run`, `dig`,
//! `anl`, `prev_osf`, the contraction carry) across the edge. This module breaks that chain by
//! cutting the text at **safe split points** — block edges where the entire cross-block state is
//! reconstructible from a bounded local window — and running one independent cursor per segment.
//!
//! # The safe-split condition
//!
//! A 64-byte block boundary `B` is safe when `text[B-1]` is neither whitespace nor a digit.
//! Under that condition every carry entering the first block after `B` is history-independent:
//!
//! - `nl_run` — the newline-run carry-out needs a `\n` at `B-1` to leave the previous block;
//!   `\n` is whitespace, so the carry-out is 0.
//! - `dig` — `Digits::open` needs a trailing digit run at `B-1`; digits are excluded, so the
//!   carry is `{open: false, since: 0}` and the group-phase history (the one genuinely unbounded
//!   dependency, a digit run longer than a block resets its phase) never reaches across `B`.
//! - `anl` — the retractable-start carry needs a trailing whitespace run at `B-1`; whitespace is
//!   excluded, so `Anl` commits `None` and the backward `\s*[\r\n]+` retraction cannot fire on
//!   the first block after `B` (and cannot need to patch a start in an earlier segment).
//! - `prev_osf`, the contraction carry, the fill seed and the `pv` streams are bounded-window
//!   functions of the 64 bytes before `B` (cont runs are ≤3 bytes, contractions ≤3 bytes, a seed
//!   lives on a lead ≤4 bytes back), so a one-block halo reproduces them exactly.
//!
//! A token may still *straddle* a safe split (a letter run has no length bound): the segment that
//! owns the straddling token's END emits it, seeded with the token's start found in its halo.
//! When that start sits deeper than the halo, the segment flags the boundary as suspect and the
//! emit fixup chains the start from the previous segment's open token. See [`SegEmit`].

/// Atom tags that make a block boundary UNSAFE (the byte before the edge): whitespace classes and
/// digit classes, coarse nibble first. `Newline=3 Space=4 WsOther=5`, `NumWord=1 NumOther=2`,
/// plus the refined `HanNum=0x31` (coarse 1).
#[inline]
fn unsafe_tag(tag: u8) -> bool {
    matches!(tag & 0x0F, 1 | 2 | 3 | 4 | 5) || tag == 0x31
}

/// Scan backwards from a block-aligned candidate for the nearest block edge `B` with
/// `text[B-1]` neither whitespace nor digit. Returns `None` when no edge in `[lo, hi]` qualifies
/// (the caller then keeps the single-cursor path for this text).
///
/// `tags` must cover `text` (one atom tag per byte, as [`crate::classify::classify`] emits).
#[allow(dead_code)] // wired up by the segmented driver below
pub(crate) fn safe_splits(tags: &[u8], text_len: usize, wanted: usize, wanted_len: usize) -> Vec<usize> {
    // Candidate edges: every `wanted_len`-th block boundary, searched backwards for a safe edge.
    let mut splits = Vec::with_capacity(wanted + 1);
    let mut next = wanted_len;
    let mut search_from = next;
    splits.push(0usize);
    while next < text_len {
        // Walk back from the candidate to a safe edge; skip the split when we fall past the
        // previous one (segments too short to be worth a cursor).
        let mut b = search_from;
        let found = loop {
            if b <= splits.last().unwrap() + 2 * 64 {
                break None;
            }
            if b >= 64 && !unsafe_tag(tags[b - 1]) {
                break Some(b);
            }
            b -= 64;
        };
        if let Some(b) = found {
            splits.push(b);
        }
        next += wanted_len;
        search_from = next;
    }
    if *splits.last().unwrap() < text_len {
        splits.push(text_len);
    }
    splits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Span;
    use crate::classify::classify;
    use std::time::Instant;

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