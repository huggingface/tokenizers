//! The **o200k regex family** — one implementation, three regexes.
//!
//! o200k_base / GPT-4o (byte-for-byte what **Llama-4, gpt-oss and MiniMax-M2** ship), Mistral
//! `tekken`, and `kimi-k2` are the same grammar with four knobs:
//!
//! | knob | o200k | tekken | kimi |
//! |---|---|---|---|
//! | `SLASH_TAIL` — rule-4 tail includes `/` (`[\r\n/]*` vs `[\r\n]*`) | yes | yes | no |
//! | `CONTR` — letter tokens take a `(?i:'s\|'t\|…)` suffix | yes | no | yes |
//! | `DIGITS` — rule-3 cap, `\p{N}{1,DIGITS}` | 3 | 1 | 3 |
//! | `HAN` — leading `[\p{Han}]+` arm, Han subtracted from letter classes | no | no | yes |
//!
//! Two things are worth knowing before reading the algebra:
//!
//!  1. **The case split is pure bit algebra (`scanthru` + `later_in_run`) with lazy cross-block
//!     lookahead.** `[UC]*[LC]+ | [UC]+[LC]*` has no local form: `中Qz` is ONE token (a U after a C
//!     is not a boundary) but `ʰABC` is two (it is, when no L follows). Within a block, `scanthru`
//!     and `later_in_run` decide every cut branchlessly; only a candidate
//!     `case_split_before_trailing_upper` in a block's trailing letter run peeks ahead via
//!     `has_later_lower_or_caseless`.
//!  2. **The contraction is a SUFFIX here, not an alternative.** cl100k emits `'t` as its own token;
//!     o200k glues it onto the letter token before it via [`SuffixCarry::apply`], which suppresses
//!     interior starts and forces a token start just past the suffix.

use crate::classify::{Tag, char_len, classify_char_at};
use crate::{
    Block, BlockOut, DigitRun, TrailingNewline, after_last_nl, bit63, blocks, build_block_tags,
    contr_len, fill_to_last, later_in_run, lead_run, plane, scanthru, shl1, shr1, to_lead,
    trail_run,
};

/// o200k_base / GPT-4o (also Llama-4, gpt-oss, MiniMax-M2).
pub(crate) fn mark_o200k(text: &[u8], starts: &mut [u64]) {
    run::<true, true, 3, false>(text, starts);
}

/// Mistral `tekken` (o200k without contraction suffix, single-digit `\p{N}`).
pub(crate) fn mark_tekken(text: &[u8], starts: &mut [u64]) {
    run::<true, false, 1, false>(text, starts);
}

/// Kimi-K2 / K3 (o200k + leading `[\p{Han}]+` arm, `[\r\n]*` rule-4 tail).
pub(crate) fn mark_kimi(text: &[u8], starts: &mut [u64]) {
    run::<false, true, 3, true>(text, starts);
}

/// Compact raw bit-planes for one 64-byte block (5 `u64`s for o200k/tekken, 6 for kimi — down
/// from 16 derived streams). Keeping `current` and `next` compact and collapsing `prev_edge` to
/// scalar carries eliminates register spills across `build_block_tags`.
#[derive(Clone, Copy, Default)]
struct O200kPlanes {
    cont: u64,
    code_bit0: u64,
    code_bit1: u64,
    code_bit2: u64,
    code_bit3: u64,
    han: u64,
}

impl Block for O200kPlanes {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Previous block's bit-63 class flags.
#[derive(Clone, Copy, Default)]
struct PrevEdge {
    space: bool,
    whitespace: bool,
    newline: bool,
    caseless_or_mark: bool,
    other: bool,
    letter: bool,
    digit: bool,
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
    /// Returns `(suffix_mask, suffix_opens)`.
    #[inline]
    fn apply(
        &mut self,
        text: &[u8],
        apo_after: u64,
        block_start: usize,
        text_len: usize,
    ) -> (u64, u64) {
        let mut suffix_mask = self.carry;
        let mut suffix_opens = self.force;
        self.carry = 0;
        self.force = 0;
        let mut candidates = apo_after;
        while candidates != 0 {
            let bit_idx = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            let byte_pos = block_start + bit_idx;
            if byte_pos == self.end {
                continue; // its predecessor is inside a suffix: `?` applies once
            }
            let match_len = contr_len(text, byte_pos, true);
            if match_len == 0 {
                continue;
            }
            self.end = byte_pos + match_len;
            let match_end = bit_idx + match_len;
            let in_block = if match_end >= 64 {
                !0u64
            } else {
                (1u64 << match_end) - 1
            };
            suffix_mask |= in_block & !((1u64 << bit_idx) - 1);
            if match_end > 64 {
                self.carry |= (1u64 << (match_end - 64)) - 1;
            }
            // The suffix ENDS its token, so the next char opens one (`a'sa` → `a's`, `a`).
            if byte_pos + match_len < text_len {
                if match_end < 64 {
                    suffix_opens |= 1u64 << match_end;
                } else {
                    self.force |= 1u64 << (match_end - 64);
                }
            }
        }
        (suffix_mask, suffix_opens)
    }
}

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    nl_tail_open: bool,
    mark_other_open: bool, // a mark stretch rule 4 took was still running at the last edge
    prev_other_start_smeared: bool,
    prev_absorbed: bool, // the block's last byte was eaten by a `[\r\n/]*` tail
    lower_caseless_open: bool, // a `lower_or_caseless` run was still open at the last block edge
    han_open: bool,      // a `[\p{Han}]+` token was still open at the last block edge
    prev_edge: PrevEdge,
    digit_run: DigitRun,
    trailing_nl: TrailingNewline,
    suffix: SuffixCarry,
}

/// Extract one block's raw bit-planes directly from `text` via fused bit-field tags.
#[inline]
fn extract_block_planes<const HAN: bool>(
    text: &[u8],
    block_start: usize,
    block_len: usize,
    prev_tag: Tag,
) -> (O200kPlanes, Tag) {
    let plane_mask = if HAN {
        plane::LO4 | plane::HAN
    } else {
        plane::LO4
    };
    let (planes, last_tag) =
        build_block_tags::<false>(text, block_start, block_len, plane_mask, prev_tag, false);
    (
        O200kPlanes {
            cont: planes.is_cont,
            code_bit0: planes.code_bit0,
            code_bit1: planes.code_bit1,
            code_bit2: planes.code_bit2,
            code_bit3: planes.code_bit3,
            han: if HAN { planes.is_han } else { 0 },
        },
        last_tag,
    )
}

/// Forward scan from `start` when a candidate `case_split_before_trailing_upper` sits in the
/// trailing letter run of a block. Returns `true` if lowercase, caseless, or mark appears before
/// the letter run ends (suppressing the cut).
fn has_later_lower_or_caseless<const HAN: bool>(text: &[u8], start: usize) -> bool {
    let text_len = text.len();
    let mut pos = start;
    while pos < text_len {
        let lead = text[pos];
        if lead & 0xC0 == 0x80 {
            pos += 1;
            continue;
        }
        let tag = classify_char_at(text, pos);
        let nibble = tag.code_nibble();
        if nibble == 0 {
            pos += char_len(lead);
            continue; // Uppercase: keep scanning
        }
        return nibble <= 3 && (!HAN || !tag.is_han());
    }
    false
}

/// Run the o200k-family grammar (`o200k`, `tekken`, `kimi`), populating `starts`.
fn run<const SLASH_TAIL: bool, const CONTR: bool, const DIGITS: usize, const HAN: bool>(
    text: &[u8],
    starts: &mut [u64],
) {
    let text_len = text.len();
    let num_blocks = text_len.div_ceil(64);
    assert!(starts.len() >= num_blocks);
    let mut carry = Carry::default();

    blocks(
        text_len,
        starts,
        Tag::CONT,
        |block_start, block_len, prev_tag| {
            extract_block_planes::<HAN>(text, block_start, block_len, prev_tag)
        },
        |ctx, starts| {
            let (valid_mask, block_len, lead_mask) = (ctx.valid_mask, ctx.block_len, ctx.lead_mask);
            let (bit0, bit1, bit2, bit3, cont) = (
                ctx.current.code_bit0,
                ctx.current.code_bit1,
                ctx.current.code_bit2,
                ctx.current.code_bit3,
                ctx.current.cont,
            );
            let letter_or_mark = !bit3 & !bit2 & valid_mask;
            let uppercase = letter_or_mark & !bit1 & !bit0;
            let lowercase = letter_or_mark & !bit1 & bit0;
            let caseless_raw = letter_or_mark & bit1 & !bit0;
            let mark_raw = letter_or_mark & bit1 & bit0;
            let num_or_ws = !bit3 & bit2;
            let digit = num_or_ws & !bit1 & !bit0;
            let newline = num_or_ws & !bit1 & bit0;
            let space = num_or_ws & bit1 & !bit0;
            let whitespace = num_or_ws & (bit1 | bit0);
            let apostrophe = if CONTR {
                bit3 & !bit2 & !bit1 & !bit0
            } else {
                0
            };
            let slash = if SLASH_TAIL { bit3 & bit2 } else { 0 };
            let (caseless, mark, other_raw, han, dual, letter_base) = if HAN {
                let han = ctx.current.han;
                (
                    caseless_raw & !han,
                    mark_raw & !han,
                    bit3 | (han & mark_raw),
                    han,
                    han & !caseless_raw,
                    letter_or_mark & !han,
                )
            } else {
                (caseless_raw, mark_raw, bit3, 0, 0, letter_or_mark)
            };

            let next_num_or_ws = (!ctx.next.code_bit3 & ctx.next.code_bit2) & 1;
            let next_first_digit =
                (next_num_or_ws & !ctx.next.code_bit1 & !ctx.next.code_bit0) != 0;
            let next_first_ws = (next_num_or_ws & (ctx.next.code_bit1 | ctx.next.code_bit0)) != 0;

            let prev_space = shl1(space, carry.prev_edge.space);
            let prev_ws = shl1(whitespace, carry.prev_edge.whitespace);
            let prev_nl = shl1(newline, carry.prev_edge.newline);
            let next_ws = shr1(whitespace, next_first_ws);

            // Rule 4's `[\r\n/]*` tail. `/` is in BOTH the `+` body and the tail, so one tail run
            // can collect SEVERAL markers (`!\n/\n`: the `\n` after `!` and the `\n` after `/`).
            let tail_class = newline | slash;

            // ── rule 4 ` ?[^\s\p{L}\p{N}]+[\r\n/]*` and rules 5-7 — identical to cl100k.
            let other_base = other_raw & !dual; // a Han "other" joins only via `han_other_in_punct`
            let mut other = other_base;
            let mut other_start;
            let mut other_start_smeared;
            let mut mark_other;
            let mut han_other_in_punct = 0; // Han `\p{P}\p{S}\p{M}` an open rule-4 run keeps eating
            let (mut nl_tail_end, mut nl_tail_span);
            loop {
                let prev_other = shl1(other, carry.prev_edge.other);
                let nl_tail_start =
                    (prev_other & newline & lead_mask) | u64::from(carry.nl_tail_open);
                nl_tail_end = scanthru(nl_tail_start as u128, tail_class as u128);
                nl_tail_span = fill_to_last(nl_tail_start & tail_class, tail_class);

                let unabsorbed_other = other & !nl_tail_span;
                let prev_unabsorbed_other = shl1(
                    unabsorbed_other,
                    carry.prev_edge.other && !carry.prev_absorbed,
                );
                other_start = other
                    & lead_mask
                    & !nl_tail_span // a char INSIDE the tail never opens a run
                    & !prev_unabsorbed_other
                    & !prev_space;

                other_start_smeared = fill_to_last(
                    shl1(other_start, carry.prev_other_start_smeared) & cont,
                    cont,
                ) | other_start;

                mark_other = if mark != 0 || carry.mark_other_open {
                    let contested = fill_to_last(prev_unabsorbed_other & mark & lead_mask, mark);
                    let claimed = fill_to_last(
                        shl1(other_start_smeared, carry.prev_other_start_smeared)
                            & mark
                            & lead_mask,
                        mark,
                    );
                    let mut claimed_marks = contested & !claimed;
                    if carry.mark_other_open {
                        claimed_marks |= lead_run(mark, valid_mask);
                    }
                    claimed_marks
                } else {
                    0
                };
                if HAN {
                    let han_other = other_raw & dual;
                    han_other_in_punct =
                        fill_to_last(han_other & (prev_unabsorbed_other | prev_space), han_other);
                }
                let grown = other_base | mark_other | han_other_in_punct;
                if grown == other {
                    break;
                }
                other = grown;
            }
            let letter = letter_base & !mark_other;
            let prev_letter = shl1(letter, carry.prev_edge.letter);

            let whitespace_start = whitespace & lead_mask & !prev_ws;
            let (steal, steal_patch) = to_lead(
                whitespace & !newline & ctx.last_byte_mask & !ctx.eof_mask & !next_ws,
                cont,
                ctx.prev_cont,
            );
            let after_nl = after_last_nl(prev_nl, newline, whitespace, lead_mask);

            let letter_start = letter
                & lead_mask
                & !prev_letter
                & !(prev_ws & !prev_nl)
                & !shl1(other_start_smeared, carry.prev_other_start_smeared);

            // ── the contraction suffix `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`, resolved FIRST because its
            // letters belong to the token before it.
            let (suffix_mask, suffix_opens) = if CONTR {
                carry.suffix.apply(
                    text,
                    apostrophe & lead_mask & prev_letter,
                    ctx.block_start,
                    text_len,
                )
            } else {
                (0, 0)
            };

            // ── the letter alternation `[UC]*[LC]+ | [UC]+[LC]*`, in bits.
            let letter_for_case = letter & !suffix_mask;
            let case_gate = uppercase & lead_mask & prev_letter;
            let lower_or_caseless = letter_for_case & !uppercase;
            let caseless_or_mark = (caseless | mark) & letter_for_case;
            let lower_seed =
                ((lowercase & letter_for_case) as u128) | u128::from(carry.lower_caseless_open);
            let lower_run_end = scanthru(lower_seed, lower_or_caseless as u128);
            let case_split_after_lower = (lower_run_end as u64) & letter_for_case;
            carry.lower_caseless_open = lower_run_end >> 64 != 0;

            let case_split_before_trailing_upper = if case_gate == 0 {
                0
            } else {
                let candidates = uppercase
                    & lead_mask
                    & shl1(caseless_or_mark, carry.prev_edge.caseless_or_mark);
                if candidates == 0 {
                    0
                } else {
                    let upper_or_caseless_raw = letter_base & !lowercase;
                    let caseless_or_mark_raw = (caseless | mark) & letter_base;
                    let has_later_lower = later_in_run(lowercase, letter_base);
                    let has_later_caseless_or_mark =
                        later_in_run(caseless_or_mark_raw, upper_or_caseless_raw);
                    let mut cut = candidates & !has_later_caseless_or_mark & !has_later_lower;
                    if cut != 0 && !ctx.is_last_block {
                        let trailing_letters = trail_run(letter_base, valid_mask, block_len);
                        if cut & trailing_letters != 0
                            && has_later_lower_or_caseless::<HAN>(text, ctx.block_start + block_len)
                        {
                            cut &= !trailing_letters;
                        }
                    }
                    cut
                }
            };

            // ── kimi's `[\p{Han}]+`, ahead of everything else. Zero for the other two.
            let (digit_groups, han_tok) = if dual == 0 {
                let digit_groups =
                    carry
                        .digit_run
                        .starts(DIGITS, digit, lead_mask, cont, carry.prev_edge.digit);
                (digit_groups, han)
            } else {
                let han_in = if carry.han_open {
                    lead_run(han, valid_mask)
                } else {
                    0
                };
                let digit_all = digit & !han_in;
                let mut digit_groups = carry.digit_run.starts(
                    DIGITS,
                    digit_all,
                    lead_mask,
                    cont,
                    carry.prev_edge.digit,
                );
                let han_digit = digit & dual;
                let mut pending = digit_groups & han_digit;
                while pending != 0 {
                    let first_bit = pending & pending.wrapping_neg();
                    let run_end = scanthru(first_bit as u128, han as u128);
                    let after = if run_end >> 64 == 0 {
                        !((run_end as u64) - 1)
                    } else {
                        0
                    };
                    digit_groups = digit_groups & ((first_bit << 1).wrapping_sub(1))
                        | DigitRun::Idle.starts(DIGITS, digit_all & after, lead_mask, cont, false);
                    pending = digit_groups & han_digit & after;
                }
                let seeds =
                    han & !dual | other_raw & dual & !han_other_in_punct | digit_groups & han_digit;
                (digit_groups, han_in | fill_to_last(seeds & lead_mask, han))
            };
            let han_start = han_tok & lead_mask & !shl1(han_tok, carry.han_open);
            let effective_digits = digit & !han_tok;

            carry.trailing_nl.retract(
                starts,
                carry.prev_edge.whitespace,
                whitespace,
                newline,
                valid_mask,
            );

            let mut block_starts = digit_groups
                | letter_start
                | case_split_after_lower
                | case_split_before_trailing_upper
                | han_start
                | other_start
                | whitespace_start
                | after_nl
                | steal;
            block_starts &= !nl_tail_span;
            block_starts |= nl_tail_end as u64;
            block_starts &= !han_tok | han_start; // a digit group start inside `中〇` is not one
            block_starts &= !suffix_mask; // nothing inside a contraction suffix opens a token
            block_starts |= suffix_opens;

            // ── carries
            carry.nl_tail_open = nl_tail_end >> 64 != 0;
            carry.prev_absorbed = bit63(nl_tail_span);
            carry.digit_run.commit(
                DIGITS,
                digit_groups,
                effective_digits,
                lead_mask,
                valid_mask,
                block_len,
                next_first_digit,
            );
            carry.han_open = bit63(han_tok);
            carry.trailing_nl.commit(
                ctx.block_start,
                after_nl,
                whitespace,
                valid_mask,
                block_len,
                nl_tail_end as u64,
                next_first_ws,
                carry.prev_edge.whitespace,
            );
            carry.prev_other_start_smeared = bit63(other_start_smeared);
            carry.mark_other_open = bit63(mark_other);
            carry.prev_edge = PrevEdge {
                space: bit63(space),
                whitespace: bit63(whitespace),
                newline: bit63(newline),
                caseless_or_mark: bit63(caseless | mark),
                other: bit63(other),
                letter: bit63(letter),
                digit: bit63(effective_digits),
            };

            BlockOut {
                starts: block_starts,
                prev_block_patch: steal_patch,
            }
        },
    );
}
