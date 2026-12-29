//! DeepSeek-V3/V4 pre-tokenization: the `Sequence` of `\p{N}{1,3}` → `[一-龥぀-ゟ゠-ヿ]+` →
//! the big regex, all `Isolated`, as one bitstream program.

use crate::classify::{Tag, classify_ascii_byte};
use crate::simd::{
    ascii_gap64_arr, ascii_letter64_arr, eq64_arr, is_all_ascii64, nl64_arr, range64_arr,
};
use crate::{
    Block, BlockOut, DigitRun, TrailingNewline, after_last_nl, bit63, blocks, build_block_tags,
    plane, scanthru, shl1, shr1, to_lead,
};

/// Compact per-block class streams for DeepSeek
/// (`punct_or_sym = valid_mask & !(letter_or_mark_raw | digit_raw | whitespace | gap | cjk)`).
#[derive(Clone, Copy, Default)]
struct DeepSeekBlock {
    cont: u64,
    letter_or_mark_raw: u64,
    digit_raw: u64,
    newline: u64,
    space: u64,
    whitespace: u64,
    gap: u64,
    cjk: u64,
}

impl Block for DeepSeekBlock {
    #[inline(always)]
    fn cont(&self) -> u64 {
        self.cont
    }
}

/// Previous block's bit-63 class flags.
#[derive(Clone, Copy, Default)]
struct PrevEdge {
    letter_or_mark: bool,
    prefix: bool,
    whitespace: bool,
    gap: bool,
    punct_or_sym: bool,
    space: bool,
    cjk_letter: bool,
    cjk_punct: bool,
    newline: bool,
    digit: bool,
}

/// Cross-block state that is not a raw plane.
#[derive(Default)]
struct Carry {
    alt1_alpha_open: bool, // an alt-1 `[A-Za-z]+` run is still open
    nl_tail_open: bool,    // a `[\p{P}\p{S}]+[\r\n]*` newline tail is still open
    prev_edge: PrevEdge,
    digit_run: DigitRun,
    trailing_nl: TrailingNewline,
}

/// Extract one block's streams directly from `text` on pure-ASCII 64B blocks, or from bit-field tags.
#[inline]
fn build_block(
    text: &[u8],
    block_start: usize,
    block_len: usize,
    prev_tag: Tag,
    prev_cjk: bool,
) -> (DeepSeekBlock, Tag, bool) {
    if block_len == 64 {
        let chunk: &[u8; 64] = text[block_start..block_start + 64].try_into().unwrap();
        if is_all_ascii64(chunk) {
            let letter_or_mark_raw = ascii_letter64_arr(chunk);
            let digit_raw = range64_arr(chunk, b'0', 9);
            let space = eq64_arr(chunk, b' ');
            let whitespace = space | range64_arr(chunk, 0x09, 4);
            // Why unconditional `nl64_arr` / `ascii_gap64_arr`: avoids 50/50 branch mispredicts
            // on English prose (-38% regression when gated on `ws_ctrl != 0`).
            let newline = nl64_arr(chunk);
            let gap = ascii_gap64_arr(chunk);
            return (
                DeepSeekBlock {
                    cont: 0,
                    letter_or_mark_raw,
                    digit_raw,
                    newline,
                    space,
                    whitespace,
                    gap,
                    cjk: 0,
                },
                classify_ascii_byte(chunk[63]),
                false,
            );
        }
    }
    let valid_mask = if block_len == 64 {
        !0u64
    } else {
        (1u64 << block_len) - 1
    };
    let (planes, last_tag) =
        build_block_tags::<true>(text, block_start, block_len, plane::LO4, prev_tag, prev_cjk);
    let (bit0, bit1, bit2, bit3, cjk) = (
        planes.code_bit0,
        planes.code_bit1,
        planes.code_bit2,
        planes.code_bit3,
        planes.cjk_mask,
    );
    let letter_or_mark_raw = !bit3 & !bit2 & valid_mask;
    let num_or_ws = !bit3 & bit2;
    let digit_raw = num_or_ws & !bit1 & !bit0;
    let newline = num_or_ws & !bit1 & bit0;
    let space = num_or_ws & bit1 & !bit0;
    let whitespace = num_or_ws & (bit1 | bit0);
    let punct_or_sym_raw = bit3 & !(bit1 & bit0);
    let gap = valid_mask & !(digit_raw | letter_or_mark_raw | punct_or_sym_raw | whitespace | cjk);
    (
        DeepSeekBlock {
            cont: planes.is_cont,
            letter_or_mark_raw,
            digit_raw,
            newline,
            space,
            whitespace,
            gap,
            cjk,
        },
        last_tag,
        cjk >> (block_len - 1) & 1 != 0,
    )
}

/// DeepSeek-V3/V4 pre-tokenization. Populates `starts` (len ≥ `div_ceil(64)`).
pub(crate) fn mark_starts(text: &[u8], starts: &mut [u64]) {
    let text_len = text.len();
    let num_blocks = text_len.div_ceil(64);
    assert!(starts.len() >= num_blocks);
    let mut carry = Carry::default();

    blocks(
        text_len,
        starts,
        (Tag::CONT, false),
        |block_start, block_len, (prev_tag, prev_cjk)| {
            let (block, last_tag, last_cjk) =
                build_block(text, block_start, block_len, prev_tag, prev_cjk);
            (block, (last_tag, last_cjk))
        },
        |ctx, starts| {
            let (valid_mask, block_len, lead_mask) = (ctx.valid_mask, ctx.block_len, ctx.lead_mask);
            let (cont, letter_or_mark_raw, digit_raw, newline, space, whitespace, gap, cjk) = (
                ctx.current.cont,
                ctx.current.letter_or_mark_raw,
                ctx.current.digit_raw,
                ctx.current.newline,
                ctx.current.space,
                ctx.current.whitespace,
                ctx.current.gap,
                ctx.current.cjk,
            );
            let cjk_letter = cjk & letter_or_mark_raw;
            let cjk_punct = cjk & !letter_or_mark_raw;
            let digit = digit_raw & !cjk;
            let letter_or_mark = letter_or_mark_raw & !cjk;
            let punct_or_sym =
                valid_mask & !(digit_raw | letter_or_mark_raw | whitespace | gap | cjk);
            // `[^\r\n\p{L}\p{P}\p{S}]?` — the letter alternative's optional one-char prefix.
            let prefix = (whitespace & !newline) | gap;

            let next_first_digit_raw = (ctx.next.digit_raw & 1) != 0;
            let next_first_ws = (ctx.next.whitespace & 1) != 0;
            let next_first_cjk = (ctx.next.cjk & 1) != 0;
            let next_first_digit = next_first_digit_raw && !next_first_cjk;
            let next_first_letter_or_mark =
                ((ctx.next.letter_or_mark_raw & !ctx.next.cjk) & 1) != 0;

            let prev_edge = carry.prev_edge;

            // A char that is both its own first and last byte is single-byte, i.e. ASCII; an ASCII
            // char in `\p{L}∪\p{M}` is exactly `[A-Za-z]` (ASCII has no marks).
            let ascii = lead_mask & ctx.last_byte_mask;
            let ascii_alpha = letter_or_mark_raw & ascii;

            // ── run starts. All purely backward-looking, so the carry alone makes them exact. ──
            let prev_punct_or_sym = shl1(punct_or_sym, prev_edge.punct_or_sym);
            let letter_start = letter_or_mark
                & lead_mask
                & !shl1(letter_or_mark, prev_edge.letter_or_mark)
                & !shl1(prefix, prev_edge.prefix);
            let whitespace_start = whitespace & lead_mask & !shl1(whitespace, prev_edge.whitespace);
            let gap_start = gap & lead_mask & !shl1(gap, prev_edge.gap);
            let punct_start =
                punct_or_sym & lead_mask & !prev_punct_or_sym & !shl1(space, prev_edge.space);
            let cjk_start = (cjk_letter & lead_mask & !shl1(cjk_letter, prev_edge.cjk_letter))
                | (cjk_punct & lead_mask & !shl1(cjk_punct, prev_edge.cjk_punct));

            // ── Split-1 `\p{N}{1,3}`
            let digit_groups = carry
                .digit_run
                .starts(3, digit, lead_mask, cont, prev_edge.digit);

            // ── whitespace: `\s*[\r\n]+ | \s+(?!\S) | \s+`.
            let after_nl = after_last_nl(
                shl1(newline, prev_edge.newline),
                newline,
                whitespace,
                lead_mask,
            );
            let steal_last_byte = whitespace
                & !newline
                & ctx.last_byte_mask
                & !ctx.eof_mask
                & !shr1(whitespace, next_first_ws)
                & !(shr1(digit_raw, next_first_digit_raw) | shr1(cjk, next_first_cjk));
            let (steal, steal_patch) = to_lead(steal_last_byte, cont, ctx.prev_cont);
            let (gap_steal, gap_patch) = to_lead(
                gap & ctx.last_byte_mask & shr1(letter_or_mark, next_first_letter_or_mark),
                cont,
                ctx.prev_cont,
            );

            // ── alt-1 `[ascii_punct][A-Za-z]+`
            let next_is_ascii_alpha =
                !ctx.is_last_block && text[ctx.block_start + block_len].is_ascii_alphabetic();
            let alt1 = punct_start & ascii & shr1(ascii_alpha, next_is_ascii_alpha);
            let alt1_start = ((alt1 as u128) << 1) | u128::from(carry.alt1_alpha_open);
            let alt1_end = scanthru(alt1_start, ascii_alpha as u128);
            let alt1_span = alt1_end.wrapping_sub(alt1_start);
            // ── a punct run's `[\r\n]*` tail swallows the newlines directly behind it.
            let nl_tail_start = ((prev_punct_or_sym & newline & lead_mask) as u128)
                | u128::from(carry.nl_tail_open);
            let nl_tail_end = scanthru(nl_tail_start, newline as u128);
            let nl_tail_span = nl_tail_end.wrapping_sub(nl_tail_start);

            carry.trailing_nl.retract(
                starts,
                prev_edge.whitespace,
                whitespace,
                newline,
                valid_mask,
            );

            let mut block_starts = digit_groups
                | letter_start
                | whitespace_start
                | gap_start
                | punct_start
                | cjk_start
                | after_nl
                | steal
                | gap_steal;
            block_starts &= !(alt1_span as u64) & !(nl_tail_span as u64);
            block_starts |= alt1_end as u64 | nl_tail_end as u64;

            // ── carries ───────────────────────────────────────────────────────────────────────
            carry.alt1_alpha_open = alt1_end >> 64 != 0;
            carry.nl_tail_open = nl_tail_end >> 64 != 0;
            carry.digit_run.commit(
                3,
                digit_groups,
                digit,
                lead_mask,
                valid_mask,
                block_len,
                next_first_digit,
            );
            carry.trailing_nl.commit(
                ctx.block_start,
                after_nl,
                whitespace,
                valid_mask,
                block_len,
                nl_tail_end as u64,
                next_first_ws,
                prev_edge.whitespace,
            );
            carry.prev_edge = PrevEdge {
                letter_or_mark: bit63(letter_or_mark),
                prefix: bit63(prefix),
                whitespace: bit63(whitespace),
                gap: bit63(gap),
                punct_or_sym: bit63(punct_or_sym),
                space: bit63(space),
                cjk_letter: bit63(cjk_letter),
                cjk_punct: bit63(cjk_punct),
                newline: bit63(newline),
                digit: bit63(digit),
            };

            BlockOut {
                starts: block_starts,
                prev_block_patch: steal_patch | gap_patch,
            }
        },
    );
}
