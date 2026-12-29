//! Explicit `Copy` cross-block state machines and shared grammar helpers.

use crate::bitops::{advance_char, last_pos, lead_run, trail_run};

/// `\p{N}{1,cap}` across a block edge: how many digits of the current group the run has consumed by
/// the time it leaves this block (`cap` is always in `2..64`, enforced by `DigitRun::commit`).
#[inline]
fn digits_since(
    group_starts: u64,
    trailing_digits: u64,
    digit_mask: u64,
    lead_mask: u64,
    prev_consumed: u32,
    cap: usize,
) -> u32 {
    let trailing_groups = group_starts & trailing_digits;
    let counted = if trailing_groups == 0 {
        prev_consumed + (digit_mask & lead_mask & trailing_digits).count_ones()
    } else {
        let from_last_group = !((1u64 << (63 - trailing_groups.leading_zeros())) - 1);
        (digit_mask & lead_mask & trailing_digits & from_last_group).count_ones()
    };
    counted % cap as u32
}

/// Cross-block state machine for `\p{N}{1,cap}` digit-group boundaries.
///
/// Tracks whether a digit run is open at the block edge and how many digits of the current
/// `cap`-sized group were already consumed (`Idle` makes `!open && consumed != 0` unrepresentable).
#[derive(Clone, Copy, Default)]
pub(crate) enum DigitRun {
    #[default]
    Idle,
    Open {
        consumed: u32,
    },
}

impl DigitRun {
    /// This block's group starts: a boundary every `cap` chars from the run start.
    ///
    /// `cap == 0` or `>= 64` means an unbounded `\p{N}+`: the run is one token.
    #[inline]
    pub(crate) fn starts(
        self,
        cap: usize,
        digit_mask: u64,
        lead_mask: u64,
        cont_mask: u64,
        prev_is_digit: bool,
    ) -> u64 {
        if digit_mask == 0 {
            return 0;
        }
        if cap == 1 {
            return digit_mask & lead_mask;
        }
        let mut markers = digit_mask & lead_mask & !((digit_mask << 1) | u64::from(prev_is_digit));
        if cap == 0 || cap >= 64 {
            return markers; // an unbounded `\p{N}+`: the run is one token
        }
        let cap_u32 = cap as u32;
        if let Self::Open { consumed } = self
            && prev_is_digit
        {
            let mut carried_start = lead_mask & lead_mask.wrapping_neg() & digit_mask;
            for _ in 0..((cap_u32 - consumed % cap_u32) % cap_u32) {
                carried_start = advance_char(carried_start, cont_mask) & digit_mask & lead_mask;
            }
            markers |= carried_start;
        }
        let mut groups = markers;
        if digit_mask & cont_mask == 0 {
            // Fast path: every digit here is single-byte, so "cap chars on" is a plain shift
            // against a mask asking that the skipped positions were digits too.
            let mut consecutive_digits = digit_mask;
            let mut offset = 1;
            while offset < cap {
                consecutive_digits &= digit_mask << offset;
                offset += 1;
            }
            while markers != 0 {
                markers = (markers << cap) & consecutive_digits;
                groups |= markers;
            }
        } else {
            while markers != 0 {
                let mut next_marker = markers;
                for _ in 0..cap {
                    next_marker = advance_char(next_marker, cont_mask) & digit_mask & lead_mask;
                }
                if next_marker == 0 {
                    break;
                }
                groups |= next_marker;
                markers = next_marker;
            }
        }
        groups
    }

    /// Carry the run into the next block. `next_is_digit` is that block's first byte.
    // Every one of these is a live bitstream register at the call site; bundling them into a
    // struct would only put an indirection between the driver and the carry it just computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        cap: usize,
        group_starts: u64,
        digit_mask: u64,
        lead_mask: u64,
        valid_mask: u64,
        block_len: usize,
        next_is_digit: bool,
    ) {
        if !next_is_digit || cap <= 1 || cap >= 64 {
            *self = Self::Idle;
            return;
        }
        let trailing_digits = trail_run(digit_mask, valid_mask, block_len);
        if trailing_digits == 0 {
            *self = Self::Idle;
        } else {
            let prev_consumed = match *self {
                Self::Idle => 0,
                Self::Open { consumed } => consumed,
            };
            *self = Self::Open {
                consumed: digits_since(
                    group_starts,
                    trailing_digits,
                    digit_mask,
                    lead_mask,
                    prev_consumed,
                    cap,
                ),
            };
        }
    }
}

/// Cross-block state machine for `\s*[\r\n]+` versus `\s+(?!\S)` — the one backward-in-time rule
/// these grammars have. `\s*[\r\n]+` runs through a whitespace run's LAST newline, so a token opens
/// right after it — but a newline arriving in a LATER block moves which newline is last, retracting
/// the pending start already written into `starts`.
#[derive(Clone, Copy, Default)]
pub(crate) enum TrailingNewline {
    #[default]
    None,
    PendingRetract {
        pos: usize,
    },
}

impl TrailingNewline {
    /// Top of a block: if a newline arrives inside the whitespace run that was open at the edge,
    /// retract the previously committed post-newline start.
    pub(crate) fn retract(
        &mut self,
        starts: &mut [u64],
        prev_ended_ws: bool,
        whitespace: u64,
        newline: u64,
        valid_mask: u64,
    ) {
        if let Self::PendingRetract { pos } = *self
            && prev_ended_ws
            && whitespace & 1 != 0
            && newline & lead_run(whitespace, valid_mask) != 0
        {
            starts[pos / 64] &= !(1u64 << (pos % 64));
            *self = Self::None;
        }
    }

    /// Bottom of a block: record the post-newline start a later newline could still retract.
    /// `absorbed` is what a punct run's `[\r\n]*` tail already claimed — absorption cuts the
    /// whitespace run, so a later newline cannot reach back past it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        block_start: usize,
        after_nl: u64,
        whitespace: u64,
        valid_mask: u64,
        block_len: usize,
        absorbed: u64,
        next_starts_ws: bool,
        prev_ended_ws: bool,
    ) {
        if !next_starts_ws {
            *self = Self::None;
            return;
        }
        let trailing_ws = trail_run(whitespace, valid_mask, block_len);
        if trailing_ws == 0 {
            *self = Self::None;
            return;
        }
        let retractable_starts = after_nl & trailing_ws & !absorbed;
        if retractable_starts != 0 {
            *self = Self::PendingRetract {
                pos: last_pos(block_start, retractable_starts),
            };
        } else if !(trailing_ws & 1 != 0 && prev_ended_ws) {
            *self = Self::None; // a fresh run with no newline yet — nothing left to retract
        }
    }
}

/// Byte length of the contraction at `pos` (2 or 3), or 0. `case_insensitive` picks
/// cl100k/o200k's `(?i:)` form over GPT-2's case-sensitive one.
#[inline]
pub(crate) fn contr_len(text: &[u8], pos: usize, case_insensitive: bool) -> usize {
    // Unicode case folding also maps long s (U+017F) to s.
    if case_insensitive && text.get(pos..pos + 3) == Some(b"'\xC5\xBF".as_slice()) {
        return 3;
    }
    let text_len = text.len();
    if pos + 1 >= text_len || text[pos] != b'\'' || text[pos + 1] >= 0x80 {
        return 0;
    }
    let second = if case_insensitive {
        text[pos + 1] | 0x20
    } else {
        text[pos + 1]
    };
    match second {
        b's' | b't' | b'm' | b'd' => 2,
        b'r' | b'v' | b'l' if pos + 2 < text_len && text[pos + 2] < 0x80 => {
            let third = if case_insensitive {
                text[pos + 2] | 0x20
            } else {
                text[pos + 2]
            };
            let is_three_byte = (matches!(second, b'r' | b'v') && third == b'e')
                || (second == b'l' && third == b'l');
            usize::from(is_three_byte) * 3
        }
        _ => 0,
    }
}
