//! Explicit `Copy` cross-block state machines and shared grammar helpers.

use crate::bitops::{adv, last_pos, lead_run, trail_run};

/// `\p{N}{1,cap}` across a block edge: how many digits of the current group the run has consumed by
/// the time it leaves this block. `groups` are this block's group starts, `tn` its trailing digit
/// run. Identical in cl100k and the o200k family, so it lives here.
#[inline]
fn digits_since(groups: u64, tn: u64, n: u64, lead: u64, since: u32, cap: usize) -> u32 {
    let g = groups & tn;
    let counted = if g == 0 {
        since + (n & lead & tn).count_ones()
    } else {
        (n & lead & tn & !((1u64 << (63 - g.leading_zeros())) - 1)).count_ones()
    };
    if cap == 0 || cap >= 64 {
        counted
    } else {
        counted % cap as u32
    }
}

/// `\p{N}{1,cap}` — a group boundary every `cap` chars from the run start. The one non-local rule
/// in every tiktoken-family grammar, so it lives here rather than three times over.
///
/// `cap == 0` or `>= 64` means an unbounded `\p{N}+`: the run is one token and there is nothing to
/// do (and the shifts below would be UB). `dig_since` resumes a run that crossed the block edge —
/// re-masking with `n` at every hop matters, because the carry only says the byte *at* the edge was
/// a digit, not that the run survived it.
#[inline]
fn digit_groups(
    cap: usize,
    n: u64,
    lead: u64,
    cont: u64,
    prev_is_digit: bool,
    dig_run: bool,
    dig_since: u32,
) -> u64 {
    if n == 0 {
        return 0;
    }
    if cap == 1 {
        return n & lead;
    }
    let mut m = n & lead & !((n << 1) | u64::from(prev_is_digit));
    if cap == 0 || cap >= 64 {
        return m; // an unbounded `\p{N}+`: the run is one token
    }
    let capu = cap as u32;
    if dig_run && prev_is_digit {
        let mut s = lead & lead.wrapping_neg() & n; // first lead of the block
        for _ in 0..((capu - dig_since % capu) % capu) {
            s = adv(s, cont) & n & lead;
        }
        m |= s;
    }
    let mut groups = m;
    if n & cont == 0 {
        // Fast path: every digit here is single-byte, so "CAP chars on" is a plain shift against a
        // mask asking that the skipped positions were digits too — what the `adv` chain checks.
        let mut nk = n;
        let mut k = 1;
        while k < cap {
            nk &= n << k;
            k += 1;
        }
        while m != 0 {
            m = (m << cap) & nk;
            groups |= m;
        }
    } else {
        while m != 0 {
            let mut e = m;
            for _ in 0..cap {
                e = adv(e, cont) & n & lead;
            }
            if e == 0 {
                break;
            }
            groups |= e;
            m = e;
        }
    }
    groups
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
    pub(crate) fn starts(
        self,
        cap: usize,
        n: u64,
        lead: u64,
        cont: u64,
        prev_is_digit: bool,
    ) -> u64 {
        let (open, consumed) = match self {
            Self::Idle => (false, 0),
            Self::Open { consumed } => (true, consumed),
        };
        digit_groups(cap, n, lead, cont, prev_is_digit, open, consumed)
    }

    /// Carry the run into the next block. `next_is_digit` is that block's first byte.
    // Every one of these is a live bitstream register at the call site; bundling them into a
    // struct would only put an indirection between the driver and the carry it just computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit(
        &mut self,
        cap: usize,
        groups: u64,
        n: u64,
        lead: u64,
        valid: u64,
        len: usize,
        next_is_digit: bool,
    ) {
        if !next_is_digit || cap <= 1 || cap >= 64 {
            *self = Self::Idle;
            return;
        }
        let tn = trail_run(n, valid, len);
        if tn == 0 {
            *self = Self::Idle;
        } else {
            let prev_consumed = match *self {
                Self::Idle => 0,
                Self::Open { consumed } => consumed,
            };
            *self = Self::Open {
                consumed: digits_since(groups, tn, n, lead, prev_consumed, cap),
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
        prev_ws: bool,
        ws: u64,
        nl: u64,
        valid: u64,
    ) {
        if let Self::PendingRetract { pos } = *self
            && prev_ws
            && ws & 1 != 0
            && nl & lead_run(ws, valid) != 0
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
        base: usize,
        after_nl: u64,
        ws: u64,
        valid: u64,
        len: usize,
        absorbed: u64,
        ws_next: bool,
        prev_ws: bool,
    ) {
        if !ws_next {
            *self = Self::None;
            return;
        }
        let tws = trail_run(ws, valid, len);
        if tws == 0 {
            *self = Self::None;
            return;
        }
        let a = after_nl & tws & !absorbed;
        if a != 0 {
            *self = Self::PendingRetract {
                pos: last_pos(base, a),
            };
        } else if !(tws & 1 != 0 && prev_ws) {
            *self = Self::None; // a fresh run with no newline yet — nothing left to retract
        }
    }
}

/// Byte length of the contraction at `i` (2 or 3), or 0. `ci` picks cl100k/o200k's `(?i:)` form
/// over GPT-2's case-sensitive one.
#[inline]
pub(crate) fn contr_len(text: &[u8], i: usize, ci: bool) -> usize {
    // Unicode case folding also maps long s (U+017F) to s.
    if ci && text.get(i..i + 3) == Some(b"'\xC5\xBF".as_slice()) {
        return 3;
    }
    let n = text.len();
    if i + 1 >= n || text[i] != b'\'' || text[i + 1] >= 0x80 {
        return 0;
    }
    let c1 = if ci { text[i + 1] | 0x20 } else { text[i + 1] };
    match c1 {
        b's' | b't' | b'm' | b'd' => 2,
        b'r' | b'v' | b'l' if i + 2 < n && text[i + 2] < 0x80 => {
            let c2 = if ci { text[i + 2] | 0x20 } else { text[i + 2] };
            usize::from((matches!(c1, b'r' | b'v') && c2 == b'e') || (c1 == b'l' && c2 == b'l')) * 3
        }
        _ => 0,
    }
}
