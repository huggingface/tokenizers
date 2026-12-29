//! Bit-parallel 64-bit mask primitives shared by every bitstream grammar.

/// Extract bit 63 (the carry-out bit of a full 64-byte block).
#[inline(always)]
pub(crate) const fn bit63(mask: u64) -> bool {
    mask >> 63 != 0
}

/// Shift `mask` one position later, carrying in `prev_bit` from bit 63 of the previous block.
#[inline(always)]
pub(crate) const fn shl1(mask: u64, prev_bit: bool) -> u64 {
    (mask << 1) | (prev_bit as u64)
}

/// Shift `mask` one position earlier, carrying in `next_bit` from bit 0 of the next block.
#[inline(always)]
pub(crate) const fn shr1(mask: u64, next_bit: bool) -> u64 {
    (mask >> 1) | ((next_bit as u64) << 63)
}

/// `ScanThru`: move every marker in `markers` forward past the run of `run_mask` it sits in,
/// landing on the first position not in `run_mask`.
///
/// Why `markers.wrapping_add(run_mask) & !run_mask` in `u128`: binary addition propagates a carry
/// bit across every contiguous run of `1`s in `run_mask` in a single hardware `add`, stopping at
/// the first `0` bit; `& !run_mask` isolates those landing bits. Doing the add in `u128` places a
/// run reaching bit 63 onto bit 64 instead of overflowing, so `end >> 64` is the exact block
/// carry-out and `end - markers` is still the exact in-block span.
#[inline]
pub(crate) const fn scanthru(markers: u128, run_mask: u128) -> u128 {
    markers.wrapping_add(run_mask) & !run_mask
}

/// Advance `markers` by ONE CHAR: shift one byte, then scan through the continuation bytes.
/// Markers that leave the block are dropped — their state is reconstructed from the scalar carry.
#[inline]
pub(crate) const fn advance_char(markers: u64, cont_mask: u64) -> u64 {
    scanthru((markers as u128) << 1, cont_mask as u128) as u64
}

/// Move each bit back to the lead byte of its char. Rules that look at the *next* char are stated
/// at a char's last byte; token starts must sit on leads. ≤3 steps (UTF-8 chars are ≤4 bytes).
/// Returns `(in_block, prev_block_patch)` — a char straddling the block boundary lands its lead
/// in the word we already wrote.
#[inline]
pub(crate) fn to_lead(mask: u64, cont_mask: u64, prev_cont_mask: u64) -> (u64, u64) {
    if mask & cont_mask == 0 {
        return (mask, 0);
    }
    let combined_cont = ((cont_mask as u128) << 64) | prev_cont_mask as u128;
    let mut shifted = (mask as u128) << 64;
    for _ in 0..3 {
        let still_cont = shifted & combined_cont;
        if still_cont == 0 {
            break;
        }
        shifted = (shifted & !combined_cont) | (still_cont >> 1);
    }
    ((shifted >> 64) as u64, shifted as u64)
}

/// The span from each marker of `markers` forward to the END of the run of `run_mask` it sits in,
/// landing EXCLUDED.
///
/// This is the closure operator (Parabix `MatchStar` without the landing bit). Reversed, "forward
/// to the end of the run" reads as "is there a marker at or after me, still inside this run?" —
/// that is [`later_in_run`].
#[inline]
pub(crate) fn fill_to_last(markers: u64, run_mask: u64) -> u64 {
    if markers == 0 {
        return 0;
    }
    let (markers128, run128) = (markers as u128, run_mask as u128);
    (scanthru(markers128, run128).wrapping_sub(markers128) | markers128) as u64
}

/// **Backward.** For every position, is there a marker of `markers` at or after it, inside the
/// same run of `run_mask`? [`fill_to_last`] spans forward from a marker, so reversed it answers
/// exactly this.
#[inline]
pub(crate) fn later_in_run(markers: u64, run_mask: u64) -> u64 {
    if markers == 0 {
        return 0;
    }
    fill_to_last(markers.reverse_bits(), run_mask.reverse_bits()).reverse_bits()
}

/// `\s*[\r\n]+` runs through a whitespace run's LAST newline, so a token opens right after a
/// newline unless another newline still follows inside the same whitespace run.
#[inline]
pub(crate) fn after_last_nl(
    prev_newline: u64,
    newline: u64,
    whitespace: u64,
    lead_mask: u64,
) -> u64 {
    let candidates = prev_newline & whitespace & lead_mask;
    if candidates != 0 {
        candidates & !later_in_run(newline, whitespace)
    } else {
        0
    }
}

/// Absolute position of the highest set bit of `mask`, for a block starting at `block_start`
/// (`mask != 0`).
#[inline]
pub(crate) fn last_pos(block_start: usize, mask: u64) -> usize {
    block_start + 63 - mask.leading_zeros() as usize
}

/// Run of `mask` that starts at bit 0.
#[inline]
pub(crate) fn lead_run(mask: u64, valid_mask: u64) -> u64 {
    let zeros = !mask & valid_mask;
    if zeros == 0 {
        valid_mask
    } else {
        (zeros & zeros.wrapping_neg()) - 1
    }
}

/// Run of `mask` that ends at bit `block_len - 1` (0 if that bit is clear).
#[inline]
pub(crate) fn trail_run(mask: u64, valid_mask: u64, block_len: usize) -> u64 {
    if mask & (1u64 << (block_len - 1)) == 0 {
        return 0;
    }
    let zeros = !mask & valid_mask;
    if zeros == 0 {
        valid_mask
    } else {
        valid_mask & !((1u64 << (64 - zeros.leading_zeros())) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::{fill_to_last, scanthru};

    /// Brute force: from every marker, walk forward while `run_mask` holds, marking what we cross.
    fn star_ref(markers: u64, run_mask: u64) -> u64 {
        let mut out = 0u64;
        for start in 0..64 {
            if markers >> start & 1 == 0 {
                continue;
            }
            out |= 1 << start;
            let mut pos = start;
            while pos < 63 && run_mask >> (pos + 1) & 1 != 0 {
                pos += 1;
                out |= 1 << pos;
            }
        }
        out
    }

    /// The smear shape the grammars use: step into the run, span to its end, add the marker back.
    #[test]
    fn fill_to_last_is_the_closure() {
        for &(markers, run_mask) in &[
            (0b0001u64, 0b1110u64),
            (0b0010, 0b1110),
            (0b0001, 0b0000),
            (1, !0u64 >> 1),
            (0x0000_0001_0000_0100, 0x0000_00FE_0000_FE00),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
        ] {
            let stepped = (markers << 1) & run_mask;
            let got = fill_to_last(stepped, run_mask) | markers;
            assert_eq!(
                got,
                star_ref(markers, run_mask),
                "markers={markers:#018x} run_mask={run_mask:#018x}"
            );
        }
    }

    /// The two operators against each other, so the distinction stays pinned.
    #[test]
    fn scanthru_lands_and_fill_to_last_spans() {
        let (markers, run_mask) = (0b0010u64, 0b1110u64);
        assert_eq!(
            scanthru(markers as u128, run_mask as u128) as u64,
            0b10000,
            "landing only"
        );
        assert_eq!(
            fill_to_last(markers, run_mask),
            0b01110,
            "span, landing excluded"
        );
    }
}
