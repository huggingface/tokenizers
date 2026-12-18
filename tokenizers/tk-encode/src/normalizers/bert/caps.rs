//! Lowercasing the Greek and Cyrillic capitals of bulk text in place

use super::predicates;

/// Lowercases in `pushed` the capitals of [`predicates::CAPS_2BYTE`] in `bulk`, of which `pushed`
/// is a copy with only ASCII bytes changed
pub(super) fn lowercase_caps(bulk: &[u8], pushed: &mut [u8]) {
    let len = bulk.len();
    if len < 17 {
        for i in 1..len {
            if predicates::is_cap_in_bulk(bulk[i - 1], bulk[i]) {
                pushed[i - 1] |= (bulk[i] >> 5) & 1;
                pushed[i] ^= 0x20;
            }
        }
        return;
    }
    // The loop only asks whether a chunk has a capital. Lowercasing it inside the loop made LLVM
    // split the test into 8- and 4-byte pieces, about 4x slower.
    let mut start = 0;
    while start + 17 <= len {
        lowercase_caps_from(bulk, pushed, start, 0);
        start += 16;
    }
    // The last chunk overlaps the one before, whose lanes it skips.
    if start + 1 < len {
        lowercase_caps_from(bulk, pushed, len - 17, start - (len - 17));
    }
}

#[inline(always)]
fn lowercase_caps_from(bulk: &[u8], pushed: &mut [u8], start: usize, from: usize) {
    let window: &[u8; 17] = bulk[start..start + 17].try_into().unwrap();
    let (cur, next) = (&window[..16], &window[1..]);
    let has_cap = cur
        .iter()
        .zip(next)
        .enumerate()
        .fold(false, |any, (i, (&b, &next))| {
            any | ((i >= from) & predicates::is_cap_in_bulk(b, next))
        });
    if has_cap {
        let chunk = (&mut pushed[start..start + 17]).try_into().unwrap();
        lowercase_caps_in_chunk(window, chunk, from);
    }
}

/// A capital's lead byte gains bit 5 of its continuation byte, which flips (see
/// [`predicates::CAPS_2BYTE`]).
#[inline(never)]
fn lowercase_caps_in_chunk(window: &[u8; 17], chunk: &mut [u8; 17], from: usize) {
    let caps: [bool; 16] =
        std::array::from_fn(|i| (i >= from) & predicates::is_cap_in_bulk(window[i], window[i + 1]));
    chunk[0] |= u8::from(caps[0]) & (window[1] >> 5) & 1;
    for i in 1..16 {
        let carry = u8::from(caps[i]) & (window[i + 1] >> 5) & 1;
        chunk[i] = (chunk[i] | carry) ^ (u8::from(caps[i - 1]) << 5);
    }
    chunk[16] ^= u8::from(caps[15]) << 5;
}
