//! The vector scans that split the input into runs

use super::predicates;

/// The number of leading bytes in ASCII that satisfies `ascii_kept` and in the chars of
/// [`predicates::KEPT_2BYTE`]
pub(super) fn leading_kept_len(bytes: &[u8], ascii_kept: impl Fn(u8) -> bool) -> usize {
    let mut len = 0;
    // Each chunk also reads the byte after it, to decode a 2-byte char in its last lane. A whole
    // chunk is tested without stopping early, so this compiles to vector compares.
    while len + 17 <= bytes.len() {
        let window: &[u8; 17] = bytes[len..len + 17].try_into().unwrap();
        let (cur, next) = (&window[..16], &window[1..]);
        let ascii = cur
            .iter()
            .enumerate()
            .fold(0u16, |m, (i, &b)| m | (u16::from(ascii_kept(b)) << i));
        if ascii != u16::MAX {
            // Latin text stops here, without the 2-byte test.
            let first = ascii.trailing_ones() as usize;
            if !predicates::may_be_in_kept_2byte(cur[first]) {
                return len + first;
            }
            // Only bytes, not the config's `ascii_kept`: with `is_unchanged_ascii` in it, LLVM
            // extracts the lanes of the vector above and runs this test lane by lane. And the
            // array is built apart from its mask: folding the test straight into the mask is
            // too big to unroll, and the loop vectorizer then takes 8 lanes on x86_64.
            let two_byte: [bool; 16] =
                std::array::from_fn(|i| predicates::in_kept_2byte(cur[i], next[i]));
            let kept = ascii | mask(&two_byte);
            if kept != u16::MAX {
                return len + kept.trailing_ones() as usize;
            }
        }
        len += 16;
    }
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    while len < bytes.len() && predicates::byte_kept(bytes[len], at(len + 1), &ascii_kept) {
        len += 1;
    }
    len
}

/// The number of leading bytes before the first char that starts a run `leading_kept_len` accepts:
/// an ASCII byte that satisfies `ascii_kept`, or the lead byte of a char of
/// [`predicates::KEPT_2BYTE`]
pub(super) fn leading_other_len(bytes: &[u8], ascii_kept: impl Fn(u8) -> bool) -> usize {
    let mut len = 0;
    while len + 17 <= bytes.len() {
        let window: &[u8; 17] = bytes[len..len + 17].try_into().unwrap();
        let (cur, next) = (&window[..16], &window[1..]);
        // A chunk with no byte that may start a run, such as CJK, is skipped on this alone.
        let may_start = |b: u8| ascii_kept(b) | predicates::may_start_kept_2byte(b);
        if cur.iter().fold(false, |any, &b| any | may_start(b)) {
            let candidates = cur
                .iter()
                .enumerate()
                .fold(0u16, |m, (i, &b)| m | (u16::from(may_start(b)) << i));
            // One scalar byte: keeping the ASCII lanes as a mask of their own splits the fold
            // above.
            let first = candidates.trailing_zeros() as usize;
            if ascii_kept(cur[first]) {
                return len + first;
            }
            let starts: [bool; 16] = std::array::from_fn(|i| {
                ascii_kept(cur[i]) | predicates::starts_kept_2byte(cur[i], next[i])
            });
            let starts = mask(&starts);
            if starts != 0 {
                return len + starts.trailing_zeros() as usize;
            }
        }
        len += 16;
    }
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    while len < bytes.len()
        && !(ascii_kept(bytes[len]) | predicates::starts_kept_2byte(bytes[len], at(len + 1)))
    {
        len += 1;
    }
    len
}

pub(super) fn mask(lanes: &[bool; 16]) -> u16 {
    lanes
        .iter()
        .enumerate()
        .fold(0u16, |m, (i, &l)| m | (u16::from(l) << i))
}
