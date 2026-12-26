//! The vector scans that split the input into runs

use super::{BertNormalizer, predicates};

impl BertNormalizer {
    /// The number of leading bytes that normalization leaves as they are. Compiled once per
    /// `(lowercase, clean_text)`: with the flags constant, the loop for unchanged ASCII is small
    /// enough that its speed no longer depends on where it is placed (on x86_64 the flag-testing
    /// loop is front-end bound).
    #[inline(never)]
    pub(super) fn leading_unchanged_len(&self, bytes: &[u8]) -> usize {
        fn scan<const LOWERCASE: bool, const CLEAN_TEXT: bool>(bytes: &[u8]) -> usize {
            let n = BertNormalizer::new(CLEAN_TEXT, false, None, LOWERCASE);
            leading_kept_len::<false>(bytes, |b| n.is_unchanged_ascii(b)).0
        }
        match (self.lowercase, self.clean_text) {
            (false, false) => scan::<false, false>(bytes),
            (false, true) => scan::<false, true>(bytes),
            (true, false) => scan::<true, false>(bytes),
            (true, true) => scan::<true, true>(bytes),
        }
    }

    /// The number of leading bytes of bulk text, and whether they may hold a capital. Compiled
    /// once per `clean_text`, as [`Self::leading_unchanged_len`].
    pub(super) fn leading_bulk_len(&self, bytes: &[u8]) -> (usize, bool) {
        fn scan<const CLEAN_TEXT: bool>(bytes: &[u8]) -> (usize, bool) {
            let n = BertNormalizer::new(CLEAN_TEXT, false, None, false);
            leading_kept_len::<true>(bytes, |b| n.is_bulk_ascii(b))
        }
        if self.clean_text {
            scan::<true>(bytes)
        } else {
            scan::<false>(bytes)
        }
    }
}

/// The number of leading bytes in ASCII that satisfies `ascii_kept` and in the chars of
/// [`predicates::KEPT_2BYTE`] (with `CAPS`, also [`predicates::CAPS_2BYTE`]), and with `CAPS`,
/// whether they may hold a capital.
pub(super) fn leading_kept_len<const CAPS: bool>(
    bytes: &[u8],
    ascii_kept: impl Fn(u8) -> bool,
) -> (usize, bool) {
    let mut len = 0;
    // Asked only of chunks that take the 2-byte test, so ASCII text pays nothing for it, and
    // Arabic or Hebrew text skips `lowercase_caps`. (A vector of per-lane minimums instead costs
    // ASCII text 30% more instructions: the accumulator spills around the ASCII loop.)
    let mut may_have_cap = false;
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
                return (len + first, may_have_cap);
            }
            // Only bytes, not the config's `ascii_kept`: with `is_unchanged_ascii` in it, LLVM
            // extracts the lanes of the vector above and runs this test lane by lane. And the
            // array is built apart from its mask: folding the test straight into the mask is
            // too big to unroll, and the loop vectorizer then takes 8 lanes on x86_64.
            let two_byte: [bool; 16] =
                std::array::from_fn(|i| predicates::in_kept_2byte::<CAPS>(cur[i], next[i]));
            if CAPS {
                may_have_cap |= cur
                    .iter()
                    .fold(false, |any, &b| any | predicates::may_be_cap_lead(b));
            }
            let kept = ascii | mask(&two_byte);
            if kept != u16::MAX {
                return (len + kept.trailing_ones() as usize, may_have_cap);
            }
        }
        len += 16;
    }
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    while len < bytes.len() && predicates::byte_kept::<CAPS>(bytes[len], at(len + 1), &ascii_kept) {
        may_have_cap |= CAPS & predicates::may_be_cap_lead(bytes[len]);
        len += 1;
    }
    (len, may_have_cap)
}

/// The number of leading bytes before the first char that starts a run with a fast path: kept
/// ASCII, a kept 2-byte char, a Latin letter or a CJK char
pub(super) fn leading_other_len<const CAPS: bool>(
    bytes: &[u8],
    ascii_kept: impl Fn(u8) -> bool,
) -> usize {
    // Most calls, in Latin text after a quote such as `’`, settle on one byte.
    if bytes
        .first()
        .is_some_and(|&b| starts_run_outright(b, &ascii_kept))
    {
        return 0;
    }
    let mut len = 0;
    while len + 18 <= bytes.len() {
        let window: &[u8; 18] = bytes[len..len + 18].try_into().unwrap();
        let (cur, next, next2) = (&window[..16], &window[1..17], &window[2..]);
        // A chunk with no byte that may start a run, such as Korean, is skipped on this alone.
        let may_start = |b: u8| {
            starts_run_outright(b, &ascii_kept)
                | predicates::may_start_kept_2byte(b)
                | predicates::may_start_cjk_3byte(b)
        };
        if cur.iter().fold(false, |any, &b| any | may_start(b)) {
            let candidates = cur
                .iter()
                .enumerate()
                .fold(0u16, |m, (i, &b)| m | (u16::from(may_start(b)) << i));
            // One scalar byte: keeping these lanes as a mask of their own splits the fold above.
            let first = candidates.trailing_zeros() as usize;
            if starts_run_outright(cur[first], &ascii_kept) {
                return len + first;
            }
            let starts: [bool; 16] = std::array::from_fn(|i| {
                starts_run_outright(cur[i], &ascii_kept)
                    | predicates::starts_kept_2byte::<CAPS>(cur[i], next[i])
            });
            let mut starts = mask(&starts);
            // The 3-byte test decodes code points in 16-bit lanes: only for chunks that have a
            // lead byte it may pass.
            if cur
                .iter()
                .fold(false, |any, &b| any | predicates::may_start_cjk_3byte(b))
            {
                let cjk: [bool; 16] = std::array::from_fn(|i| {
                    predicates::starts_cjk_3byte([cur[i], next[i], next2[i]])
                });
                starts |= mask(&cjk);
            }
            if starts != 0 {
                return len + starts.trailing_zeros() as usize;
            }
        }
        len += 16;
    }
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    while len < bytes.len()
        && !starts_run::<CAPS>([bytes[len], at(len + 1), at(len + 2)], &ascii_kept)
    {
        len += 1;
    }
    len
}

fn starts_run<const CAPS: bool>(bytes: [u8; 3], ascii_kept: &impl Fn(u8) -> bool) -> bool {
    starts_run_outright(bytes[0], ascii_kept)
        | predicates::starts_kept_2byte::<CAPS>(bytes[0], bytes[1])
        | predicates::starts_cjk_3byte(bytes)
}

fn starts_run_outright(b: u8, ascii_kept: &impl Fn(u8) -> bool) -> bool {
    ascii_kept(b) | predicates::starts_latin(b)
}

pub(super) fn mask(lanes: &[bool; 16]) -> u16 {
    lanes
        .iter()
        .enumerate()
        .fold(0u16, |m, (i, &l)| m | (u16::from(l) << i))
}
