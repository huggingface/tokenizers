//! Runs of CJK punctuation, kana and ideographs

use super::scan::mask;
use super::{BertNormalizer, predicates};

impl BertNormalizer {
    /// Pushes chars of [`predicates::CJK_3BYTE`]: the ideographs padded with spaces when handling
    /// chinese chars, the voiced kana without their voicing mark when stripping accents.
    pub(super) fn push_cjk(&self, cjk: &str, out: &mut String) {
        let pad = self.handle_chinese_chars;
        let strip = self.strips_accents();
        if !pad && !strip {
            out.push_str(cjk);
            return;
        }
        let bytes = cjk.as_bytes();
        let at = |i: usize| -> [u8; 3] { bytes[i..i + 3].try_into().unwrap() };
        let padded = |i: usize| pad & predicates::is_ideograph(at(i));
        let stripped = |i: usize| strip & predicates::is_voiced_kana(at(i));
        let mut i = 0;
        while i < bytes.len() {
            let start = i;
            while i < bytes.len() && !padded(i) & !stripped(i) {
                i += 3;
            }
            out.push_str(&cjk[start..i]);

            let start = i;
            while i < bytes.len() && padded(i) {
                i += 3;
            }
            push_padded(&cjk[start..i], out);

            while i < bytes.len() && stripped(i) {
                let c = cjk[i..].chars().next().unwrap();
                out.push(predicates::kana_base(c));
                i += 3;
            }
        }
    }
}

pub(super) fn leading_cjk_len(bytes: &[u8]) -> usize {
    if !bytes
        .first()
        .is_some_and(|&b| predicates::may_start_cjk_3byte(b))
    {
        return 0;
    }
    // A lone char, such as a quote in Latin text, skips the chunk test.
    let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
    let starts_at = |i: usize| predicates::starts_cjk_3byte([at(i), at(i + 1), at(i + 2)]);
    if !predicates::may_start_cjk_3byte(at(3)) {
        return if starts_at(0) { 3 } else { 0 };
    }
    let mut len = 0;
    while len + 18 <= bytes.len() {
        let window: &[u8; 18] = bytes[len..len + 18].try_into().unwrap();
        let kept: [bool; 16] = std::array::from_fn(|i| {
            predicates::in_cjk_3byte([window[i], window[i + 1], window[i + 2]])
        });
        let kept = mask(&kept);
        if kept != u16::MAX {
            return len + kept.trailing_ones() as usize;
        }
        len += 16;
    }
    // The last chunk may end inside a char.
    while at(len) & 0xC0 == 0x80 {
        len += 1;
    }
    while starts_at(len) {
        len += 3;
    }
    len
}

/// Pushes 3-byte `ideographs` with a space on either side of each. (A stride-5 copy into a buffer
/// of spaces is no faster: it does not vectorize.)
fn push_padded(ideographs: &str, out: &mut String) {
    out.reserve(ideographs.len() / 3 * 5);
    for i in (0..ideographs.len()).step_by(3) {
        out.push(' ');
        out.push_str(&ideographs[i..i + 3]);
        out.push(' ');
    }
}
