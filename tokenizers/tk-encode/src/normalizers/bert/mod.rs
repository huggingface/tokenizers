use std::borrow::Cow;

use crate::{pipeline, tokenizer::Result};

use icu_normalizer::DecomposingNormalizerBorrowed;

use caps::lowercase_caps;
use cjk::leading_cjk_len;
use latin::push_latin;
use scan::leading_other_len;

mod caps;
mod cjk;
mod latin;
mod predicates;
mod scan;
#[cfg(test)]
mod tests;

/// All four fields are required -- including `strip_accents`, which is an `Option<bool>` but has no
/// `#[serde(default)]`, so a config has to spell it, if only as `null`. That is not an oversight to
/// tidy: `null` and *absent* would mean the same thing to the type (`None`, meaning "follow
/// `lowercase`"), but they do not mean the same thing to serde, and `tk-serialize`'s slim reader
/// rejects the absent case with a message of its own.
///
/// `#[serde(tag = "type")]` on a struct of this name writes `"type":"BertNormalizer"`, which is what
/// every real config on disk says -- while `NormalizerWrapper`'s `EnumType` spells the variant
/// `Bert`. Both spellings load, and only because a bare `tag` attribute *ignores* the tag's value on
/// the way in. `bert_loads_under_both_tag_spellings` is the test that stops a tidy-up from giving
/// this a required tag and quietly breaking one of them.
#[derive(Copy, Clone, Debug)]
#[non_exhaustive]
pub struct BertNormalizer {
    /// Whether to do the bert basic cleaning:
    ///   1. Remove any control characters
    ///   2. Replace all sorts of whitespace by the classic one ` `
    pub clean_text: bool,
    /// Whether to put spaces around chinese characters so they get split
    pub handle_chinese_chars: bool,
    /// Whether to strip accents
    pub strip_accents: Option<bool>,
    /// Whether to lowercase the input
    pub lowercase: bool,
}

impl Default for BertNormalizer {
    fn default() -> Self {
        Self {
            clean_text: true,
            handle_chinese_chars: true,
            strip_accents: None,
            lowercase: true,
        }
    }
}

impl pipeline::Normalize for BertNormalizer {
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let unchanged_len = self.leading_unchanged_len(input.as_bytes());
        let (unchanged, mut rest) = input.split_at(unchanged_len);
        // The kept chars are NFD starters, so what follows them can be normalized on its own.
        if rest.is_empty() || self.is_unchanged(rest) {
            return Ok(Cow::Borrowed(input));
        }

        let mut out = String::with_capacity(input.len());
        out.push_str(unchanged);
        let latin_map = self.latin_map();
        while !rest.is_empty() {
            let (bulk_len, may_have_cap) = self.leading_bulk_len(rest.as_bytes());
            let (bulk, after_bulk) = rest.split_at(bulk_len);
            self.push_bulk(bulk, may_have_cap, &mut out);
            rest = after_bulk;
            let latin_len = push_latin(rest.as_bytes(), latin_map, &mut out);
            if latin_len > 0 {
                rest = &rest[latin_len..];
                continue;
            }
            rest = self.push_cleaned(rest, &mut out);
            let (cjk, after_cjk) = rest.split_at(leading_cjk_len(rest.as_bytes()));
            if !cjk.is_empty() {
                self.push_cjk(cjk, &mut out);
            }
            rest = after_cjk;
            let other_len = leading_other_len::<true>(rest.as_bytes(), |b| self.is_bulk_ascii(b));
            let (other, after_other) = rest.split_at(other_len);
            if !other.is_empty() {
                self.push_char_by_char(other, &mut out);
            }
            rest = after_other;
        }
        Ok(Cow::Owned(out))
    }
}

impl BertNormalizer {
    pub fn new(
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: Option<bool>,
        lowercase: bool,
    ) -> Self {
        Self {
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
        }
    }

    fn strips_accents(&self) -> bool {
        self.strip_accents.unwrap_or(self.lowercase)
    }

    fn is_unchanged(&self, text: &str) -> bool {
        if text.chars().any(|c| self.changes(c)) {
            return false;
        }
        !self.strips_accents() || DecomposingNormalizerBorrowed::new_nfd().is_normalized(text)
    }

    /// Whether normalizing changes `c` when it stands alone
    fn changes(&self, c: char) -> bool {
        if c.is_ascii() {
            return !self.is_unchanged_ascii(c as u8);
        }
        (self.clean_text && (predicates::clean_text_removes(c) || clean_text_map(c) != c))
            || (self.handle_chinese_chars && predicates::is_chinese_char(c))
            || (self.strips_accents() && predicates::is_mark_nonspacing(c))
            || (self.lowercase && predicates::lowercase_changes(c))
    }

    // The byte tests use `&`, not `&&`. LLVM removes the branches of either, but `&&` leaves a
    // `select` per test that later passes reshape lane by lane, and the SLP vectorizer then
    // splits `leading_kept_len`'s 16-byte chunk into scalar, 8- and 4-wide pieces: about 3x slower.

    fn is_unchanged_ascii(&self, b: u8) -> bool {
        let lowercased = self.lowercase & b.is_ascii_uppercase();
        let cleaned = self.clean_text & b.is_ascii_control();
        b.is_ascii() & !lowercased & !cleaned
    }

    /// ASCII but the controls clean-text removes: NFD starters, so the text between them can be
    /// normalized piece by piece.
    fn is_bulk_ascii(&self, b: u8) -> bool {
        let kept_control = (b == b'\t') | (b == b'\n') | (b == b'\r');
        let removed_control = self.clean_text & b.is_ascii_control() & !kept_control;
        b.is_ascii() & !removed_control
    }

    /// Maps ASCII and leaves every byte from `0x80` as it is.
    fn normalize_ascii_byte(&self, b: u8) -> u8 {
        let b = if self.lowercase {
            b.to_ascii_lowercase()
        } else {
            b
        };
        if self.clean_text && b < b' ' { b' ' } else { b }
    }

    /// Pushes bulk ASCII mapped byte by byte, kept 2-byte chars as they are, and the capitals of
    /// [`predicates::CAPS_2BYTE`] lowercased in place. `may_have_cap` is false when there are none.
    fn push_bulk(&self, bulk: &str, may_have_cap: bool, out: &mut String) {
        let start = out.len();
        out.push_str(bulk);
        // SAFETY: ASCII bytes are mapped to ASCII bytes, the capitals to the 2 bytes of their
        // lowercase, and the others are left as they are, so `out` stays valid UTF-8.
        let pushed = unsafe { &mut out.as_mut_vec()[start..] };
        for b in pushed.iter_mut() {
            *b = self.normalize_ascii_byte(*b);
        }
        if self.lowercase & may_have_cap {
            lowercase_caps(bulk.as_bytes(), pushed);
        }
    }

    /// With clean-text on, pushes the leading chars of `text` that it removes or turns into `' '`
    /// (stray controls, soft hyphens, format chars, NBSPs...), and returns the rest.
    ///
    /// Only call it where the pushed text ends in a starter: removing a char there cannot make two
    /// non-starters adjacent that NFD would then reorder, and `' '` is a starter.
    fn push_cleaned<'t>(&self, text: &'t str, out: &mut String) -> &'t str {
        if !self.clean_text {
            return text;
        }
        let mut rest = text;
        // The lead byte test spares decoding letters, the common case.
        while let Some(&lead) = rest.as_bytes().first()
            && predicates::may_start_cleaned(lead)
        {
            let c = rest.chars().next().unwrap();
            match self.clean(c) {
                None => {}
                Some(' ') => out.push(' '),
                Some(_) => break,
            }
            rest = &rest[c.len_utf8()..];
        }
        rest
    }

    fn push_char_by_char(&self, text: &str, out: &mut String) {
        let cleaned = text.chars().filter_map(|c| self.clean(c));
        let padded = cleaned.flat_map(|c| self.pad_chinese(c));
        if self.strips_accents() {
            let nfd = DecomposingNormalizerBorrowed::new_nfd();
            for c in nfd.normalize_iter(padded) {
                if !predicates::is_mark_nonspacing(c) {
                    self.push_lowercased(c, out);
                }
            }
        } else {
            for c in padded {
                self.push_lowercased(c, out);
            }
        }
    }

    fn clean(&self, c: char) -> Option<char> {
        if !self.clean_text {
            Some(c)
        } else if predicates::clean_text_removes(c) {
            None
        } else {
            Some(clean_text_map(c))
        }
    }

    fn pad_chinese(&self, c: char) -> impl Iterator<Item = char> {
        let space = (self.handle_chinese_chars && predicates::is_chinese_char(c)).then_some(' ');
        space.into_iter().chain([c]).chain(space)
    }

    fn push_lowercased(&self, c: char, out: &mut String) {
        if self.lowercase && predicates::lowercase_changes(c) {
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }
}

/// The whitespace folding BERT text cleaning applies to kept characters
fn clean_text_map(c: char) -> char {
    if predicates::is_whitespace(c) { ' ' } else { c }
}
