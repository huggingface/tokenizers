use std::borrow::Cow;
use std::sync::OnceLock;

use crate::{pipeline, tokenizer::Result};

use super::utils::lowercases_to_self;

use unicode_categories::UnicodeCategories;
#[cfg(test)]
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::{canonical_combining_class, decompose_canonical};
use unicode_normalization::{IsNormalized, is_nfd_quick};

/// Checks whether a character is whitespace
fn is_whitespace(c: char) -> bool {
    // These are technically control characters but we count them as whitespace
    match c {
        '\t' | '\n' | '\r' => true,
        _ => c.is_whitespace(),
    }
}

/// Checks whether a character is a control character
fn is_control(c: char) -> bool {
    // These are technically control characters but we count them as whitespace
    match c {
        '\t' | '\n' | '\r' => false,
        // The definition of `is_control` here is quite large and contains also
        // Cc, Cf, Cn or Co
        // cf. https://unicode.org/reports/tr44/ (Table 12)
        _ => c.is_other(),
    }
}

/// Whether BERT text cleaning removes `c` entirely
#[inline]
fn clean_text_removes(c: char) -> bool {
    // The ASCII `Cc` characters are exactly `is_ascii_control`, so ASCII never reaches the
    // general-category table search in `is_control`.
    if c.is_ascii() {
        return c.is_ascii_control() && !matches!(c, '\t' | '\n' | '\r');
    }
    c == '\u{fffd}' || is_control(c)
}

/// The whitespace folding BERT text cleaning applies to kept characters
fn clean_text_map(c: char) -> char {
    if is_whitespace(c) { ' ' } else { c }
}

/// Checks whether a character is chinese
/// This defines a "chinese character" as anything in the CJK Unicode block:
///   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
///
/// Note that the CJK Unicode block is NOT all Japanese and Korean characters,
/// despite its name. The modern Korean Hangul alphabet is a different block,
/// as is Japanese Hiragana and Katakana. Those alphabets are used to write
/// space-separated words, so they are not treated specially and handled
/// like for all of the other languages.
fn is_chinese_char(c: char) -> bool {
    matches!(
        c as usize,
        0x4E00..=0x9FFF |
        0x3400..=0x4DBF |
        0x20000..=0x2A6DF |
        0x2A700..=0x2B73F |
        0x2B740..=0x2B81F |
        0x2B920..=0x2CEAF |
        0xF900..=0xFAFF |
        0x2F800..=0x2FA1F
    )
}

/// What every stage of [`BertNormalizer`] does to one non-ASCII BMP character, for any config:
/// the answers of `clean_text_removes`, `clean_text_map`, `is_chinese_char`,
/// `is_mark_nonspacing`, the NFD tables and `to_lowercase`, which are table searches each.
///
/// Text in one script keeps to a few blocks of code points, so the answers are kept per page of
/// [`CharInfo::PAGE`] code points, worked out the first time a character of the page is seen.
/// Pages are shared by every normalizer in the process: they depend on the character alone.
#[derive(Clone, Copy, Default)]
struct CharInfo {
    bits: u32,
    /// With [`Self::STRIPPED`]: the one character NFD and `strip_accents` leave, and what it
    /// lowercases to.
    stripped: char,
    stripped_lower: char,
}

impl CharInfo {
    const PAGE: usize = 64;
    /// The low 21 bits: what `to_lowercase` gives when that is one character, else 0 (no non-ASCII
    /// character lowercases to NUL).
    const LOWER: u32 = (1 << 21) - 1;
    const REMOVED: u32 = 1 << 21;
    const SPACE: u32 = 1 << 22;
    const CHINESE: u32 = 1 << 23;
    const NONSPACING: u32 = 1 << 24;
    /// NFD leaves the character as it is, and it is a starter (combining class 0).
    const STARTER_SELF: u32 = 1 << 25;
    /// NFD changes the character or holds it back: the complement of `STARTER_SELF`, so that every
    /// flag [`Self::changes`] tests is one that, when set, makes a stage change the character.
    const NFD_CHANGES: u32 = 1 << 26;
    /// Lowercasing changes the character.
    const LOWER_CHANGES: u32 = 1 << 27;
    /// NFD gives one starter, kept by `strip_accents` and lowercasing to one character, followed
    /// only by nonspacing marks, which `strip_accents` drops: `é`, `Ά`, `ü`. The starter is in
    /// [`Self::stripped`].
    const STRIPPED: u32 = 1 << 28;
    /// A precomposed Hangul syllable, which NFD splits into two or three conjoining jamo: all
    /// starters, none of which any other stage changes.
    const HANGUL: u32 = 1 << 29;

    /// `None` for ASCII and outside the BMP, which keep the uncached path.
    #[inline]
    fn of(c: char) -> Option<Self> {
        static PAGES: [OnceLock<Box<[CharInfo; CharInfo::PAGE]>>; 0x10000 / CharInfo::PAGE] =
            [const { OnceLock::new() }; 0x10000 / CharInfo::PAGE];
        let code = c as usize;
        if !(0x80..=0xFFFF).contains(&code) {
            return None;
        }
        let page = PAGES[code / Self::PAGE].get_or_init(|| {
            let first = code / Self::PAGE * Self::PAGE;
            Box::new(std::array::from_fn(|i| {
                // Surrogates are not characters: their slots are never read.
                char::from_u32((first + i) as u32).map_or(Self::default(), Self::compute)
            }))
        });
        Some(page[code % Self::PAGE])
    }

    fn compute(c: char) -> Self {
        let mut bits = 0;
        let mut lower = c.to_lowercase();
        if let (Some(l), None) = (lower.next(), lower.next()) {
            bits |= l as u32;
        }
        if c.to_lowercase().ne([c]) {
            bits |= Self::LOWER_CHANGES;
        }
        if clean_text_removes(c) {
            bits |= Self::REMOVED;
        }
        if clean_text_map(c) != c {
            bits |= Self::SPACE;
        }
        if is_chinese_char(c) {
            bits |= Self::CHINESE;
        }
        if c.is_mark_nonspacing() {
            bits |= Self::NONSPACING;
        }
        let mut decomposed = 0;
        let mut itself = true;
        // For `STRIPPED`: the starters NFD gives, the last of them, and whether every
        // non-starter is a nonspacing mark that comes after them.
        let mut starters = 0;
        let mut starter = c;
        let mut marks_only_after = true;
        let mut seen_mark = false;
        decompose_canonical(c, |d| {
            decomposed += 1;
            itself &= d == c;
            if canonical_combining_class(d) == 0 {
                starters += 1;
                starter = d;
                marks_only_after &= !seen_mark;
            } else {
                seen_mark = true;
                marks_only_after &= d.is_mark_nonspacing();
            }
        });
        let mut info = Self::default();
        if decomposed == 1 && itself && canonical_combining_class(c) == 0 {
            bits |= Self::STARTER_SELF;
        } else {
            bits |= Self::NFD_CHANGES;
            let mut lower = starter.to_lowercase();
            if let (1, true, false, Some(starter_lower), None) = (
                starters,
                marks_only_after,
                starter.is_mark_nonspacing(),
                lower.next(),
                lower.next(),
            ) {
                bits |= Self::STRIPPED;
                info.stripped = starter;
                info.stripped_lower = starter_lower;
            }
        }
        if ('\u{AC00}'..='\u{D7A3}').contains(&c) {
            bits |= Self::HANGUL;
        }
        info.bits = bits;
        info
    }

    /// The conjoining jamo NFD splits a Hangul syllable into (Unicode 3.12, "Conjoining Jamo
    /// Behavior"): a leading consonant, a vowel and, unless the syllable has none, a trailing
    /// consonant.
    #[inline]
    fn hangul_jamo(c: char) -> (char, char, Option<char>) {
        const S_BASE: u32 = 0xAC00;
        const L_BASE: u32 = 0x1100;
        const V_BASE: u32 = 0x1161;
        const T_BASE: u32 = 0x11A7;
        const T_COUNT: u32 = 28;
        const N_COUNT: u32 = 21 * T_COUNT;
        let s = c as u32 - S_BASE;
        // The bases plus in-range offsets are all jamo, never surrogates.
        let jamo = |code: u32| char::from_u32(code).unwrap_or('\u{FFFD}');
        let t = s % T_COUNT;
        (
            jamo(L_BASE + s / N_COUNT),
            jamo(V_BASE + s % N_COUNT / T_COUNT),
            (t != 0).then(|| jamo(T_BASE + t)),
        )
    }

    /// The flags under which `normalizer` changes a character: a character with none of them set
    /// comes out of every stage as it went in, so its bytes can be copied.
    fn changes(normalizer: &BertNormalizer, strip_accents: bool) -> u32 {
        let mut mask = 0;
        if normalizer.clean_text {
            mask |= Self::REMOVED | Self::SPACE;
        }
        if normalizer.handle_chinese_chars {
            mask |= Self::CHINESE;
        }
        if strip_accents {
            mask |= Self::NONSPACING | Self::NFD_CHANGES;
        }
        if normalizer.lowercase {
            mask |= Self::LOWER_CHANGES;
        }
        mask
    }

    /// For every two-byte character (U+0080..U+07FF: Latin-1 to Arabic and Syriac), whether no
    /// stage `changes` touches it, as a bitset over code points. Hebrew, Arabic, Greek and
    /// lowercase Cyrillic text is mostly made of these; reading one bit skips decoding the
    /// character and fetching its page.
    fn two_byte_kept(normalizer: &BertNormalizer, strip_accents: bool) -> &'static [u64; 32] {
        static KEPT: [OnceLock<[u64; 32]>; 16] = [const { OnceLock::new() }; 16];
        let config = normalizer.clean_text as usize
            | (normalizer.handle_chinese_chars as usize) << 1
            | (strip_accents as usize) << 2
            | (normalizer.lowercase as usize) << 3;
        KEPT[config].get_or_init(|| {
            let changes = Self::changes(normalizer, strip_accents);
            let mut kept = [0u64; 32];
            for code in 0x80..0x800u32 {
                let info = char::from_u32(code).and_then(Self::of);
                if info.is_some_and(|info| info.bits & changes == 0) {
                    kept[code as usize / 64] |= 1 << (code % 64);
                }
            }
            kept
        })
    }

    #[inline]
    fn has(self, flag: u32) -> bool {
        self.bits & flag != 0
    }

    #[inline]
    fn lower(self) -> Option<char> {
        char::from_u32(self.bits & Self::LOWER).filter(|&l| l != '\0')
    }
}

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

    fn is_noop(&self, input: &str, strip_accents: bool) -> bool {
        let changes = CharInfo::changes(self, strip_accents);
        let changes = |c: char| {
            // ASCII has no Chinese characters and no nonspacing marks, and lowercasing it is
            // `to_ascii_lowercase`: answer it without the Unicode table searches below.
            if c.is_ascii() {
                return (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
                    || (self.lowercase && c.is_ascii_uppercase());
            }
            if let Some(info) = CharInfo::of(c) {
                // NFD is left to the quick check below, as for the other characters.
                return info.bits & changes & !CharInfo::NFD_CHANGES != 0;
            }
            (self.clean_text && (clean_text_removes(c) || clean_text_map(c) != c))
                || (self.handle_chinese_chars && is_chinese_char(c))
                || (strip_accents && c.is_mark_nonspacing())
                || (self.lowercase && !lowercases_to_self(c))
        };
        // The per-character scan goes first: it stops at the first change, which for most text
        // that is not a no-op comes early (a capital letter, a Chinese character), while the NFD
        // quick check always walks the whole input.
        !input.chars().any(changes)
            && (!strip_accents || matches!(is_nfd_quick(input.chars()), IsNormalized::Yes))
    }
}

impl BertNormalizer {
    /// The last two stages on one character out of NFD: drop it if it is a nonspacing mark that
    /// `strip_accents` removes, lowercase it if `lowercase` says so.
    #[inline]
    fn emit(&self, strip_accents: bool, c: char, out: &mut String) {
        if strip_accents && c.is_mark_nonspacing() {
            return;
        }
        if self.lowercase {
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
    }

    /// Lets out the non-starters NFD held back, in canonical order: what a starter (or the end
    /// of the input) does before it is emitted itself.
    #[inline]
    fn flush(&self, strip_accents: bool, pending: &mut Vec<(u8, char)>, out: &mut String) {
        if pending.is_empty() {
            return;
        }
        pending.sort_by_key(|&(class, _)| class);
        for &(_, mark) in pending.iter() {
            self.emit(strip_accents, mark, out);
        }
        pending.clear();
    }

    /// One character after cleaning and Chinese spacing, through NFD (when `strip_accents`) and
    /// [`Self::emit`].
    fn feed(&self, strip_accents: bool, c: char, pending: &mut Vec<(u8, char)>, out: &mut String) {
        if !strip_accents {
            self.emit(strip_accents, c, out);
            return;
        }
        decompose_canonical(c, |d| {
            let class = canonical_combining_class(d);
            if class != 0 {
                pending.push((class, d));
                return;
            }
            self.flush(strip_accents, pending, out);
            self.emit(strip_accents, d, out);
        });
    }

    /// [`Self::normalize_chars`], with NFD streamed by hand instead of through `.nfd()`'s
    /// iterator adaptor. It is the same algorithm `unicode_normalization`'s `Decompositions` runs,
    /// on the same tables: decompose each character, hold non-starters back, and at the next
    /// starter (or the end) stable-sort them by combining class and let them out. `pending` holds
    /// them; it belongs to the caller so that a whole input reuses one buffer.
    ///
    /// A non-ASCII BMP character goes through the same steps from its [`CharInfo`] instead of the
    /// table searches, in the cases that cover most text:
    /// - no stage changes it (most characters of most scripts): its bytes are copied, a run of
    ///   such characters at a time;
    /// - only the Chinese spacing changes it: it is copied between two spaces;
    /// - under `strip_accents`, NFD splits it into one starter and dropped nonspacing marks
    ///   (`é`), or it is a Hangul syllable split into jamo: the result is written out directly;
    /// - cleaning keeps it and NFD (when it runs) leaves it a starter: it is emitted from the
    ///   cached lowercase.
    ///
    /// Each of these is a starter, so each lets the pending marks out first, as NFD would.
    fn normalize_piece(
        &self,
        piece: &str,
        strip_accents: bool,
        kept: &[u64; 32],
        pending: &mut Vec<(u8, char)>,
        out: &mut String,
    ) {
        let changes = CharInfo::changes(self, strip_accents);
        // `piece[copied..i]` is a run of characters no stage changes, not written out yet. A run
        // only starts once `pending` is empty: the first character of it is a starter, which lets
        // the marks out first.
        let mut copied = 0;
        let bytes = piece.as_bytes();
        let mut next = 0;
        while next < bytes.len() {
            let i = next;
            let lead = bytes[i];
            // A two-byte character: `piece` is a `str`, so a continuation byte follows the lead.
            if (0xC2..=0xDF).contains(&lead) {
                let code = (lead as usize & 0x1F) << 6 | (bytes[i + 1] as usize & 0x3F);
                if kept[code / 64] >> (code % 64) & 1 != 0 {
                    // What the `changed == 0` branch below does, without decoding `c`.
                    if !pending.is_empty() {
                        self.flush(strip_accents, pending, out);
                    }
                    next = i + 2;
                    continue;
                }
            }
            // Decoded from the lead byte already in hand: `chars().next()` and `len_utf8` each
            // re-derived the width from it. `piece` is a `str` and `i` a character boundary (it
            // starts at 0 and moves past whole characters), so the continuation bytes are there.
            let cont = |k: usize| bytes[i + k] as u32 & 0x3F;
            let (code, width) = if lead < 0x80 {
                (lead as u32, 1)
            } else if lead < 0xE0 {
                ((lead as u32 & 0x1F) << 6 | cont(1), 2)
            } else if lead < 0xF0 {
                ((lead as u32 & 0x0F) << 12 | cont(1) << 6 | cont(2), 3)
            } else {
                (
                    (lead as u32 & 0x07) << 18 | cont(1) << 12 | cont(2) << 6 | cont(3),
                    4,
                )
            };
            // SAFETY: the UTF-8 encoding of a `str` decodes to a scalar value.
            let c = unsafe { char::from_u32_unchecked(code) };
            next = i + width;
            let info = CharInfo::of(c);
            if let Some(info) = info {
                let changed = info.bits & changes;
                if changed == 0 {
                    if !pending.is_empty() {
                        self.flush(strip_accents, pending, out);
                    }
                    continue;
                }
                // A Chinese character that only the spacing changes (the CJK ideographs all are).
                if changed == CharInfo::CHINESE {
                    if !pending.is_empty() {
                        self.flush(strip_accents, pending, out);
                    }
                    if copied < i {
                        out.push_str(&piece[copied..i]);
                    }
                    // `is_chinese_char` starts at U+3400 and `CharInfo` covers the BMP only, so
                    // `c` is three bytes long.
                    debug_assert_eq!(c.len_utf8(), 3);
                    let b = &piece.as_bytes()[i..i + 3];
                    let spaced = [b' ', b[0], b[1], b[2], b' '];
                    // SAFETY: `spaced` is `c`'s whole UTF-8 encoding between two spaces.
                    unsafe { out.as_mut_vec().extend_from_slice(&spaced) };
                    copied = i + 3;
                    continue;
                }
                // NFD splits it into starters that no stage changes after: let the pending marks
                // out (the first piece is a starter), then the pieces.
                let hangul = changed == CharInfo::NFD_CHANGES && info.has(CharInfo::HANGUL);
                let stripped = changed & !(CharInfo::NFD_CHANGES | CharInfo::LOWER_CHANGES) == 0
                    && info.has(CharInfo::STRIPPED);
                if strip_accents && (hangul || stripped) {
                    if !pending.is_empty() {
                        self.flush(strip_accents, pending, out);
                    }
                    if copied < i {
                        out.push_str(&piece[copied..i]);
                    }
                    if hangul {
                        let (l, v, t) = CharInfo::hangul_jamo(c);
                        out.push(l);
                        out.push(v);
                        if let Some(t) = t {
                            out.push(t);
                        }
                    } else if self.lowercase {
                        out.push(info.stripped_lower);
                    } else {
                        out.push(info.stripped);
                    }
                    copied = i + c.len_utf8();
                    continue;
                }
            }
            if copied < i {
                out.push_str(&piece[copied..i]);
            }
            copied = i + c.len_utf8();
            if let Some(info) = info {
                if self.clean_text && info.has(CharInfo::REMOVED) {
                    continue;
                }
                if !(self.clean_text && info.has(CharInfo::SPACE))
                    && (!strip_accents || info.has(CharInfo::STARTER_SELF))
                {
                    if strip_accents {
                        self.flush(strip_accents, pending, out);
                    }
                    let chinese = self.handle_chinese_chars && info.has(CharInfo::CHINESE);
                    if chinese {
                        out.push(' ');
                    }
                    if !(strip_accents && info.has(CharInfo::NONSPACING)) {
                        match (self.lowercase, info.lower()) {
                            (false, _) => out.push(c),
                            (true, Some(lower)) => out.push(lower),
                            (true, None) => out.extend(c.to_lowercase()),
                        }
                    }
                    if chinese {
                        out.push(' ');
                    }
                    continue;
                }
            }
            if self.clean_text && clean_text_removes(c) {
                continue;
            }
            let c = if self.clean_text {
                clean_text_map(c)
            } else {
                c
            };
            if self.handle_chinese_chars && is_chinese_char(c) {
                self.feed(strip_accents, ' ', pending, out);
                self.feed(strip_accents, c, pending, out);
                self.feed(strip_accents, ' ', pending, out);
            } else {
                self.feed(strip_accents, c, pending, out);
            }
        }
        out.push_str(&piece[copied..]);
        self.flush(strip_accents, pending, out);
    }

    /// The whole pipeline over `input`, a character at a time: clean, space out Chinese, then
    /// (per config) NFD, drop nonspacing marks, lowercase. Appends to `out`. What `normalize`
    /// computed before it was split up, kept as the oracle its tests compare against.
    #[cfg(test)]
    fn normalize_chars(&self, input: &str, strip_accents: bool, out: &mut String) {
        let cleaned = input
            .chars()
            .filter(|&c| !(self.clean_text && clean_text_removes(c)))
            .flat_map(|c| {
                let c = if self.clean_text {
                    clean_text_map(c)
                } else {
                    c
                };
                if self.handle_chinese_chars && is_chinese_char(c) {
                    [Some(' '), Some(c), Some(' ')]
                } else {
                    [Some(c), None, None]
                }
            })
            .flatten();

        // `.nfd()` changes the iterator's type, so the stage toggles can't be
        // plain `if`s mid-chain: each config combination gets its own
        // statically-typed chain.
        match (strip_accents, self.lowercase) {
            (true, true) => out.extend(
                cleaned
                    .nfd()
                    .filter(|c| !c.is_mark_nonspacing())
                    .flat_map(char::to_lowercase),
            ),
            (true, false) => out.extend(cleaned.nfd().filter(|c| !c.is_mark_nonspacing())),
            (false, true) => out.extend(cleaned.flat_map(char::to_lowercase)),
            (false, false) => out.extend(cleaned),
        }
    }
}

/// Bytes of printable ASCII [`BertNormalizer`] maps at a time.
const ASCII_BLOCK: usize = 16;

impl pipeline::Normalize for BertNormalizer {
    /// [`BertNormalizer::normalize_piece`] over the whole input, with ASCII taken out of it.
    ///
    /// Every stage is per character except NFD, which reorders each run of combining marks
    /// (non-starters) between two starters. An ASCII character that survives cleaning is a starter
    /// that every stage maps to one ASCII byte, so the input is cut at those characters: they are
    /// mapped directly, and only the text between them goes through the character pipeline. That
    /// is exact because no reordering crosses a starter. An ASCII control that cleaning *removes*
    /// does not cut: it is gone before NFD, so the marks on either side of it are one run there,
    /// and it stays inside the piece for the character pipeline to drop.
    fn normalize<'a>(&self, input: &'a str) -> Result<Cow<'a, str>> {
        let strip_accents = self.strip_accents.unwrap_or(self.lowercase);

        if self.is_noop(input, strip_accents) {
            return Ok(input.into());
        }

        let mut normalized = String::with_capacity(input.len());
        // SAFETY (of the `as_mut_vec` pushes below): only ASCII bytes are pushed, so `normalized`
        // stays UTF-8.
        let bytes = input.as_bytes();
        let mut piece_start: Option<usize> = None;
        let mut pending = Vec::new();
        let kept = CharInfo::two_byte_kept(self, strip_accents);
        let mut i = 0;
        // Where the next block may start: a block that was not all printable ASCII says the text
        // around it is not, and checking again at the next space would mostly fail again.
        let mut next_block = 0;
        while i < bytes.len() {
            // Printable ASCII is the common case, and every stage but lowercasing keeps it as it
            // is (a space included): a block of it at a time, in a loop the compiler turns into a
            // few vector instructions.
            if piece_start.is_none()
                && i >= next_block
                && let Some(block) = bytes.get(i..i + ASCII_BLOCK)
            {
                let block: &[u8; ASCII_BLOCK] = block.try_into().unwrap();
                let printable = block
                    .iter()
                    .fold(true, |all, &b| all & (b' '..=b'~').contains(&b));
                if printable {
                    let mut out = *block;
                    if self.lowercase {
                        for b in &mut out {
                            *b |= (b.is_ascii_uppercase() as u8) << 5;
                        }
                    }
                    unsafe { normalized.as_mut_vec().extend_from_slice(&out) };
                    i += ASCII_BLOCK;
                    continue;
                }
                next_block = i + ASCII_BLOCK;
            }
            let byte = bytes[i];
            i += 1;
            if !byte.is_ascii() {
                piece_start.get_or_insert(i - 1);
                // The rest of the run of non-ASCII bytes belongs to the piece too.
                while bytes.get(i).is_some_and(|b| !b.is_ascii()) {
                    i += 1;
                }
                continue;
            }
            let ch = byte as char;
            if self.clean_text && clean_text_removes(ch) {
                // Left where it is: inside a piece the character pipeline drops it, outside one
                // there is nothing to drop it from.
                continue;
            }
            if let Some(start) = piece_start.take() {
                self.normalize_piece(
                    &input[start..i - 1],
                    strip_accents,
                    kept,
                    &mut pending,
                    &mut normalized,
                );
            }
            let mut out = if self.clean_text {
                clean_text_map(ch) as u8
            } else {
                byte
            };
            if self.lowercase {
                out = out.to_ascii_lowercase();
            }
            unsafe { normalized.as_mut_vec().push(out) };
        }
        if let Some(start) = piece_start {
            self.normalize_piece(
                &input[start..],
                strip_accents,
                kept,
                &mut pending,
                &mut normalized,
            );
        }

        Ok(Cow::Owned(normalized))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUTS: &[&str] = &[
        "Héllo World",
        "中文字",
        "a中b文c",
        "  spaced  ",
        "abc",
        "",
        "\tTab\n\r",
        "MiXeD Café",
        "e\u{0301}",        // already-NFD combining acute
        "\u{fb01}ligature", // NFKC ligature (unchanged by NFD)
        "null\0here",
        "repl\u{fffd}char",
        "ctrl\u{0007}char",
        "ǅ",        // titlecase, lowercases to multi-mapping
        "İstanbul", // dotted capital I: lowercases to 2 chars
        "straße",
    ];

    /// The 24-config x 16-input sweep this used to run against the legacy `NormalizedString`
    /// normalizer, pinned as one FNV-1a digest over every `(config, output)` pair instead of 384
    /// literals. The value was captured from the legacy oracle's own output on the commit that
    /// removed it, so it still encodes exactly what the two implementations agreed on.
    ///
    /// If this fires, print the pairs in the loop below and diff them to find the cell that moved.
    /// The ASCII fast path against the character pipeline run over the whole input, which is
    /// what `normalize` did before it, on random strings that put ASCII (kept and removed) between
    /// combining marks of different classes, spacing marks included.
    #[test]
    fn ascii_fast_path_matches_the_character_pipeline() {
        use rand::{RngExt, SeedableRng};
        let pool: Vec<char> = "aZ \t\n\r\u{0}\u{7}\u{b}\u{7f}\u{301}\u{316}\u{327}\u{1d165}\u{1d16d}\u{93f}éÉ中ǅİß\u{fffd}\u{a0}\u{3000}한ệỆ\u{f900}\u{344}\u{93c}\u{94d}й\u{1e9e}"
            .chars()
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for clean_text in [true, false] {
            for handle_chinese_chars in [true, false] {
                for strip_accents in [None, Some(true), Some(false)] {
                    for lowercase in [true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        let strip = strip_accents.unwrap_or(lowercase);
                        for _ in 0..4_000 {
                            let len = rng.random_range(0..10);
                            let input: String = (0..len)
                                .map(|_| pool[rng.random_range(0..pool.len())])
                                .collect();
                            let mut expected = String::new();
                            n.normalize_chars(&input, strip, &mut expected);
                            assert_eq!(
                                pipeline::Normalize::normalize(&n, &input).unwrap(),
                                expected,
                                "{n:?} {input:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Every BMP character, alone and among combining marks that NFD has to hold back and
    /// reorder around it, under every config: the `CharInfo` fast path and the cached no-op check
    /// against the uncached character pipeline.
    #[test]
    fn char_info_path_matches_the_character_pipeline_on_the_whole_bmp() {
        let configs: Vec<BertNormalizer> = [true, false]
            .into_iter()
            .flat_map(|clean| [true, false].map(move |chinese| (clean, chinese)))
            .flat_map(|(clean, chinese)| {
                [None, Some(true), Some(false)].map(move |strip| (clean, chinese, strip))
            })
            .flat_map(|(clean, chinese, strip)| {
                [true, false].map(move |lower| BertNormalizer::new(clean, chinese, strip, lower))
            })
            .collect();
        let mut input = String::new();
        let mut expected = String::new();
        for c in (0x80..0x10000).filter_map(char::from_u32) {
            for n in &configs {
                let strip = n.strip_accents.unwrap_or(n.lowercase);
                for context in 0..3 {
                    input.clear();
                    match context {
                        0 => input.push(c),
                        1 => {
                            // Spacing marks (`Mc`) with combining classes 224 and 9: unlike
                            // the nonspacing ones, `strip_accents` keeps them, so the order NFD
                            // lets them out in shows in the output.
                            input.push_str("e\u{316}\u{302e}\u{1b44}\u{301}");
                            input.push(c);
                            input.push_str("\u{327}\u{302f}\u{1b44}");
                        }
                        _ => {
                            input.push_str("\u{301}\u{b}");
                            input.push(c);
                            input.push_str("\u{b}\u{316}Y");
                        }
                    }
                    expected.clear();
                    n.normalize_chars(&input, strip, &mut expected);
                    let got = pipeline::Normalize::normalize(n, &input).unwrap();
                    assert!(got == expected, "{n:?} {input:?}: {got:?} != {expected:?}");
                }
            }
        }
    }

    /// Inputs long enough for the printable-ASCII blocks, with what interrupts a block (controls,
    /// whitespace to fold, DEL, non-ASCII, combining marks that reorder) at random places.
    #[test]
    fn ascii_blocks_match_the_character_pipeline() {
        use rand::{RngExt, SeedableRng};
        let printable: Vec<char> = (b' '..=b'~').map(char::from).collect();
        let others: Vec<char> = "\t\n\r\u{0}\u{b}\u{7f}\u{301}\u{316}\u{302e}\u{1b44}é中İ한\u{a0}"
            .chars()
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(17);
        for clean_text in [true, false] {
            for handle_chinese_chars in [true, false] {
                for strip_accents in [None, Some(true), Some(false)] {
                    for lowercase in [true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        let strip = strip_accents.unwrap_or(lowercase);
                        for _ in 0..1_500 {
                            let len = rng.random_range(0..80);
                            let input: String = (0..len)
                                .map(|_| {
                                    if rng.random_range(0..12) == 0 {
                                        others[rng.random_range(0..others.len())]
                                    } else {
                                        printable[rng.random_range(0..printable.len())]
                                    }
                                })
                                .collect();
                            let mut expected = String::new();
                            n.normalize_chars(&input, strip, &mut expected);
                            assert_eq!(
                                pipeline::Normalize::normalize(&n, &input).unwrap(),
                                expected,
                                "{n:?} {input:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Runs of two-byte characters, the ones `CharInfo::two_byte_kept` lets through unread mixed
    /// with the ones it does not (capitals, accented letters, marks, NBSP, controls), between
    /// three- and four-byte characters (one of them Chinese), combining marks NFD holds back, and
    /// ASCII.
    #[test]
    fn two_byte_runs_match_the_character_pipeline() {
        use rand::{RngExt, SeedableRng};
        let two_byte: Vec<char> = (0x80..0x800).filter_map(char::from_u32).collect();
        let others: Vec<char> = "a \t\u{b}\u{301}\u{316}\u{302e}\u{1b44}中İ한\u{2028}😀\u{20000}"
            .chars()
            .collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(43);
        for clean_text in [true, false] {
            for handle_chinese_chars in [true, false] {
                for strip_accents in [None, Some(true), Some(false)] {
                    for lowercase in [true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        let strip = strip_accents.unwrap_or(lowercase);
                        for _ in 0..1_500 {
                            let len = rng.random_range(0..40);
                            let input: String = (0..len)
                                .map(|_| {
                                    if rng.random_range(0..6) == 0 {
                                        others[rng.random_range(0..others.len())]
                                    } else {
                                        two_byte[rng.random_range(0..two_byte.len())]
                                    }
                                })
                                .collect();
                            let mut expected = String::new();
                            n.normalize_chars(&input, strip, &mut expected);
                            assert_eq!(
                                pipeline::Normalize::normalize(&n, &input).unwrap(),
                                expected,
                                "{n:?} {input:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ascii_shortcuts_agree_with_the_tables() {
        for byte in 0..128u8 {
            let c = byte as char;
            assert_eq!(clean_text_removes(c), c == '\0' || is_control(c), "{c:?}");
            assert_eq!(c.is_ascii_uppercase(), !lowercases_to_self(c), "{c:?}");
            assert!(!c.is_mark_nonspacing() && !is_chinese_char(c), "{c:?}");
        }
    }

    #[test]
    fn pipeline_bert_sweep_digest() {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for b in bytes {
                hash ^= u64::from(*b);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        };
        for &clean_text in &[true, false] {
            for &handle_chinese_chars in &[true, false] {
                for &strip_accents in &[None, Some(true), Some(false)] {
                    for &lowercase in &[true, false] {
                        let n = BertNormalizer::new(
                            clean_text,
                            handle_chinese_chars,
                            strip_accents,
                            lowercase,
                        );
                        for input in INPUTS {
                            let out = pipeline::Normalize::normalize(&n, input).unwrap();
                            feed(format!("{n:?}").as_bytes());
                            feed(&[0x01]);
                            feed(out.as_bytes());
                            feed(&[0x02]);
                        }
                    }
                }
            }
        }
        assert_eq!(
            hash, 0x9cde_0fd5_9e74_731d,
            "sweep digest moved: {hash:#018x}"
        );
    }
}
