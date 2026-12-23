//! Recognize a known GPT pre-tokenization regex and route it to the byte-exact native
//! [`bitcannon::Grammar`], so those pre-tokenizers need no system-regex backend. An unrecognized
//! pattern returns `None` and falls back to `SysRegex` (the optional fancy-regex backend).

use bitcannon::Grammar;
use bitcannon::regexes::{CL100K, GPT2, KIMI_K2, O200K, QWEN35, TEKKEN};

/// Recognize cl100k-family regexes (`\p{N}{1,3}` → [`Grammar::Cl100k`], `\p{N}` → [`Grammar::Qwen`]).
fn recognize_cl100k(pattern: &str) -> Option<Grammar> {
    if pattern == CL100K {
        return Some(Grammar::Cl100k);
    }
    const PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|";
    const SUF: &str = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    match pattern.strip_prefix(PRE)?.strip_suffix(SUF)? {
        r"\p{N}" => Some(Grammar::Qwen),
        _ => None,
    }
}

/// If `pattern` is a recognized GPT pre-tokenization regex, return the [`bitcannon::Grammar`] that
/// reproduces its `Isolated` split byte-for-byte. An unrecognized pattern returns `None` (the
/// `SysRegex` path handles it).
pub fn recognize(pattern: &str) -> Option<Grammar> {
    match pattern {
        GPT2 => Some(Grammar::ByteLevel),
        QWEN35 => Some(Grammar::Qwen35),
        O200K => Some(Grammar::O200k),
        TEKKEN => Some(Grammar::Tekken),
        KIMI_K2 => Some(Grammar::Kimi),
        _ => recognize_cl100k(pattern),
    }
}

// deepseek-v3/v4's pre-tokenizer is a `Sequence` of these three Isolated `Split`s (+ a byte-map
// `ByteLevel`), which `bitcannon::bitcannon_deepseek` collapses into one pass. Byte-exact with the
// shipped tokenizer.json — the big pattern carries LITERAL CR/LF, spliced in via `concat!`.
const DS_NUM: &str = r"\p{N}{1,3}";
const DS_CJK: &str = "[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+";
const DS_BIG: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
    "\r\n",
    r##"]*|\s*["##,
    "\r\n",
    r##"]+|\s+(?!\S)|\s+"##,
);

/// deepseek's three patterns, in order, exactly as the shipped config spells them. The copies in
/// `bitcannon::regexes` escape CR/LF instead of embedding it, so the two are **not**
/// interchangeable and [`is_deepseek`] rejects the escaped form -- anything rebuilding these
/// patterns must use this constant or it silently falls off the native FSM onto the regex fallback.
#[cfg(test)]
pub(crate) const DEEPSEEK_PATTERNS: [&str; 3] = [DS_NUM, DS_CJK, DS_BIG];

/// True iff three `Split` patterns are exactly deepseek's `[\p{N}{1,3}, CJK-range, big-regex]` prefix →
/// `bitcannon::bitcannon_deepseek` reproduces the whole composed Isolated split in one pass.
pub fn is_deepseek(p0: &str, p1: &str, p2: &str) -> bool {
    p0 == DS_NUM && p1 == DS_CJK && p2 == DS_BIG
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trap [`DEEPSEEK_PATTERNS`] exists to close: `bitcannon::regexes::DEEPSEEK_BIG` spells
    /// CR/LF as the two-character escape `\r\n` inside a raw string, while the shipped configs (and
    /// so `DS_BIG`) embed real control characters. They are not interchangeable, and rebuilding from
    /// the wrong one silently drops off the native FSM onto the regex fallback.
    #[test]
    fn deepseek_patterns_are_the_only_recognised_spelling() {
        let [num, cjk, big] = DEEPSEEK_PATTERNS;
        assert!(is_deepseek(num, cjk, big));

        let escaped = bitcannon::regexes::DEEPSEEK;
        assert!(
            !is_deepseek(escaped[0], escaped[1], escaped[2]),
            "bitcannon's escaped copies must NOT be mistaken for the shipped spelling"
        );
        // Only the big one differs; the first two are identical in both.
        assert_eq!(num, escaped[0]);
        assert_eq!(cjk, escaped[1]);
        assert_ne!(big, escaped[2]);
    }

    #[test]
    fn recognizes_shipped_grammars() {
        assert_eq!(recognize(GPT2), Some(Grammar::ByteLevel));
        assert_eq!(recognize(CL100K), Some(Grammar::Cl100k));
        assert_eq!(recognize(QWEN35), Some(Grammar::Qwen35));
        assert_eq!(recognize(O200K), Some(Grammar::O200k));
        assert_eq!(recognize(TEKKEN), Some(Grammar::Tekken));
        assert_eq!(recognize(KIMI_K2), Some(Grammar::Kimi));
        // Qwen2: cl100k with rule 3 = `\p{N}` → Grammar::Qwen.
        let qwen2 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(recognize(qwen2), Some(Grammar::Qwen));
        // Non-shipped digit caps and unrelated regexes fall back to the regex engine.
        assert_eq!(
            recognize(&CL100K.replace(r"\p{N}{1,3}", r"\p{N}{1,2}")),
            None
        );
        assert_eq!(recognize(&CL100K.replace(r"\p{N}{1,3}", r"\p{N}+")), None);
        assert_eq!(
            recognize(&CL100K.replace(r"\p{N}{1,3}", r"\p{N}{2,4}")),
            None
        );
        assert_eq!(recognize(r"\w+|\s+"), None);
    }
}
