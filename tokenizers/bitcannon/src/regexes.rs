//! Canonical GPT pre-tokenization regexes — the **specification** each `fsm` reproduces byte-for-byte
//! under an `Isolated` split. This is the single source of truth: the parity oracle
//! (`tests/parity.rs`) and tk-encode's runtime recognizer both reference these consts, so the pattern a
//! tokenizer ships, the pattern the FSM is tested against, and the pattern the pipeline recognizes can
//! never drift apart. `bitcannon` never *runs* these at runtime — it works off the tag stream; the
//! consts only document (and gate the tests of) the contract the FSMs implement.

/// GPT-2 / ByteLevel. Reproduced by [`crate::Grammar::ByteLevel`].
pub const GPT2: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// cl100k_base (tiktoken) / Llama-3. Reproduced by [`crate::Grammar::Cl100k`]. Rule 3's `\p{N}{1,3}`
/// digit cap is the only free knob — the cl100k *family* (Qwen2's `\p{N}` via
/// [`crate::Grammar::Qwen`], …) is recognized structurally around it.
pub const CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 and Qwen3.8 include Unicode marks in letter runs and split digits individually.
/// Reproduced by [`crate::Grammar::Qwen35`].
pub const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// o200k_base / GPT-4o (case-aware letter runs + contraction suffix + `[\r\n/]` tail). Reproduced by
/// [`crate::Grammar::O200k`].
pub const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Mistral tekken (mistral-small-4 / mistral-4). o200k's grammar with two changes: letter tokens take
/// no contraction suffix, and the digit rule is a bare `\p{N}` — one token per digit. Reproduced by
/// [`crate::Grammar::Tekken`].
pub const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// DeepSeek-V3 stage 1 (digit groups). Part of the 3-stage `Sequence` reproduced by
/// [`crate::Grammar::DeepSeek`] in one pass.
pub const DEEPSEEK_NUM: &str = r"\p{N}{1,3}";
/// DeepSeek-V3 stage 2 (CJK / Kana runs).
pub const DEEPSEEK_CJK: &str = r"[一-龥぀-ゟ゠-ヿ]+";
/// DeepSeek-V3 stage 3 (punctuation, letters, whitespace).
pub const DEEPSEEK_BIG: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;

/// The deepseek chain in application order — convenience for the multi-regex reference.
pub const DEEPSEEK: &[&str] = &[DEEPSEEK_NUM, DEEPSEEK_CJK, DEEPSEEK_BIG];

/// kimi-k2 / k3 — `moonshotai/Kimi-K2-Instruct`'s `tokenization_kimi.py` `pat_str`. o200k plus a
/// leading `[\p{Han}]+` arm, Han subtracted from both letter classes, and a `[\r\n]*` rule-4 tail
/// (o200k has `[\r\n/]*`). Kimi ships `tiktoken.model` rather than a `tokenizer.json`, so this is
/// the pattern as a converted tokenizer would spell it. Reproduced by [`crate::Grammar::Kimi`].
pub const KIMI_K2: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
