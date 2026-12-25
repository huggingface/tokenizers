//! Incremental streaming decoder for [`Tokenizer`].

use crate::decoders::{ByteFallback, Decoder, wordpiece};
use crate::piece_normalizers::metaspace::PrependScheme;
use crate::pipeline::{DecodeOptions, Tokenizer};
use crate::tokenizer::Result;
use crate::utils::byte_level::char_to_byte;

/// Decodes a stream of token ids, such as a model's output, into text as the ids arrive.
///
/// Decoding each id on its own gives wrong text, for two reasons. One character can span
/// several tokens: a byte-level tokenizer splits "é" into two byte tokens. And some decoders
/// join neighbouring tokens: WordPiece glues a `##` token to the token before it.
///
/// So each step decodes the recent ids together and returns only the new text at the end.
/// An incomplete character decodes to U+FFFD, so a step returns `None` while the text
/// ends with one.
#[derive(Clone)]
pub struct DecodeStream {
    tokenizer: Tokenizer,
    options: DecodeOptions,
    state: StreamState,
}

#[derive(Clone)]
enum StreamState {
    /// Byte-level BPE (raw bytes in vocab) or standalone `ByteLevelDecoder`.
    /// Decodes bytes incrementally with at most a 3-byte incomplete UTF-8 carry.
    ByteLevel(ByteLevelState),
    /// Decoders whose output never rewrites earlier tokens and depends at most on whether
    /// any non-ignored token preceded the current one (`None`, `Metaspace`, `WordPiece`,
    /// `Replace`, `Fuse`, standalone `Strip`).
    Additive(AdditiveState),
    /// SentencePiece-style `Sequence([Replace, ByteFallback, Fuse, Strip(_, start, 0)])`.
    /// Runs an allocation-light single-pass fast path on normal text tokens and keeps a
    /// bounded `ByteFallback` window only when `<0xXX>` byte tokens or U+FFFD are active.
    SentencePiece(SentencePieceState),
    /// General sliding-window fallback for arbitrary decoders (`ByteFallback`, `BPEDecoder`,
    /// `CTC`, custom `Sequence`). Caches decoded token strings and drops ignored ids up front.
    General(GeneralState),
}

#[derive(Clone, Copy)]
enum ByteLevelKind {
    Bpe,
    Decoder,
}

#[derive(Clone)]
struct ByteLevelState {
    kind: ByteLevelKind,
    prompt: Vec<u32>,
    prompt_processed: bool,
    /// Decoded UTF-8 buffered while waiting for a trailing U+FFFD or incomplete sequence.
    pending_text: String,
    /// Valid incomplete UTF-8 prefix (1..=3 bytes) carried across steps.
    incomplete: [u8; 4],
    incomplete_len: u8,
}

#[derive(Clone)]
struct AdditiveState {
    prompt: Vec<u32>,
    prompt_processed: bool,
    has_tokens: bool,
    pending_text: String,
}

#[derive(Clone)]
enum SpItem {
    Text(String),
    Bytes(Vec<u8>),
    /// A consecutive byte run already known to contain a permanently invalid UTF-8 sequence.
    /// `ByteFallback` emits one U+FFFD per byte regardless of any subsequent bytes.
    InvalidBytes(usize),
}

#[derive(Clone)]
struct SentencePieceState {
    prompt: Vec<u32>,
    prompt_processed: bool,
    strip_remaining: usize,
    /// Items from the previous emitted step, kept only when that step ended with `<0xXX>`.
    prefix_items: Vec<SpItem>,
    /// Items accumulated since the previous emitted step.
    pending_items: Vec<SpItem>,
    /// Expected prefix string corresponding to `prefix_items`.
    prefix: String,
}

#[derive(Clone)]
struct GeneralState {
    prompt: Vec<u32>,
    prompt_processed: bool,
    tokens: Vec<String>,
    prefix: String,
    prefix_index: usize,
    last_id: Option<u32>,
}

impl DecodeStream {
    /// Creates a stream bound to `tokenizer` that continues `prompt`.
    ///
    /// The first steps decode the prompt ids as context, but never return their text.
    pub fn new(tokenizer: Tokenizer, prompt: Vec<u32>, options: DecodeOptions) -> Self {
        let state = if tokenizer.is_byte_level_bpe() {
            StreamState::ByteLevel(ByteLevelState {
                kind: ByteLevelKind::Bpe,
                prompt,
                prompt_processed: false,
                pending_text: String::new(),
                incomplete: [0; 4],
                incomplete_len: 0,
            })
        } else {
            match tokenizer.get_decoder() {
                Some(Decoder::ByteLevel(_)) => StreamState::ByteLevel(ByteLevelState {
                    kind: ByteLevelKind::Decoder,
                    prompt,
                    prompt_processed: false,
                    pending_text: String::new(),
                    incomplete: [0; 4],
                    incomplete_len: 0,
                }),
                None
                | Some(
                    Decoder::Metaspace(_)
                    | Decoder::WordPiece(_)
                    | Decoder::Replace(_)
                    | Decoder::Fuse(_)
                    | Decoder::Strip(_),
                ) => StreamState::Additive(AdditiveState {
                    prompt,
                    prompt_processed: false,
                    has_tokens: false,
                    pending_text: String::new(),
                }),
                Some(Decoder::Sequence(members)) if sentencepiece_parts(members).is_some() => {
                    let (_, strip) = sentencepiece_parts(members).unwrap();
                    StreamState::SentencePiece(SentencePieceState {
                        prompt,
                        prompt_processed: false,
                        strip_remaining: strip.start,
                        prefix_items: Vec::new(),
                        pending_items: Vec::new(),
                        prefix: String::new(),
                    })
                }
                _ => StreamState::General(GeneralState {
                    prompt,
                    prompt_processed: false,
                    tokens: Vec::new(),
                    prefix: String::new(),
                    prefix_index: 0,
                    last_id: None,
                }),
            }
        };

        Self {
            tokenizer,
            options,
            state,
        }
    }

    /// Adds `ids` to the stream and returns the new text.
    ///
    /// Returns `None` while the text ends with an incomplete character. Fails when the decode
    /// changes text that an earlier step already returned.
    pub fn step(&mut self, ids: &[u32]) -> Result<Option<String>> {
        match &mut self.state {
            StreamState::ByteLevel(state) => state.step(&self.tokenizer, &self.options, ids),
            StreamState::Additive(state) => state.step(&self.tokenizer, &self.options, ids),
            StreamState::SentencePiece(state) => state.step(&self.tokenizer, &self.options, ids),
            StreamState::General(state) => state.step(&self.tokenizer, &self.options, ids),
        }
    }
}

fn sentencepiece_parts(
    members: &[Decoder],
) -> Option<(&crate::decoders::ReplaceDecoder, &crate::decoders::Strip)> {
    match members {
        [
            Decoder::Replace(rp),
            Decoder::ByteFallback(_),
            Decoder::Fuse(_),
            Decoder::Strip(st),
        ] if st.stop == 0 => Some((rp, st)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Byte-level incremental UTF-8 stream
// ---------------------------------------------------------------------------

impl ByteLevelState {
    fn step(
        &mut self,
        tokenizer: &Tokenizer,
        options: &DecodeOptions,
        ids: &[u32],
    ) -> Result<Option<String>> {
        let skip_special_tokens = options.skip_special_tokens;

        if !self.prompt_processed {
            self.prompt_processed = true;
            if !self.prompt.is_empty() {
                let prompt = std::mem::take(&mut self.prompt);
                for id in prompt {
                    self.push_id(tokenizer, id, skip_special_tokens);
                }
                // Match original prompt semantics: if the prompt ended cleanly (no trailing
                // U+FFFD or incomplete UTF-8), its text is context only and not returned.
                if self.incomplete_len == 0
                    && !self.pending_text.ends_with(char::REPLACEMENT_CHARACTER)
                {
                    self.pending_text.clear();
                }
            }
        }

        // Hot path: single valid UTF-8 byte-level BPE token with no pending carry.
        if matches!(self.kind, ByteLevelKind::Bpe)
            && ids.len() == 1
            && self.incomplete_len == 0
            && self.pending_text.is_empty()
        {
            let Some(bytes) = tokenizer.byte_level_token_bytes(ids[0], skip_special_tokens) else {
                return Ok(None);
            };
            if bytes.is_empty() {
                return Ok(None);
            }
            if let Ok(s) = std::str::from_utf8(bytes) {
                if !s.ends_with(char::REPLACEMENT_CHARACTER) {
                    return Ok(Some(s.to_owned()));
                }
                self.pending_text.push_str(s);
                return Ok(None);
            }
            push_utf8_lossy_incremental(
                &mut self.pending_text,
                &mut self.incomplete,
                &mut self.incomplete_len,
                bytes,
            );
        } else {
            for &id in ids {
                self.push_id(tokenizer, id, skip_special_tokens);
            }
        }

        if self.incomplete_len > 0
            || self.pending_text.is_empty()
            || self.pending_text.ends_with(char::REPLACEMENT_CHARACTER)
        {
            Ok(None)
        } else {
            Ok(Some(std::mem::take(&mut self.pending_text)))
        }
    }

    fn push_id(&mut self, tokenizer: &Tokenizer, id: u32, skip_special_tokens: bool) {
        match self.kind {
            ByteLevelKind::Bpe => {
                if let Some(bytes) = tokenizer.byte_level_token_bytes(id, skip_special_tokens) {
                    push_utf8_lossy_incremental(
                        &mut self.pending_text,
                        &mut self.incomplete,
                        &mut self.incomplete_len,
                        bytes,
                    );
                }
            }
            ByteLevelKind::Decoder => {
                if let Some(token) = tokenizer.decode_token(id, skip_special_tokens) {
                    let bytes: Vec<u8> = token
                        .chars()
                        .map(char_to_byte)
                        .collect::<Option<Vec<u8>>>()
                        .unwrap_or_else(|| token.into_bytes());
                    push_utf8_lossy_incremental(
                        &mut self.pending_text,
                        &mut self.incomplete,
                        &mut self.incomplete_len,
                        &bytes,
                    );
                }
            }
        }
    }
}

/// Feeds `bytes` into an incremental `String::from_utf8_lossy` decoder.
///
/// Any valid complete UTF-8 characters and definitely ill-formed maximal subparts
/// (`Utf8Error::error_len().is_some()`) are appended to `out` immediately. Only a trailing
/// valid incomplete UTF-8 prefix (1..=3 bytes) is kept in `carry[..carry_len]`.
fn push_utf8_lossy_incremental(
    out: &mut String,
    carry: &mut [u8; 4],
    carry_len: &mut u8,
    mut bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }

    while *carry_len > 0 && !bytes.is_empty() {
        let old_len = *carry_len as usize;
        let take = (4 - old_len).min(bytes.len());
        carry[old_len..old_len + take].copy_from_slice(&bytes[..take]);
        let total = old_len + take;

        match std::str::from_utf8(&carry[..total]) {
            Ok(s) => {
                out.push_str(s);
                *carry_len = 0;
                bytes = &bytes[take..];
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if valid > 0 {
                    // SAFETY: `from_utf8` verified `carry[..valid]` is valid UTF-8.
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&carry[..valid]) });
                    *carry_len = 0;
                    bytes = &bytes[valid - old_len..];
                } else if let Some(err_len) = err.error_len() {
                    out.push(char::REPLACEMENT_CHARACTER);
                    if err_len >= old_len {
                        *carry_len = 0;
                        bytes = &bytes[err_len - old_len..];
                    } else {
                        carry.copy_within(err_len..old_len, 0);
                        *carry_len = (old_len - err_len) as u8;
                    }
                } else {
                    *carry_len = total as u8;
                    return;
                }
            }
        }
    }

    loop {
        match std::str::from_utf8(bytes) {
            Ok(s) => {
                out.push_str(s);
                return;
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if valid > 0 {
                    // SAFETY: `from_utf8` verified `bytes[..valid]` is valid UTF-8.
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[..valid]) });
                    bytes = &bytes[valid..];
                }
                if let Some(err_len) = err.error_len() {
                    out.push(char::REPLACEMENT_CHARACTER);
                    bytes = &bytes[err_len..];
                } else {
                    debug_assert!((1..=3).contains(&bytes.len()));
                    carry[..bytes.len()].copy_from_slice(bytes);
                    *carry_len = bytes.len() as u8;
                    return;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Additive decoders (None, Metaspace, WordPiece, Replace, Fuse, Strip)
// ---------------------------------------------------------------------------

impl AdditiveState {
    fn step(
        &mut self,
        tokenizer: &Tokenizer,
        options: &DecodeOptions,
        ids: &[u32],
    ) -> Result<Option<String>> {
        let skip_special_tokens = options.skip_special_tokens;

        if !self.prompt_processed {
            self.prompt_processed = true;
            if !self.prompt.is_empty() {
                let prompt = std::mem::take(&mut self.prompt);
                for id in prompt {
                    if let Some(token) = tokenizer.decode_token(id, skip_special_tokens) {
                        decode_additive_token(
                            tokenizer.get_decoder(),
                            token,
                            !self.has_tokens,
                            &mut self.pending_text,
                        )?;
                        self.has_tokens = true;
                    }
                }
                if !self.pending_text.ends_with(char::REPLACEMENT_CHARACTER) {
                    self.pending_text.clear();
                }
            }
        }

        for &id in ids {
            if let Some(token) = tokenizer.decode_token(id, skip_special_tokens) {
                decode_additive_token(
                    tokenizer.get_decoder(),
                    token,
                    !self.has_tokens,
                    &mut self.pending_text,
                )?;
                self.has_tokens = true;
            }
        }

        if self.pending_text.is_empty() || self.pending_text.ends_with(char::REPLACEMENT_CHARACTER)
        {
            Ok(None)
        } else {
            Ok(Some(std::mem::take(&mut self.pending_text)))
        }
    }
}

fn decode_additive_token(
    decoder: Option<&Decoder>,
    token: String,
    is_first: bool,
    out: &mut String,
) -> Result<()> {
    match decoder {
        None => {
            if !is_first {
                out.push(' ');
            }
            out.push_str(&token);
            Ok(())
        }
        Some(Decoder::Metaspace(ms)) => {
            let replacement = ms.get_replacement();
            let drop_replacement = is_first && ms.prepend_scheme != PrependScheme::Never;
            for c in token.chars() {
                if c == replacement {
                    if !drop_replacement {
                        out.push(' ');
                    }
                } else {
                    out.push(c);
                }
            }
            Ok(())
        }
        Some(Decoder::WordPiece(wp)) => {
            let mut s = if !is_first {
                if let Some(tk) = token.strip_prefix(&wp.prefix) {
                    tk.to_owned()
                } else {
                    format!(" {token}")
                }
            } else {
                token
            };
            if wp.cleanup {
                s = wordpiece::cleanup(&s);
            }
            out.push_str(&s);
            Ok(())
        }
        Some(Decoder::Replace(rp)) => rp.decode_token_into(&token, out),
        Some(Decoder::Fuse(_)) => {
            out.push_str(&token);
            Ok(())
        }
        Some(Decoder::Strip(st)) => {
            st.decode_token_into(&token, out);
            Ok(())
        }
        _ => unreachable!("non-additive decoder routed to AdditiveState"),
    }
}

// ---------------------------------------------------------------------------
// SentencePiece Sequence([Replace, ByteFallback, Fuse, Strip(_, start, 0)])
// ---------------------------------------------------------------------------

impl SentencePieceState {
    fn step(
        &mut self,
        tokenizer: &Tokenizer,
        options: &DecodeOptions,
        ids: &[u32],
    ) -> Result<Option<String>> {
        let Some(Decoder::Sequence(members)) = tokenizer.get_decoder() else {
            unreachable!("SentencePieceState requires Sequence decoder");
        };
        let (rp, st) = sentencepiece_parts(members).unwrap();
        let skip_special_tokens = options.skip_special_tokens;

        if !self.prompt_processed {
            self.prompt_processed = true;
            if !self.prompt.is_empty() {
                let prompt = std::mem::take(&mut self.prompt);
                let mut items = Vec::new();
                let mut replaced = String::new();
                for id in prompt {
                    if let Some(token) = tokenizer.decode_token(id, skip_special_tokens) {
                        replaced.clear();
                        rp.decode_token_into(&token, &mut replaced)?;
                        push_sp_item(&mut items, &replaced);
                    }
                }
                if !items.is_empty() {
                    let (decoded, remaining) = decode_sp_pair(&[], &items, st.content, st.start);
                    if decoded.ends_with(char::REPLACEMENT_CHARACTER) {
                        self.pending_items = items;
                    } else if matches!(items.last(), Some(SpItem::Bytes(_))) {
                        self.prefix_items = items;
                        self.prefix = decoded;
                        self.strip_remaining = remaining;
                    } else {
                        self.strip_remaining = remaining;
                    }
                }
            }
        }

        // Fast path: single normal text token with no active byte-fallback context or pending text.
        if ids.len() == 1 && self.prefix_items.is_empty() && self.pending_items.is_empty() {
            let Some(token) = tokenizer.decode_token(ids[0], skip_special_tokens) else {
                return Ok(None);
            };
            let mut replaced = String::with_capacity(token.len());
            rp.decode_token_into(&token, &mut replaced)?;
            if ByteFallback::parse_byte_token(&replaced).is_none() {
                let (stripped, remaining) =
                    strip_leading(&replaced, st.content, self.strip_remaining);
                if stripped.ends_with(char::REPLACEMENT_CHARACTER) {
                    self.pending_items.push(SpItem::Text(replaced));
                    return Ok(None);
                }
                if stripped.is_empty() {
                    self.strip_remaining = remaining;
                    return Ok(None);
                }
                self.strip_remaining = if st.start <= 1 {
                    0
                } else {
                    strip_leading(&replaced, st.content, st.start).1
                };
                return Ok(Some(if stripped.len() == replaced.len() {
                    replaced
                } else {
                    stripped.to_owned()
                }));
            }
            // Fall through to window path for `<0xXX>` token.
            push_sp_item(&mut self.pending_items, &replaced);
        } else {
            let mut added_any = false;
            let mut replaced = String::new();
            for &id in ids {
                if let Some(token) = tokenizer.decode_token(id, skip_special_tokens) {
                    replaced.clear();
                    rp.decode_token_into(&token, &mut replaced)?;
                    push_sp_item(&mut self.pending_items, &replaced);
                    added_any = true;
                }
            }
            if !added_any {
                return Ok(None);
            }
        }

        // If the trailing item is guaranteed to end with U+FFFD (and Strip won't remove it),
        // avoid re-decoding the window on every step of a long U+FFFD run.
        if st.content != char::REPLACEMENT_CHARACTER
            && match self.pending_items.last() {
                Some(SpItem::InvalidBytes(_)) => true,
                Some(SpItem::Text(s)) => s.ends_with(char::REPLACEMENT_CHARACTER),
                _ => false,
            }
        {
            return Ok(None);
        }

        let strip_before = if self.prefix_items.is_empty() {
            self.strip_remaining
        } else {
            st.start
        };
        let (decoded, remaining) = decode_sp_pair(
            &self.prefix_items,
            &self.pending_items,
            st.content,
            strip_before,
        );

        if decoded.len() <= self.prefix.len() || decoded.ends_with(char::REPLACEMENT_CHARACTER) {
            return Ok(None);
        }

        let Some(new_text) = decoded.strip_prefix(self.prefix.as_str()) else {
            return Err(invalid_prefix_error(
                ids.last().copied(),
                &self.prefix,
                &decoded,
            ));
        };
        let new_text = new_text.to_owned();

        if matches!(self.pending_items.last(), Some(SpItem::Bytes(_))) {
            let (next_prefix, next_rem) =
                if self.prefix_items.is_empty() && strip_before == st.start {
                    (decoded, remaining)
                } else {
                    decode_sp_pair(&[], &self.pending_items, st.content, st.start)
                };
            self.prefix = next_prefix;
            self.strip_remaining = next_rem;
            self.prefix_items = std::mem::take(&mut self.pending_items);
        } else {
            self.strip_remaining = if self.prefix_items.is_empty() && strip_before == st.start {
                remaining
            } else if st.start <= 1 {
                0
            } else {
                decode_sp_pair(&[], &self.pending_items, st.content, st.start).1
            };
            self.prefix_items.clear();
            self.pending_items.clear();
            self.prefix.clear();
        }

        Ok(Some(new_text))
    }
}

fn push_sp_item(items: &mut Vec<SpItem>, replaced: &str) {
    if let Some(b) = ByteFallback::parse_byte_token(replaced) {
        match items.last_mut() {
            Some(SpItem::InvalidBytes(n)) => *n += 1,
            Some(SpItem::Bytes(buf)) => {
                buf.push(b);
                if matches!(std::str::from_utf8(buf), Err(e) if e.error_len().is_some()) {
                    let len = buf.len();
                    *items.last_mut().unwrap() = SpItem::InvalidBytes(len);
                }
            }
            _ => {
                if matches!(std::str::from_utf8(&[b]), Err(e) if e.error_len().is_some()) {
                    items.push(SpItem::InvalidBytes(1));
                } else {
                    items.push(SpItem::Bytes(vec![b]));
                }
            }
        }
    } else if let Some(SpItem::Text(s)) = items.last_mut() {
        s.push_str(replaced);
    } else {
        items.push(SpItem::Text(replaced.to_owned()));
    }
}

fn decode_sp_pair(
    prefix_items: &[SpItem],
    pending_items: &[SpItem],
    strip_content: char,
    strip_start: usize,
) -> (String, usize) {
    let mut fused = String::new();
    let mut run_bytes: Vec<u8> = Vec::new();
    let mut run_invalid_len: usize = 0;

    let flush_run = |fused: &mut String, run_bytes: &mut Vec<u8>, run_invalid_len: &mut usize| {
        if *run_invalid_len > 0 {
            let total = run_bytes.len() + *run_invalid_len;
            fused.reserve(total * char::REPLACEMENT_CHARACTER.len_utf8());
            for _ in 0..total {
                fused.push(char::REPLACEMENT_CHARACTER);
            }
            run_bytes.clear();
            *run_invalid_len = 0;
        } else if !run_bytes.is_empty() {
            match std::str::from_utf8(run_bytes) {
                Ok(s) => fused.push_str(s),
                Err(_) => {
                    fused.reserve(run_bytes.len() * char::REPLACEMENT_CHARACTER.len_utf8());
                    for _ in 0..run_bytes.len() {
                        fused.push(char::REPLACEMENT_CHARACTER);
                    }
                }
            }
            run_bytes.clear();
        }
    };

    for item in prefix_items.iter().chain(pending_items.iter()) {
        match item {
            SpItem::Text(s) => {
                flush_run(&mut fused, &mut run_bytes, &mut run_invalid_len);
                fused.push_str(s);
            }
            SpItem::Bytes(b) => {
                if run_invalid_len > 0 {
                    run_invalid_len += b.len();
                } else {
                    run_bytes.extend_from_slice(b);
                }
            }
            SpItem::InvalidBytes(n) => {
                run_invalid_len += *n;
            }
        }
    }
    flush_run(&mut fused, &mut run_bytes, &mut run_invalid_len);

    let (stripped, remaining) = strip_leading(&fused, strip_content, strip_start);
    let out = if stripped.len() == fused.len() {
        fused
    } else {
        stripped.to_owned()
    };
    (out, remaining)
}

fn strip_leading(s: &str, content: char, mut remaining: usize) -> (&str, usize) {
    if remaining == 0 {
        return (s, 0);
    }
    let mut byte_offset = 0;
    for ch in s.chars() {
        if remaining > 0 && ch == content {
            remaining -= 1;
            byte_offset += ch.len_utf8();
        } else {
            remaining = 0;
            break;
        }
    }
    (&s[byte_offset..], remaining)
}

// ---------------------------------------------------------------------------
// General sliding-window fallback
// ---------------------------------------------------------------------------

impl GeneralState {
    fn step(
        &mut self,
        tokenizer: &Tokenizer,
        options: &DecodeOptions,
        ids: &[u32],
    ) -> Result<Option<String>> {
        let skip_special_tokens = options.skip_special_tokens;

        if !self.prompt_processed {
            self.prompt_processed = true;
            if !self.prompt.is_empty() {
                let prompt = std::mem::take(&mut self.prompt);
                self.last_id = prompt.last().copied();
                for id in prompt {
                    if let Some(tok) = tokenizer.decode_token(id, skip_special_tokens) {
                        self.tokens.push(tok);
                    }
                }
                if !self.tokens.is_empty() {
                    let new_prefix = tokenizer.decode_token_strings(self.tokens.clone())?;
                    if !new_prefix.ends_with(char::REPLACEMENT_CHARACTER) {
                        self.prefix = new_prefix;
                        self.prefix_index = self.tokens.len();
                    }
                }
            }
        } else if self.prefix.is_empty() && !self.tokens.is_empty() {
            let new_prefix = tokenizer.decode_token_strings(self.tokens.clone())?;
            if !new_prefix.ends_with(char::REPLACEMENT_CHARACTER) {
                self.prefix = new_prefix;
                self.prefix_index = self.tokens.len();
            }
        }

        if let Some(&last) = ids.last() {
            self.last_id = Some(last);
        }

        let prev_len = self.tokens.len();
        for &id in ids {
            if let Some(tok) = tokenizer.decode_token(id, skip_special_tokens) {
                self.tokens.push(tok);
            }
        }

        // Skip decoding when every incoming id was ignored (e.g. skipped special tokens).
        if self.tokens.len() == prev_len {
            return Ok(None);
        }

        let decoded = tokenizer.decode_token_strings(self.tokens.clone())?;
        if decoded.len() <= self.prefix.len() || decoded.ends_with(char::REPLACEMENT_CHARACTER) {
            return Ok(None);
        }

        let Some(new_text) = decoded.strip_prefix(self.prefix.as_str()) else {
            return Err(invalid_prefix_error(self.last_id, &self.prefix, &decoded));
        };
        let new_text = new_text.to_owned();

        if self.prefix_index == 0 {
            self.prefix = decoded;
        } else {
            self.tokens.drain(..self.prefix_index);
            self.prefix = tokenizer.decode_token_strings(self.tokens.clone())?;
        }
        self.prefix_index = self.tokens.len();

        Ok(Some(new_text))
    }
}

fn invalid_prefix_error(
    last_id: Option<u32>,
    expected_prefix: &str,
    actual: &str,
) -> crate::tokenizer::Error {
    // vLLM resets its stream when an error message starts with these words.
    format!(
        "Invalid prefix encountered while decoding stream. Token ID: {}, Expected prefix: '{expected_prefix}', Actual string: '{actual}'",
        last_id.expect("a non-empty decode has at least one id"),
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoders::{
        BPEDecoder, ByteFallback, ByteLevelDecoder, CTC, Fuse, MetaspaceDecoder, ReplaceDecoder,
        Strip, WordPiece,
    };
    use crate::models::bpe::{BPE, BpeConfig, Vocab};
    use crate::pipeline::{Model, Normalizer, PostProcessor, PreTokenizer};
    use crate::utils::byte_level::BYTES_CHAR_LOOKUP;
    use crate::vocab::AddedToken;
    use crate::vocab::bucket_added_vocabulary::AddedVocabulary as BucketAddedVocabulary;

    /// Verbatim copy of the original `DecodeStream` implementation, used as a bit-exact oracle
    /// in differential tests.
    struct ReferenceDecodeStream {
        tokenizer: Tokenizer,
        options: DecodeOptions,
        ids: Vec<u32>,
        prefix: String,
        prefix_index: usize,
    }

    impl ReferenceDecodeStream {
        fn new(tokenizer: Tokenizer, prompt: Vec<u32>, options: DecodeOptions) -> Self {
            Self {
                tokenizer,
                options,
                ids: prompt,
                prefix: String::new(),
                prefix_index: 0,
            }
        }

        fn step(&mut self, ids: &[u32]) -> Result<Option<String>> {
            if self.prefix.is_empty() && !self.ids.is_empty() {
                let new_prefix = self.tokenizer.decode(&self.ids, &self.options)?;
                if !new_prefix.ends_with(char::REPLACEMENT_CHARACTER) {
                    self.prefix = new_prefix;
                    self.prefix_index = self.ids.len();
                }
            }

            self.ids.extend_from_slice(ids);
            let decoded = self.tokenizer.decode(&self.ids, &self.options)?;
            if decoded.len() <= self.prefix.len() || decoded.ends_with(char::REPLACEMENT_CHARACTER)
            {
                Ok(None)
            } else {
                let Some(new_text) = decoded.strip_prefix(self.prefix.as_str()) else {
                    return Err(format!(
                        "Invalid prefix encountered while decoding stream. Token ID: {}, Expected prefix: '{}', Actual string: '{decoded}'",
                        self.ids
                            .last()
                            .expect("a non-empty decode has at least one id"),
                        self.prefix,
                    )
                    .into());
                };
                let new_text = new_text.to_owned();
                self.ids.drain(..self.prefix_index);
                self.prefix = self.tokenizer.decode(&self.ids, &self.options)?;
                self.prefix_index = self.ids.len();
                Ok(Some(new_text))
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    fn assert_streams_match(
        tokenizer: &Tokenizer,
        prompt: Vec<u32>,
        steps: &[Vec<u32>],
        options: DecodeOptions,
    ) {
        let mut fast = tokenizer.decode_stream(prompt.clone(), options.clone());
        let mut reference = ReferenceDecodeStream::new(tokenizer.clone(), prompt.clone(), options);
        for (i, chunk) in steps.iter().enumerate() {
            let got = fast.step(chunk);
            let want = reference.step(chunk);
            match (got, want) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(
                        a, b,
                        "step {i} mismatch for prompt={prompt:?}, chunk={chunk:?}"
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(
                        a.to_string(),
                        b.to_string(),
                        "step {i} error mismatch for prompt={prompt:?}, chunk={chunk:?}"
                    );
                    // Stop after first error since both streams diverge on invalid prefix.
                    return;
                }
                (a, b) => {
                    panic!(
                        "step {i} Ok/Err mismatch for prompt={prompt:?}, chunk={chunk:?}: fast={a:?}, ref={b:?}"
                    );
                }
            }
        }
    }

    fn build_byte_level_bpe_tokenizer() -> Tokenizer {
        // Ids 0..=255 are single raw bytes; 256..261 are multi-byte / word tokens; 262..264 are added.
        let mut vocab: Vocab = (0..=255u8)
            .map(|b| (BYTES_CHAR_LOOKUP[b as usize].to_string(), u32::from(b)))
            .collect();
        let encode_bl = |bytes: &[u8]| -> String {
            bytes
                .iter()
                .map(|&b| BYTES_CHAR_LOOKUP[b as usize])
                .collect()
        };
        vocab.insert(encode_bl(b"Hello"), 256);
        vocab.insert(encode_bl(b" world"), 257);
        vocab.insert(encode_bl("é".as_bytes()), 258);
        vocab.insert(encode_bl("\u{FFFD}".as_bytes()), 259);
        vocab.insert(encode_bl(&[b'a', 0xFF]), 260);
        vocab.insert(encode_bl(&[0xE2, 0x96]), 261);

        let bpe = BPE::from_config(BpeConfig {
            vocab,
            byte_level: true,
            ..BpeConfig::default()
        })
        .unwrap();

        let mut added = BucketAddedVocabulary::new();
        added
            .add_tokens(
                [
                    AddedToken::from("<s>", true),
                    AddedToken::from("<pad>", true),
                    AddedToken::from("<tag>", false),
                ],
                262,
                |_| None,
                None::<&Normalizer>,
            )
            .unwrap();

        Tokenizer::from_parts(
            added,
            Vec::new(),
            None,
            PreTokenizer::None,
            Model::BPE(bpe),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        )
    }

    fn build_text_tokenizer(
        tokens: &[&str],
        specials: &[&str],
        decoder: Option<Decoder>,
    ) -> Tokenizer {
        let vocab: Vocab = tokens
            .iter()
            .enumerate()
            .map(|(i, s)| ((*s).to_string(), i as u32))
            .collect();
        let bpe = BPE::from_config(BpeConfig {
            vocab,
            ..BpeConfig::default()
        })
        .unwrap();
        let mut added = BucketAddedVocabulary::new();
        let added_tokens: Vec<AddedToken> = specials
            .iter()
            .map(|s| AddedToken::from((*s).to_string(), true))
            .collect();
        if !added_tokens.is_empty() {
            added
                .add_tokens(added_tokens, tokens.len(), |_| None, None::<&Normalizer>)
                .unwrap();
        }
        Tokenizer::from_parts(
            added,
            Vec::new(),
            None,
            PreTokenizer::None,
            Model::BPE(bpe),
            PostProcessor::default(),
            decoder,
            Default::default(),
            None,
            None,
        )
    }

    fn build_llama2_like_tokenizer(strip_start: usize) -> Tokenizer {
        let tokens = [
            "▁Hello",
            "▁world",
            "▁",
            "▁foo",
            "▁x",
            "",
            "<0x61>", // 'a'
            "<0x20>", // ' '
            "<0xD5>", // incomplete 2-byte lead
            "<0x80>", // continuation -> with 0xD5 gives U+0540
            "<0xE5>", // 3-byte lead for '叫'
            "<0x8F>",
            "<0xAB>",
            "<0xFF>", // invalid byte
            "\u{FFFD}",
            "a\u{FFFD}",
        ];
        let decoder = Decoder::Sequence(vec![
            Decoder::Replace(ReplaceDecoder::new("▁", " ").unwrap()),
            Decoder::ByteFallback(ByteFallback::new()),
            Decoder::Fuse(Fuse::new()),
            Decoder::Strip(Strip::new(' ', strip_start, 0)),
        ]);
        build_text_tokenizer(&tokens, &["<s>", "<pad>"], Some(decoder))
    }

    #[test]
    fn byte_level_bpe_multibyte_and_specials() {
        let tok = build_byte_level_bpe_tokenizer();
        // 3-byte Hangul '삥' = [0xEC, 0x82, 0xA5], 4-byte emoji '😀' = [0xF0, 0x9F, 0x98, 0x80]
        let mut stream = tok.decode_stream(vec![262, 256], DecodeOptions::default());
        assert_eq!(stream.step(&[263]).unwrap(), None);
        assert_eq!(stream.step(&[257]).unwrap(), Some(" world".into()));
        assert_eq!(stream.step(&[0xEC]).unwrap(), None);
        assert_eq!(stream.step(&[0x82]).unwrap(), None);
        assert_eq!(stream.step(&[0xA5]).unwrap(), Some("삥".into()));
        assert_eq!(stream.step(&[0xF0]).unwrap(), None);
        assert_eq!(stream.step(&[0x9F]).unwrap(), None);
        assert_eq!(stream.step(&[0x98]).unwrap(), None);
        assert_eq!(stream.step(&[0x80]).unwrap(), Some("😀".into()));
        assert_eq!(stream.step(&[264]).unwrap(), Some("<tag>".into()));
    }

    #[test]
    fn byte_level_bpe_fuzz_matches_reference() {
        let tok = build_byte_level_bpe_tokenizer();
        let pool: Vec<u32> = vec![
            b'a' as u32,
            b' ' as u32,
            0x80,
            0xC2,
            0xA9,
            0xE0,
            0xE2,
            0x96,
            0x81,
            0xED,
            0xF0,
            0x9F,
            0x98,
            0xFF,
            256,
            257,
            258,
            259,
            260,
            261,
            262,
            263,
            264,
            999, // OOV
        ];
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        for case in 0..200 {
            let prompt_len = rng.range(5);
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|_| pool[rng.range(pool.len())])
                .collect();
            let n_steps = 1 + rng.range(30);
            let steps: Vec<Vec<u32>> = (0..n_steps)
                .map(|_| {
                    let len = rng.range(4);
                    (0..len).map(|_| pool[rng.range(pool.len())]).collect()
                })
                .collect();
            let opts = if case % 2 == 0 {
                DecodeOptions::default()
            } else {
                DecodeOptions::keep_specials()
            };
            assert_streams_match(&tok, prompt, &steps, opts);
        }
    }

    #[test]
    fn byte_level_decoder_fuzz_matches_reference() {
        let bl_tokens: Vec<String> = vec![
            BYTES_CHAR_LOOKUP[b'a' as usize].to_string(),
            BYTES_CHAR_LOOKUP[0xE2].to_string(),
            BYTES_CHAR_LOOKUP[0x96].to_string(),
            BYTES_CHAR_LOOKUP[0x81].to_string(),
            BYTES_CHAR_LOOKUP[0xFF].to_string(),
            "Hello".to_string(),
            "Ġworld".to_string(),
            "[PA D]".to_string(),
            "\u{FFFD}".to_string(),
        ];
        let refs: Vec<&str> = bl_tokens.iter().map(String::as_str).collect();
        let tok = build_text_tokenizer(
            &refs,
            &["<s>"],
            Some(Decoder::ByteLevel(ByteLevelDecoder::new())),
        );
        let pool: Vec<u32> = (0..=refs.len() as u32).chain([99]).collect();
        let mut rng = Rng(0x1122_3344_5566_7788);
        for case in 0..100 {
            let prompt_len = rng.range(4);
            let prompt: Vec<u32> = (0..prompt_len)
                .map(|_| pool[rng.range(pool.len())])
                .collect();
            let steps: Vec<Vec<u32>> = (0..20)
                .map(|_| {
                    let len = rng.range(3);
                    (0..len).map(|_| pool[rng.range(pool.len())]).collect()
                })
                .collect();
            let opts = if case % 2 == 0 {
                DecodeOptions::default()
            } else {
                DecodeOptions::keep_specials()
            };
            assert_streams_match(&tok, prompt, &steps, opts);
        }
    }

    #[test]
    fn metaspace_prompt_and_fuzz_match_reference() {
        for scheme in [PrependScheme::Always, PrependScheme::Never] {
            let tok = build_text_tokenizer(
                &["▁Hello", "▁world", "▁", "▁▁hi", "", "a\u{FFFD}", "\u{FFFD}"],
                &["<s>", "<pad>"],
                Some(Decoder::Metaspace(MetaspaceDecoder::new('▁', scheme))),
            );
            // Direct prompt context test
            if scheme == PrependScheme::Always {
                let mut s = tok.decode_stream(vec![7, 0], DecodeOptions::default());
                assert_eq!(s.step(&[1]).unwrap(), Some(" world".into()));
                let mut s = tok.decode_stream(Vec::new(), DecodeOptions::default());
                assert_eq!(s.step(&[1]).unwrap(), Some("world".into()));
            }
            let pool: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 99];
            let mut rng = Rng(0xABCD_EF01_2345_6789);
            for case in 0..100 {
                let prompt: Vec<u32> = (0..rng.range(4))
                    .map(|_| pool[rng.range(pool.len())])
                    .collect();
                let steps: Vec<Vec<u32>> = (0..25)
                    .map(|_| {
                        (0..rng.range(4))
                            .map(|_| pool[rng.range(pool.len())])
                            .collect()
                    })
                    .collect();
                let opts = if case % 2 == 0 {
                    DecodeOptions::default()
                } else {
                    DecodeOptions::keep_specials()
                };
                assert_streams_match(&tok, prompt, &steps, opts);
            }
        }
    }

    #[test]
    fn additive_decoders_fuzz_match_reference() {
        let decoders: Vec<Option<Decoder>> = vec![
            None,
            Some(Decoder::WordPiece(WordPiece::new("##".into(), true))),
            Some(Decoder::WordPiece(WordPiece::new("##".into(), false))),
            Some(Decoder::Replace(ReplaceDecoder::new("▁", " ").unwrap())),
            Some(Decoder::Fuse(Fuse::new())),
            Some(Decoder::Strip(Strip::new(' ', 1, 0))),
        ];
        let mut rng = Rng(0x7777_8888_9999_AAAA);
        for decoder in decoders {
            let tok = build_text_tokenizer(
                &[
                    "play",
                    "##ing",
                    ".",
                    "n't",
                    "▁hi",
                    " hi ",
                    "",
                    "a\u{FFFD}",
                    "\u{FFFD}",
                ],
                &["[CLS]", "[PAD]"],
                decoder,
            );
            let pool: Vec<u32> = (0..11).chain([99]).collect();
            for case in 0..60 {
                let prompt: Vec<u32> = (0..rng.range(4))
                    .map(|_| pool[rng.range(pool.len())])
                    .collect();
                let steps: Vec<Vec<u32>> = (0..20)
                    .map(|_| {
                        (0..rng.range(4))
                            .map(|_| pool[rng.range(pool.len())])
                            .collect()
                    })
                    .collect();
                let opts = if case % 2 == 0 {
                    DecodeOptions::default()
                } else {
                    DecodeOptions::keep_specials()
                };
                assert_streams_match(&tok, prompt, &steps, opts);
            }
        }
    }

    #[test]
    fn sentencepiece_invalid_prefix_and_fuzz_match_reference() {
        for strip_start in [0, 1, 2] {
            let tok = build_llama2_like_tokenizer(strip_start);

            // Explicit invalid prefix check matching vLLM's expected prefix string.
            let mut stream = tok.decode_stream(Vec::new(), DecodeOptions::keep_specials());
            assert_eq!(stream.step(&[6]).unwrap(), Some("a".into())); // <0x61>
            assert_eq!(stream.step(&[8]).unwrap(), None); // <0xD5>
            let err = stream.step(&[3]).unwrap_err().to_string(); // ▁foo
            assert!(
                err.starts_with("Invalid prefix encountered while decoding stream."),
                "{err}"
            );

            // Compare exact error message against ReferenceDecodeStream.
            assert_streams_match(
                &tok,
                Vec::new(),
                &[vec![6], vec![8], vec![3]],
                DecodeOptions::keep_specials(),
            );
            assert_streams_match(
                &tok,
                Vec::new(),
                &[vec![0], vec![4, 6], vec![8], vec![3]],
                DecodeOptions::keep_specials(),
            );
            // Multi-byte valid recovery across <0x61> -> <0xD5> -> <0x80>
            assert_streams_match(
                &tok,
                Vec::new(),
                &[vec![6], vec![8], vec![9]],
                DecodeOptions::keep_specials(),
            );
            // 3-byte UTF-8 via ByteFallback: '叫'
            assert_streams_match(
                &tok,
                vec![16, 0],
                &[vec![10], vec![11], vec![12], vec![1]],
                DecodeOptions::default(),
            );

            let pool: Vec<u32> = (0..18).chain([99]).collect();
            let mut rng = Rng(0xFEED_FACE_0000_0001 + strip_start as u64);
            for case in 0..200 {
                let prompt: Vec<u32> = (0..rng.range(5))
                    .map(|_| pool[rng.range(pool.len())])
                    .collect();
                let steps: Vec<Vec<u32>> = (0..30)
                    .map(|_| {
                        (0..rng.range(4))
                            .map(|_| pool[rng.range(pool.len())])
                            .collect()
                    })
                    .collect();
                let opts = if case % 2 == 0 {
                    DecodeOptions::default()
                } else {
                    DecodeOptions::keep_specials()
                };
                assert_streams_match(&tok, prompt, &steps, opts);
            }
        }
    }

    #[test]
    fn general_decoders_fuzz_match_reference() {
        let configs: Vec<(Vec<&str>, Decoder)> = vec![
            (
                vec!["a", "<0x61>", "<0xD5>", "<0x80>", "<0xFF>", "\u{FFFD}"],
                Decoder::ByteFallback(ByteFallback::new()),
            ),
            (
                vec!["he", "llo</w>", "wor", "ld</w>", "a\u{FFFD}</w>"],
                Decoder::BPE(BPEDecoder::default()),
            ),
            (
                vec!["<pad>", "h", "e", "l", "o", "|"],
                Decoder::CTC(CTC::default()),
            ),
            (
                vec!["▁a", "▁b", "<0x61>", "<0xD5>", "<0xFF>"],
                Decoder::Sequence(vec![
                    Decoder::Replace(ReplaceDecoder::new("▁", " ").unwrap()),
                    Decoder::ByteFallback(ByteFallback::new()),
                    Decoder::Fuse(Fuse::new()),
                    Decoder::Strip(Strip::new(' ', 1, 1)),
                ]),
            ),
        ];

        let mut rng = Rng(0xCAFE_BABE_1337_0001);
        for (tokens, decoder) in configs {
            let tok = build_text_tokenizer(&tokens, &["<s>", "<unk>"], Some(decoder));
            let n = tokens.len() as u32 + 2;
            let pool: Vec<u32> = (0..n).chain([99]).collect();
            for case in 0..60 {
                // Avoid empty prompt + empty step on BPEDecoder (which underflows on empty token vec).
                let prompt: Vec<u32> = (0..rng.range(3))
                    .map(|_| pool[rng.range(pool.len())])
                    .collect();
                let steps: Vec<Vec<u32>> = (0..15)
                    .map(|_| {
                        let len = 1 + rng.range(3);
                        (0..len).map(|_| pool[rng.range(pool.len())]).collect()
                    })
                    .collect();
                let opts = if case % 2 == 0 {
                    DecodeOptions::default()
                } else {
                    DecodeOptions::keep_specials()
                };
                // Skip cases where BPEDecoder or Strip(stop > 0) would decode an empty token slice
                // (pre-existing underflow in `BPEDecoder`/`Strip::decode_chain`).
                if matches!(
                    tok.get_decoder(),
                    Some(Decoder::BPE(_) | Decoder::Sequence(_))
                ) {
                    let prompt_ok = prompt.is_empty()
                        || prompt
                            .iter()
                            .any(|&id| tok.decode_token(id, opts.skip_special_tokens).is_some());
                    let first_valid = prompt
                        .iter()
                        .chain(steps[0].iter())
                        .any(|&id| tok.decode_token(id, opts.skip_special_tokens).is_some());
                    if !prompt_ok || !first_valid {
                        continue;
                    }
                }
                assert_streams_match(&tok, prompt, &steps, opts);
            }
        }
    }

    #[test]
    fn long_runs_of_skipped_specials_and_replacement_chars_are_exact() {
        // 1. Byte-level BPE: 1000 skipped specials + 500 invalid UTF-8 bytes + valid char
        let bl = build_byte_level_bpe_tokenizer();
        let mut bl_stream = bl.decode_stream(vec![256], DecodeOptions::default());
        for _ in 0..1_000 {
            assert_eq!(bl_stream.step(&[263]).unwrap(), None);
        }
        assert_eq!(bl_stream.step(&[257]).unwrap(), Some(" world".into()));
        for _ in 0..500 {
            assert_eq!(bl_stream.step(&[0xFF]).unwrap(), None);
        }
        let expected_fffd = format!("{}{}", "\u{FFFD}".repeat(500), "a");
        assert_eq!(bl_stream.step(&[b'a' as u32]).unwrap(), Some(expected_fffd));

        // 2. SentencePiece (Llama-2 style): 1000 skipped specials + 500 <0xFF> + valid token
        let sp = build_llama2_like_tokenizer(1);
        let mut sp_stream = sp.decode_stream(vec![16, 0], DecodeOptions::default());
        for _ in 0..1_000 {
            assert_eq!(sp_stream.step(&[17]).unwrap(), None);
        }
        assert_eq!(sp_stream.step(&[1]).unwrap(), Some(" world".into()));
        for _ in 0..500 {
            assert_eq!(sp_stream.step(&[13]).unwrap(), None); // <0xFF>
        }
        let expected_sp = format!("{}{}", "\u{FFFD}".repeat(500), " world");
        assert_eq!(sp_stream.step(&[1]).unwrap(), Some(expected_sp));

        // 3. Metaspace: 1000 skipped specials + 500 literal U+FFFD + valid token
        let ms = build_text_tokenizer(
            &["▁Hello", "▁world", "\u{FFFD}"],
            &["<s>", "<pad>"],
            Some(Decoder::Metaspace(MetaspaceDecoder::default())),
        );
        let mut ms_stream = ms.decode_stream(vec![3, 0], DecodeOptions::default());
        for _ in 0..1_000 {
            assert_eq!(ms_stream.step(&[4]).unwrap(), None);
        }
        for _ in 0..500 {
            assert_eq!(ms_stream.step(&[2]).unwrap(), None);
        }
        let expected_ms = format!("{}{}", "\u{FFFD}".repeat(500), " world");
        assert_eq!(ms_stream.step(&[1]).unwrap(), Some(expected_ms));
    }
}
