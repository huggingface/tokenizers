//! The pipeline BPE model: its tables, and how a pretokenized sequence is turned into tokens.
//! Building it from a vocabulary and a merge list, and recovering the config back out of it, live
//! in `serialization`. Conversion to symbols lives in `convert`; the merge engines are
//! `merge_multipass` and `merge_hot_cold_queue`.
use std::collections::HashMap;

use crate::models::bpe::At;
use crate::models::bpe::convert::{AFFIX_BUF, Affixes, UTF8_LEN};
use crate::models::bpe::merge_hot_cold_queue::{QueueScratch, merge_with_queue};
use crate::models::bpe::merge_multipass::merge_multipass;
use crate::models::bpe::tables::{BpeTables, NO_SYMBOL};
use crate::pipeline::{self, PreTokens, Token};
use crate::tokenizer::Result;
use crate::utils::byte_level::{BYTES_CHAR_LOOKUP, char_to_byte};
use crate::utils::word_cache::{Lookup, MAX_INLINE_IDS, ProbeEmit, WordCache};
use crate::vocab::bucket_vocab_store::{BucketVocabStore, key_and_hash, key_and_hash_readable};

const GATE_MULTI: u16 = 8;
const GATE_ASCII: u16 = 24;

/// The gate, indexed by a word's first content byte: words no longer than their gate go to
/// multipass, longer ones to the hot/cold queue.
pub(super) fn build_byte_to_gate() -> [u16; 256] {
    let mut b2g = [GATE_MULTI; 256];
    b2g[..0x80].fill(GATE_ASCII);
    // Kept for a word that is *only* a delimiter (a run of spaces), where there is no content to
    // classify. Words with content are indexed past their delimiter -- see [`content_start`].
    for ws in *b" \t\n\r" {
        b2g[ws as usize] = GATE_MULTI;
    }
    b2g
}

/// ByteLevel produces `" word"` or `"Ġword"`, Metaspace produces `"▁word"`. Indexing byte 0
/// classifies the delimiter instead of the content.
#[inline]
fn content_start(bytes: &[u8]) -> usize {
    match bytes {
        // Metaspace `▁` (U+2581).
        [0xE2, 0x96, 0x81, rest @ ..] if !rest.is_empty() => 3,
        // ByteLevel `Ġ` (U+0120) -- the byte-level spelling of a leading space.
        [0xC4, 0xA0, rest @ ..] if !rest.is_empty() => 2,
        // A literal leading space, which a ByteLevel pre-tokenizer also hands over.
        [ws, rest @ ..] if ws.is_ascii_whitespace() && !rest.is_empty() => 1,
        _ => 0,
    }
}

// The fused cache probe stores ids straight at a `*mut u32` pointing into the `Vec<Token>`
// the caller is filling. That is only sound while a token is layout-identical to its id.
const _: () = assert!(size_of::<Token>() == size_of::<u32>());
const _: () = assert!(align_of::<Token>() == align_of::<u32>());

pub struct BPE {
    pub(super) atoms: Atoms,
    pub(super) tables: BpeTables,
    pub(super) affixes: Option<Affixes>,
    pub(super) vocab: BucketVocabStore,
    pub(super) byte_to_gate: [u16; 256],
    /// Slots for the per-scratch word cache, from the config. `None` disables it.
    pub(super) cache_capacity: Option<usize>,
}

// A `BPE` holds exactly one `Atoms`, so `Chars`' 1 KB byte-fallback table costs nothing.
#[allow(clippy::large_enum_variant)]
pub(super) enum Atoms {
    /// The atoms are the 256 bytes; the symbol for each lives in `BpeTables::byte_internal`.
    Bytes,
    Chars {
        byte_fallback: Option<[u32; 256]>,
        unk_token: Option<u32>,
        fuse_unk: bool,
    },
}

impl BPE {
    /// True when this model was built with `byte_level`, which means
    /// [`byte_level::transform_vocab`] already turned every vocabulary entry into its
    /// **decoded raw bytes** at load time. Decoding is then a concatenation, and running a
    /// `ByteLevel` decoder over these entries would decode a second time.
    pub fn is_byte_level(&self) -> bool {
        matches!(self.atoms, Atoms::Bytes)
    }

    /// A token's bytes, borrowed from the vocab store's slab. For a byte-level model these are
    /// the decoded bytes (see [`Self::is_byte_level`]) and a single entry is not necessarily
    /// valid UTF-8 on its own -- only the concatenation of a whole id sequence usually is.
    pub(crate) fn id_to_token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.id_to_token_bytes(id)
    }

    /// Encode one pretoken and keep the original byte positions of its atoms.
    pub(crate) fn tokenize_with_offsets(
        &self,
        sequence: &str,
        scratch: &mut BpeScratch,
        output: &mut Vec<Token>,
        offsets: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }
        let (key, hash) = key_and_hash(sequence.as_bytes());
        if let Some(id) = self.fold_id_keyed(key, hash) {
            output.push(Token::from(id));
            offsets.push((0, sequence.len()));
            return Ok(());
        }

        let token_start = output.len();
        pipeline::Tokenize::tokenize(self, sequence, scratch, output)?;
        let emitted = &output[token_start..];
        if emitted.is_empty() {
            return Ok(());
        }

        // Byte-level models without affixes partition `sequence` directly by each
        // emitted token's decoded byte length whenever no byte was skipped.
        if self.affixes.is_none() && matches!(self.atoms, Atoms::Bytes) {
            let offset_start = offsets.len();
            let mut cursor = 0usize;
            for &token in emitted {
                let len = self.id_to_token_bytes(token.id()).map_or(0, <[u8]>::len);
                offsets.push((cursor, cursor + len));
                cursor += len;
            }
            if cursor == sequence.len() {
                return Ok(());
            }
            offsets.truncate(offset_start);
        }

        self.align_emitted_tokens(sequence, emitted, offsets);
        Ok(())
    }

    fn symbol_byte_len(&self, symbol: u32) -> usize {
        self.id_to_token_bytes(self.tables.unmap.at(symbol as usize))
            .map_or(0, <[u8]>::len)
    }

    /// Reconstructs exact source byte ranges for `emitted` in O(sequence.len()) time.
    ///
    /// Every BPE merge forms `a + b.strip_prefix(prefix)`, so each emitted token's
    /// vocabulary byte length equals the sum of its constituent atoms' byte lengths
    /// minus one `prefix` per merge step.
    fn align_emitted_tokens(
        &self,
        sequence: &str,
        emitted: &[Token],
        offsets: &mut Vec<(usize, usize)>,
    ) {
        let mut atoms: Vec<(usize, (usize, usize))> = Vec::with_capacity(sequence.len());
        let bytes = sequence.as_bytes();
        let push_unknown = |atoms: &mut Vec<(usize, (usize, usize))>,
                            in_unk_run: &mut bool,
                            atom: &[u8],
                            start: usize| match &self.atoms {
            Atoms::Bytes => {
                for (offset, &byte) in atom.iter().enumerate() {
                    if self.tables.byte_internal.at(byte as usize) != NO_SYMBOL {
                        atoms.push((1, (start + offset, start + offset + 1)));
                    }
                }
            }
            Atoms::Chars {
                byte_fallback,
                unk_token,
                fuse_unk,
            } => {
                if let Some(fallback) = byte_fallback {
                    for (offset, &byte) in atom.iter().enumerate() {
                        let sym = fallback.at(byte as usize);
                        if sym != NO_SYMBOL {
                            atoms.push((
                                self.symbol_byte_len(sym),
                                (start + offset, start + offset + 1),
                            ));
                        }
                    }
                    *in_unk_run = false;
                } else if let Some(unk) = unk_token {
                    let end = start + atom.len();
                    if *fuse_unk && *in_unk_run {
                        if let Some(last) = atoms.last_mut() {
                            last.1.1 = end;
                        }
                    } else {
                        atoms.push((self.symbol_byte_len(*unk), (start, end)));
                    }
                    *in_unk_run = true;
                }
            }
        };

        if let Some(affixes) = &self.affixes {
            let mut buffer = [0u8; AFFIX_BUF];
            let mut in_unk_run = false;
            let mut pos = 0;
            while pos < bytes.len() {
                let atom_len = match self.atoms {
                    Atoms::Bytes => 1,
                    Atoms::Chars { .. } => UTF8_LEN[bytes[pos] as usize] as usize,
                };
                let start = pos;
                let atom = &bytes[start..start + atom_len];
                let mut len = 0;
                if pos > 0 {
                    len = affixes.prefix.len();
                    buffer[..len].copy_from_slice(&affixes.prefix);
                }
                buffer[len..len + atom_len].copy_from_slice(atom);
                len += atom_len;
                pos += atom_len;
                if pos == bytes.len() {
                    let suffix = &affixes.suffix;
                    buffer[len..len + suffix.len()].copy_from_slice(suffix);
                    len += suffix.len();
                }
                let known = self
                    .vocab
                    .get_bytes(&buffer[..len])
                    .and_then(|external| affixes.to_internal.get(external as usize).copied())
                    .is_some_and(|symbol| symbol != NO_SYMBOL);
                if known {
                    in_unk_run = false;
                    atoms.push((len, (start, pos)));
                } else {
                    push_unknown(&mut atoms, &mut in_unk_run, atom, start);
                }
            }
        } else {
            match &self.atoms {
                Atoms::Bytes => {
                    let mut pos = 0;
                    while pos < bytes.len() {
                        let byte = bytes[pos];
                        if byte < 0x80 {
                            if self.tables.fold.get_ascii(byte) != NO_SYMBOL {
                                atoms.push((1, (pos, pos + 1)));
                            }
                            pos += 1;
                            continue;
                        }
                        let char_len = UTF8_LEN[byte as usize] as usize;
                        if self.tables.fold.get_bytes(bytes, pos, byte, char_len) != NO_SYMBOL {
                            atoms.push((char_len, (pos, pos + char_len)));
                        } else {
                            for offset in 0..char_len {
                                let b = bytes[pos + offset] as usize;
                                if self.tables.byte_internal.at(b) != NO_SYMBOL {
                                    atoms.push((1, (pos + offset, pos + offset + 1)));
                                }
                            }
                        }
                        pos += char_len;
                    }
                }
                Atoms::Chars { .. } => {
                    let mut in_unk_run = false;
                    for (start, ch) in sequence.char_indices() {
                        let end = start + ch.len_utf8();
                        if self.tables.fold.get_char(ch) != NO_SYMBOL {
                            in_unk_run = false;
                            atoms.push((ch.len_utf8(), (start, end)));
                        } else {
                            push_unknown(&mut atoms, &mut in_unk_run, &bytes[start..end], start);
                        }
                    }
                }
            }
        }

        let prefix_len = self.affixes.as_ref().map_or(0, |a| a.prefix.len());
        let mut atom_index = 0;
        for &token in emitted {
            let target_len = self.id_to_token_bytes(token.id()).map_or(0, <[u8]>::len);
            let (first_len, (tok_start, mut tok_end)) = atoms[atom_index];
            atom_index += 1;
            let mut covered = first_len;
            while covered < target_len && atom_index < atoms.len() {
                let (next_len, (_, next_end)) = atoms[atom_index];
                atom_index += 1;
                covered += next_len.saturating_sub(prefix_len);
                tok_end = next_end;
            }
            debug_assert_eq!(covered, target_len);
            offsets.push((tok_start, tok_end));
        }
        debug_assert_eq!(atom_index, atoms.len());
    }

    /// The string representation of a token, with printable markers of unprintable bytes
    pub(crate) fn id_to_token(&self, id: u32) -> Option<String> {
        if !self.is_byte_level() {
            return self.vocab.id_to_token(id);
        }
        let bytes = self.id_to_token_bytes(id)?;
        Some(
            bytes
                .iter()
                .map(|&b| BYTES_CHAR_LOOKUP[b as usize])
                .collect(),
        )
    }

    /// The id of a token as [`Self::id_to_token`] spells it.
    pub(crate) fn token_to_id(&self, token: &str) -> Option<u32> {
        if !self.is_byte_level() {
            return self.vocab.token_to_id(token);
        }
        let bytes: Vec<u8> = token.chars().map(char_to_byte).collect::<Option<_>>()?;
        self.vocab.get_bytes(&bytes)
    }

    /// `{token: id}`, with each token as [`Self::id_to_token`] spells it.
    pub(crate) fn get_vocab(&self) -> HashMap<String, u32> {
        let ids = 0..self.vocab.id_space() as u32;
        ids.filter_map(|id| Some((self.id_to_token(id)?, id)))
            .collect()
    }

    pub(crate) fn get_vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// One bit per vocabulary id: can a pretoken equal to this entry be emitted as this entry,
    /// without running the merge loop?
    ///
    /// We replace the old "ignore_merges" with something that actually ignores whether or not the flag was set.
    pub(super) fn prove_fold(&self) -> Vec<bool> {
        // The id space, not the entry count: ids may be sparse, and bounding the walk by
        // `vocab.len()` would leave every entry above it unproven.
        let len = self.vocab.id_space();
        let mut proven = vec![false; len];
        let mut symbols = Vec::with_capacity(64);
        let mut scratch = QueueScratch::default();
        // With an `end_of_word_suffix`, a one-character word is looked up as `char + suffix`, so
        // a bare single-character entry is not its own encoding.
        let has_suffix = self.affixes.as_ref().is_some_and(|a| !a.suffix.is_empty());
        for id in 0..len as u32 {
            let Some(bytes) = self.vocab.id_to_token_bytes(id) else {
                continue;
            };
            // An entry that is not valid UTF-8 can never equal a pretoken, which is always a
            // `&str` slice, so it can never be folded and needs no proof.
            let Ok(text) = std::str::from_utf8(bytes) else {
                continue;
            };
            let chars = text.chars().count();
            let foldable = if chars == 0 || (chars == 1 && !has_suffix) {
                // A single atom has no pair to merge and is trivially its own encoding.
                true
            } else {
                self.merge_word(text, &mut symbols, &mut scratch);
                symbols.len() == 1 && self.tables.unmap.at(symbols[0] as usize) == id
            };
            proven[id as usize] = foldable;
        }
        proven
    }

    #[inline(always)]
    fn fold_id_keyed(&self, key: u64, hash: u64) -> Option<u32> {
        // One probe; the foldable bit is part of the id that probe already returned. Which entries
        // carry it was settled at load -- see `from_merge_map`.
        let (id, foldable) = self.vocab.get_keyed_foldable(key, hash)?;
        foldable.then_some(id)
    }

    /// Converts a word to symbols and merges it. The gate, indexed by the word's first *content*
    /// byte (past any delimiter the pre-tokenizer prepended -- see [`content_start`]), says
    /// which engine gets it: short words go to multipass, longer ones to the hot/cold queue.
    /// `symbols` is the caller's reusable symbol buffer -- it lives in the scratch so that a word
    /// costs no allocation. On return it holds the merged word as internal ids, which the caller
    /// maps to external ids through `unmap`.
    pub(super) fn merge_word(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        queue_scratch: &mut QueueScratch,
    ) {
        let bytes = sequence.as_bytes();
        // Classify on the first content byte, not on the delimiter the pre-tokenizer prepended.
        let gate: u16 = self.byte_to_gate[bytes[content_start(bytes)] as usize];

        if sequence.len() > gate as usize {
            // conversion writes the entries and cold keys directly: no intermediate symbol array
            self.convert_queue(sequence, symbols, queue_scratch);
            merge_with_queue(&self.tables, symbols, queue_scratch);
        } else {
            // multipass reads a flat symbol array; conversion also finds the first merge to apply
            let first_merge = self.convert_multipass(sequence, symbols);
            merge_multipass(&self.tables, symbols, first_merge);
        }
    }

    /// The merge engines produce internal symbols; map them back to vocabulary IDs.
    #[inline(always)]
    fn push_tokens(&self, symbols: &[u32], output: &mut Vec<Token>) {
        output.extend(
            symbols
                .iter()
                .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
        );
    }
}

/// Per-thread scratch for BPE. Every buffer here is cleared, never reallocated, so tokenizing a
/// sequence does not allocate.
pub struct BpeScratch {
    /// Symbols of the word being merged.
    pub(crate) symbols: Vec<u32>,
    /// Entry arena and the two queue tiers.
    pub(crate) queue: QueueScratch,
    /// Words already seen, so a repeat costs a probe instead of a merge. It lives in the scratch
    /// so it outlives the encode call that fills it -- otherwise it would never see a word twice.
    pub(crate) word_cache: Option<WordCache>,
}

impl pipeline::Tokenize for BPE {
    type Scratch = BpeScratch;

    fn tokenize(
        &self,
        sequence: &str,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        if sequence.is_empty() {
            return Ok(());
        }

        let bytes = sequence.as_bytes();
        let (key, hash) = key_and_hash(bytes);

        let BpeScratch {
            symbols,
            queue,
            word_cache,
        } = scratch;

        // Fold before cache. Most words of running text are vocabulary entries, so the cache
        // keeps its slots for the words that need a merge.
        if let Some(id) = self.fold_id_keyed(key, hash) {
            output.push(Token::from(id));
            return Ok(());
        }

        let insert_at = if let Some(cache) = word_cache.as_mut() {
            match cache.lookup_keyed(key, hash) {
                Lookup::Hit(ids) => {
                    output.extend(ids.iter().copied().map(Token::from));
                    return Ok(());
                }
                Lookup::Miss(at) => Some(at),
            }
        } else {
            None
        };

        let start = output.len();
        self.merge_word(sequence, symbols, queue);
        self.push_tokens(symbols, output);
        if let Some(cache) = word_cache.as_mut()
            && let Some(at) = insert_at
        {
            cache.insert(at, output[start..].iter().map(|token| token.id()));
        }

        Ok(())
    }

    /// Every pre-token of a chunk in one call.
    ///
    /// Same work per word as [`Self::tokenize`]; what changes is what is *not* repeated.
    /// The scratch is destructured once instead of once per word, the output is grown once for the
    /// whole batch instead of being capacity-checked on every push, and the virtual call, the
    /// slice and the `Result` happen once per chunk rather than once per pre-token.
    // Inlining measure faster on x86
    #[inline(always)]
    fn tokenize_spans(
        &self,
        pre_tokens: PreTokens<'_>,
        scratch: &mut Self::Scratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        let BpeScratch {
            symbols,
            queue,
            word_cache,
        } = scratch;
        let chunk = pre_tokens.chunk();
        let spans = pre_tokens.spans();

        output.reserve(spans.len() + MAX_INLINE_IDS);
        let mut capacity = output.capacity();
        let mut cursor = output.len();
        // A raw write cursor held across the chunk: `output.as_mut_ptr()` inside the loop had to
        // be reloaded from memory every span, since the loop also calls `set_len`, `reserve` and
        // `extend` on `output`. `destination` and `cursor` stay in registers and are refreshed only
        // on the paths that can actually move the buffer.
        // SAFETY: `cursor <= output.len() <= capacity`, so this is inside the allocation.
        let mut destination = unsafe { output.as_mut_ptr().add(cursor) };

        // Hoisted out of the loop: `word_cache` is an `Option` living in the scratch, so every
        // `as_mut()` re-read its discriminant from memory; holding `Option<&mut WordCache>` in a
        // local keeps that test in a register.
        let mut cache_slot = word_cache.as_mut();

        for (span, sequence) in pre_tokens.iter() {
            if sequence.is_empty() {
                continue;
            }

            if cursor + MAX_INLINE_IDS > capacity {
                // SAFETY: `cursor` counts what has been written so far.
                unsafe { output.set_len(cursor) };
                output.reserve(spans.len() + MAX_INLINE_IDS);
                capacity = output.capacity();
                // `reserve` may have moved the buffer.
                // SAFETY: `cursor` is what was written so far, so it is within the new allocation.
                destination = unsafe { output.as_mut_ptr().add(cursor) };
            }

            // 1. We compute the key and hash of the word through the BucketVocabStore
            // That key indexes both the cache and the model's vocabulary!
            let (key, hash) =
                key_and_hash_readable(sequence.as_bytes(), chunk.len() - span.start as usize);

            // Fold before cache. Most words of running text are vocabulary entries, so the cache
            // keeps its slots for the words that need a merge.
            if let Some(id) = self.fold_id_keyed(key, hash) {
                // SAFETY: the check above leaves at least `MAX_INLINE_IDS >= 1` slots past `cursor`.
                unsafe { destination.write(Token::from(id)) };
                cursor += 1;
                // SAFETY: one id written, and the capacity check reserved MAX_INLINE_IDS >= 1.
                destination = unsafe { destination.add(1) };
                continue;
            }

            let mut placement = None;
            if let Some(cache) = cache_slot.as_deref_mut() {
                // SAFETY: the capacity check above leaves `MAX_INLINE_IDS` slots past `cursor`, and
                // `Token` is a transparent `u32`.
                let found = unsafe { cache.probe_emit_keyed(key, hash, destination.cast::<u32>()) };
                match found {
                    ProbeEmit::Wrote(n) => {
                        cursor += n;
                        // SAFETY: the probe wrote `n <= MAX_INLINE_IDS` ids, which the capacity
                        // check above reserved room for.
                        destination = unsafe { destination.add(n) };
                        continue;
                    }
                    ProbeEmit::Hit(ids) => {
                        // SAFETY: `cursor` counts what has been written so far.
                        unsafe { output.set_len(cursor) };
                        output.extend(ids.iter().map(|&id| Token::from(id)));
                        cursor = output.len();
                        capacity = output.capacity();
                        // SAFETY: `cursor == output.len()`, inside the (possibly moved) allocation.
                        destination = unsafe { output.as_mut_ptr().add(cursor) };
                        continue;
                    }
                    ProbeEmit::Miss(at) => placement = Some(at),
                }
            }

            // SAFETY: `cursor` counts what the fast paths wrote.
            unsafe { output.set_len(cursor) };
            let start = output.len();
            self.merge_word(sequence, symbols, queue);
            self.push_tokens(symbols, output);

            // We know the merge, we can cache it now
            if let Some(cache) = cache_slot.as_deref_mut()
                && let Some(at) = placement
            {
                cache.insert(at, output[start..].iter().map(|token| token.id()));
            }
            cursor = output.len();
            capacity = output.capacity();
            // SAFETY: `cursor == output.len()`; `extend` above may have moved the buffer.
            destination = unsafe { output.as_mut_ptr().add(cursor) };
        }
        // SAFETY: `cursor` counts every token written, by the fast paths and the slow one alike.
        unsafe { output.set_len(cursor) };
        Ok(())
    }

    fn init_scratch(&self) -> Self::Scratch {
        Self::Scratch {
            symbols: Vec::with_capacity(64),
            queue: QueueScratch::default(),
            word_cache: self.cache_capacity.map(WordCache::new),
        }
    }
}
