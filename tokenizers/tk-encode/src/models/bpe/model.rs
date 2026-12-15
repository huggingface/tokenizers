//! The pipeline BPE model: its tables, and how a pretokenized sequence is turned into tokens.
//! Building it from a vocabulary and a merge list, and recovering the config back out of it, live
//! in `serialization`. Conversion to symbols lives in `convert`; the merge engines are
//! `merge_multipass` and `merge_hot_cold_queue`.
use std::sync::OnceLock;

use crate::models::bpe::At;
use crate::models::bpe::char_atoms::merge_with_atoms;
use crate::models::bpe::convert::Affixes;
use crate::models::bpe::merge_hot_cold_queue::{QueueScratch, merge_with_queue};
use crate::models::bpe::merge_multipass::{merge_multipass, merge_small_bytes};
use crate::models::bpe::tables::BpeTables;
use crate::pipeline::{self, PreTokens, Token};
use crate::tokenizer::Result;
use crate::utils::byte_level::{BYTES_CHAR_LOOKUP, char_to_byte};
use crate::utils::cache::DEFAULT_CACHE_CAPACITY;
use crate::utils::word_cache::{
    LONG_KEY, Lookup, MAX_INLINE_IDS, MAX_INLINE_KEY_BYTES, WordCache, WordCacheSeed, hash_key,
    hash_long, is_long_cjk_lead, pack_key_at, prefetch_l1,
};
use crate::vocab::bucket_vocab_store::{BucketVocabStore, key_and_hash};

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
    pub(super) unk: Option<Unk>,
    pub(super) tables: BpeTables,
    pub(super) affixes: Option<Affixes>,
    pub(super) vocab: BucketVocabStore,
    pub(super) byte_to_gate: [u16; 256],
    /// Slots for the per-scratch word cache, from the config. `None` disables it.
    pub(super) cache_capacity: Option<usize>,
    /// Lazily-built pretoken cache seed holding every foldable 1..=15-byte UTF-8 vocab word.
    pub(super) cache_seed: OnceLock<Option<WordCacheSeed>>,
    /// Maximum byte length of any foldable entry in `vocab` (lets long misses skip the MPHF).
    pub(super) max_foldable_len: usize,
}

// A `BPE` holds exactly one `Atoms`, so `Chars`' 1 KB byte-fallback table costs nothing.
#[allow(clippy::large_enum_variant)]
pub(super) enum Atoms {
    /// The atoms are the 256 bytes; the symbol for each lives in `BpeTables::byte_internal`.
    Bytes,
    Chars {
        byte_fallback: Option<[u32; 256]>,
    },
}

/// The symbol an atom without a token becomes.
#[derive(Clone, Copy)]
pub(super) struct Unk {
    pub(super) symbol: u32,
    /// Consecutive atoms without a token become a single `unk`.
    pub(super) fuse: bool,
}

impl BPE {
    /// True when this model was built with `byte_level`, which means
    /// `byte_level::transform_vocab` already turned every vocabulary entry into its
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

    /// Iterate over `(token, id)` entries, with each token as [`Self::id_to_token`] spells it.
    pub(crate) fn vocab_iter(&self) -> impl Iterator<Item = (String, u32)> + '_ {
        (0..self.vocab.id_space() as u32).filter_map(|id| Some((self.id_to_token(id)?, id)))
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
        // With an `end_of_word_suffix`, a single-atom word is looked up as `atom + suffix`, so a
        // bare single-atom entry is not its own encoding.
        let has_suffix = self.affixes.as_ref().is_some_and(|a| !a.suffix.is_empty());
        let byte_level = self.is_byte_level();
        for id in 0..len as u32 {
            let Some(bytes) = self.vocab.id_to_token_bytes(id) else {
                continue;
            };
            // An entry that is not valid UTF-8 can never equal a pretoken, which is always a
            // `&str` slice, so it can never be folded and needs no proof.
            let Ok(text) = std::str::from_utf8(bytes) else {
                continue;
            };
            // In a byte-level model the atoms are individual bytes, not Unicode characters: a
            // multi-byte single character (e.g. a 3-byte Hangul syllable) still has to assemble
            // through the merge rules and may be unreachable.
            let is_single_atom = if byte_level {
                bytes.len() == 1
            } else {
                text.chars().count() == 1
            };
            let foldable = if bytes.is_empty() || (is_single_atom && !has_suffix) {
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
        // Fast path for byte-level short ASCII words (no affixes): direct byte-pair table
        // + stack linked-array merger.
        if self.affixes.is_none()
            && !self.tables.pair_initial.is_empty()
            && bytes.len() <= 32
            && bytes.iter().all(|&b| b < 0x80)
        {
            if bytes.len() <= 16 {
                if merge_small_bytes::<16>(&self.tables, bytes, symbols) {
                    return;
                }
            } else if merge_small_bytes::<32>(&self.tables, bytes, symbols) {
                return;
            }
        }
        // For non-ASCII byte-level pretokens (CJK/Kana/Hangul/dense BMP blocks), pre-form
        // context-guarded multi-byte atoms and cut at unjoinable char bigrams.
        if self.affixes.is_none()
            && self.tables.char_atoms.pays_off(bytes)
            && merge_with_atoms(&self.tables, sequence, symbols)
        {
            return;
        }

        // Classify on the first content byte, not on the delimiter the pre-tokenizer prepended.
        let gate: u16 = self.byte_to_gate[bytes[content_start(bytes)] as usize];

        if sequence.len() > gate as usize {
            // conversion writes the entries and cold keys directly: no intermediate symbol array
            self.convert_queue(sequence, symbols, queue_scratch);
            merge_with_queue(&self.tables, symbols, queue_scratch);
        } else {
            let first_merge = self.convert_multipass(sequence, symbols);
            merge_multipass(&self.tables, symbols, first_merge);
        }
    }
}

/// One harvested span ready for `probe_emit`.
#[derive(Clone, Copy, Default)]
struct Pending {
    key: u128,
    hash: u64,
    start: u32,
    end: u32,
}

const SPAN_CHUNK: usize = 256;
const PROBE_AHEAD: usize = 16;

/// L1-resident chunk of harvested spans with `PROBE_AHEAD` slack entries so the
/// look-ahead prefetch reads unconditionally without bounds checks.
pub(crate) struct SpanChunk {
    p: [Pending; SPAN_CHUNK + PROBE_AHEAD],
    n: usize,
}

impl SpanChunk {
    fn new() -> Self {
        Self {
            p: [Pending::default(); SPAN_CHUNK + PROBE_AHEAD],
            n: 0,
        }
    }

    #[inline(always)]
    fn harvest(&mut self, cache: &WordCache, sb: &[u8], start: usize, end: usize) {
        let len = end - start;
        let (key, hash) = if len <= MAX_INLINE_KEY_BYTES {
            let key = pack_key_at(sb, start, len);
            let hash = hash_key(key);
            cache.prefetch_short_l2(hash);
            (key, hash)
        } else if is_long_cjk_lead(sb[start]) {
            // Defer hashing/prefetching long CJK runs until second sighting in `process_pending_slow`.
            (LONG_KEY, 0)
        } else {
            let hash = hash_long(&sb[start..end]);
            cache.prefetch_long(hash);
            (LONG_KEY, hash)
        };
        // SAFETY: caller flushes whenever `n == SPAN_CHUNK`.
        unsafe {
            *self.p.get_unchecked_mut(self.n) = Pending {
                key,
                hash,
                start: start as u32,
                end: end as u32,
            };
        }
        self.n += 1;
    }
}

/// Per-thread scratch for BPE. Every buffer here is cleared, never reallocated, so tokenizing a
/// sequence does not allocate.
// The `Tokenize::Scratch` of `BPE`, public with `Tokenize`.
#[doc(hidden)]
pub struct BpeScratch {
    /// Symbols of the word being merged.
    pub(crate) symbols: Vec<u32>,
    /// Entry arena and the two queue tiers.
    pub(crate) queue: QueueScratch,
    /// Words already seen, so a repeat costs a probe instead of a merge. It lives in the scratch
    /// so it outlives the encode call that fills it -- otherwise it would never see a word twice.
    pub(crate) word_cache: Option<WordCache>,
    /// Reusable span harvest chunk (~8.7 KB) for prefetched probing.
    pub(crate) span_chunk: Box<SpanChunk>,
}

impl BPE {
    #[inline(always)]
    fn fold_id_bytes(&self, bytes: &[u8]) -> Option<u32> {
        let (key, hash) = key_and_hash(bytes);
        self.fold_id_keyed(key, hash)
    }

    /// Walk a `bitcannon` `starts` bitmap directly into `SpanChunk::harvest` -> `probe_emit`,
    /// avoiding `bitcannon::emit`'s `Vec<Span>` materialization completely.
    pub(crate) fn tokenize_starts(
        &self,
        chunk: &str,
        starts: &[u64],
        nblk: usize,
        scratch: &mut BpeScratch,
        output: &mut Vec<Token>,
    ) -> Result<()> {
        if chunk.is_empty() || nblk == 0 {
            return Ok(());
        }
        let BpeScratch {
            symbols,
            queue,
            word_cache,
            span_chunk,
        } = scratch;
        let sb = chunk.as_bytes();
        let n = sb.len();

        if let Some(cache) = word_cache.as_mut() {
            span_chunk.n = 0;
            let mut open = usize::MAX;
            for (bi, &word) in starts.iter().enumerate().take(nblk) {
                let mut m = word;
                let base = bi * 64;
                while m != 0 {
                    let pos = base + m.trailing_zeros() as usize;
                    m &= m - 1;
                    if open != usize::MAX && open < pos {
                        span_chunk.harvest(cache, sb, open, pos);
                        if span_chunk.n == SPAN_CHUNK {
                            self.probe_emit(cache, chunk, span_chunk, symbols, queue, output);
                            span_chunk.n = 0;
                        }
                    }
                    open = pos;
                }
            }
            if open != usize::MAX && open < n {
                span_chunk.harvest(cache, sb, open, n);
            }
            if span_chunk.n > 0 {
                self.probe_emit(cache, chunk, span_chunk, symbols, queue, output);
                span_chunk.n = 0;
            }
            return Ok(());
        }

        // Uncached path (`cache_capacity: None`).
        let mut open = usize::MAX;
        for (bi, &word) in starts.iter().enumerate().take(nblk) {
            let mut m = word;
            let base = bi * 64;
            while m != 0 {
                let pos = base + m.trailing_zeros() as usize;
                m &= m - 1;
                if open != usize::MAX && open < pos {
                    // SAFETY: bitcannon start bits are UTF-8 char boundaries in `chunk`.
                    let seq = unsafe { chunk.get_unchecked(open..pos) };
                    if let Some(id) = self.fold_id_bytes(seq.as_bytes()) {
                        output.push(Token::from(id));
                    } else {
                        self.merge_word(seq, symbols, queue);
                        output.extend(
                            symbols
                                .iter()
                                .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
                        );
                    }
                }
                open = pos;
            }
        }
        if open != usize::MAX && open < n {
            // SAFETY: `open` is a UTF-8 char boundary in `chunk`.
            let seq = unsafe { chunk.get_unchecked(open..n) };
            if let Some(id) = self.fold_id_bytes(seq.as_bytes()) {
                output.push(Token::from(id));
            } else {
                self.merge_word(seq, symbols, queue);
                output.extend(
                    symbols
                        .iter()
                        .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
                );
            }
        }
        Ok(())
    }

    /// Encode a chunk of harvested spans: branchless inline home-slot hits stay
    /// in registers with 16-ahead L1 prefetch; displaced hits, misses, and long
    /// spans go out of line to `process_pending_slow`.
    #[inline(never)]
    fn probe_emit(
        &self,
        cache: &mut WordCache,
        chunk_str: &str,
        spans_chunk: &SpanChunk,
        symbols: &mut Vec<u32>,
        queue: &mut QueueScratch,
        output: &mut Vec<Token>,
    ) {
        let n = spans_chunk.n;
        if n == 0 {
            return;
        }
        let spans = &spans_chunk.p[..n];
        output.reserve(MAX_INLINE_IDS * n);
        let (mut slots, mut mask) = cache.slots_ptr_and_mask();
        let (mut optr, mut olen) = (output.as_mut_ptr().cast::<u32>(), output.len());

        for p in &spans_chunk.p[..PROBE_AHEAD] {
            // SAFETY: `hash & mask < slots.len()`.
            prefetch_l1(unsafe { slots.add((p.hash as usize) & mask) } as *const u8);
        }

        for (i, p) in spans.iter().enumerate() {
            // SAFETY: `i + PROBE_AHEAD < spans_chunk.p.len()`.
            let q = unsafe { spans_chunk.p.get_unchecked(i + PROBE_AHEAD) };
            prefetch_l1(unsafe { slots.add((q.hash as usize) & mask) } as *const u8);

            // SAFETY: `p.hash & mask < slots.len()`.
            let e = unsafe { &*slots.add((p.hash as usize) & mask) };
            let len = e.len as usize;
            let hit = (e.key == p.key) & (len <= MAX_INLINE_IDS);
            // SAFETY: reserved `MAX_INLINE_IDS` slots past `olen`; `Token` is transparent `u32`.
            unsafe {
                std::ptr::copy_nonoverlapping(e.v.as_ptr(), optr.add(olen), MAX_INLINE_IDS);
            }
            if hit {
                olen += len;
                continue;
            }

            // SAFETY: `olen` counts tokens written so far.
            unsafe { output.set_len(olen) };
            // SAFETY: spans come from `PreTokens` over `chunk_str`.
            let text = unsafe { chunk_str.get_unchecked(p.start as usize..p.end as usize) };
            self.process_pending_slow(cache, text, p.key, p.hash, symbols, queue, output);
            output.reserve(MAX_INLINE_IDS * (n - i));
            (slots, mask) = cache.slots_ptr_and_mask();
            (optr, olen) = (output.as_mut_ptr().cast::<u32>(), output.len());
        }

        // SAFETY: `olen` counts every token written.
        unsafe { output.set_len(olen) };
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn process_pending_slow(
        &self,
        cache: &mut WordCache,
        text: &str,
        key: u128,
        hash: u64,
        symbols: &mut Vec<u32>,
        queue: &mut QueueScratch,
        output: &mut Vec<Token>,
    ) {
        if key == LONG_KEY {
            let bytes = text.as_bytes();
            let h = if hash == 0 {
                // Long CJK run: compute hash once and gate `LongCache` on 2nd sighting
                // so fresh unique CJK spans never touch `LongCache` or allocate arena memory.
                let h = hash_long(bytes);
                if !cache.saw_long(h) {
                    if bytes.len() <= self.max_foldable_len
                        && let Some(id) = self.fold_id_bytes(bytes)
                    {
                        output.push(Token::from(id));
                    } else {
                        self.merge_word(text, symbols, queue);
                        output.extend(
                            symbols
                                .iter()
                                .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
                        );
                    }
                    return;
                }
                h
            } else {
                hash
            };
            if let Some(ids) = cache.get_long(bytes, h) {
                output.extend(ids.iter().copied().map(Token::from));
                return;
            }
            let start = output.len();
            if bytes.len() <= self.max_foldable_len
                && let Some(id) = self.fold_id_bytes(bytes)
            {
                output.push(Token::from(id));
            } else {
                self.merge_word(text, symbols, queue);
                output.extend(
                    symbols
                        .iter()
                        .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
                );
            }
            cache.insert_long(bytes, h, Token::cast_slice(&output[start..]));
            return;
        }

        match cache.get_or_vacancy_promote(key, hash) {
            Ok(ids) => {
                output.extend(ids.iter().copied().map(Token::from));
            }
            Err(vacancy) => {
                let start = output.len();
                if !cache.is_seeded()
                    && let Some(id) = self.fold_id_bytes(text.as_bytes())
                {
                    output.push(Token::from(id));
                } else {
                    self.merge_word(text, symbols, queue);
                    output.extend(
                        symbols
                            .iter()
                            .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
                    );
                }
                cache.insert_short_at(key, hash, vacancy, Token::cast_slice(&output[start..]));
            }
        }
    }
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
        let BpeScratch {
            symbols,
            queue,
            word_cache,
            ..
        } = scratch;

        let insert_at = if let Some(cache) = word_cache.as_mut() {
            match cache.lookup(bytes) {
                Lookup::Hit(ids) => {
                    output.extend(ids.iter().copied().map(Token::from));
                    return Ok(());
                }
                Lookup::Miss(at) => Some(at),
            }
        } else {
            None
        };

        if let Some(id) = self.fold_id_bytes(bytes) {
            output.push(Token::from(id));
            if let Some(cache) = word_cache.as_mut()
                && let Some(at) = insert_at
            {
                cache.insert(at, std::iter::once(id));
            }
            return Ok(());
        }

        let start = output.len();
        self.merge_word(sequence, symbols, queue);
        output.extend(
            symbols
                .iter()
                .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
        );
        if let Some(cache) = word_cache.as_mut()
            && let Some(at) = insert_at
        {
            cache.insert(at, output[start..].iter().map(|token| token.id()));
        }

        Ok(())
    }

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
            span_chunk,
        } = scratch;
        let chunk = pre_tokens.chunk();
        let spans = pre_tokens.spans();

        if let Some(cache) = word_cache.as_mut() {
            let sb = chunk.as_bytes();
            span_chunk.n = 0;
            for span in spans {
                let start = span.start as usize;
                let end = span.end as usize;
                if start >= end {
                    continue;
                }
                span_chunk.harvest(cache, sb, start, end);
                if span_chunk.n == SPAN_CHUNK {
                    self.probe_emit(cache, chunk, span_chunk, symbols, queue, output);
                    span_chunk.n = 0;
                }
            }
            if span_chunk.n > 0 {
                self.probe_emit(cache, chunk, span_chunk, symbols, queue, output);
                span_chunk.n = 0;
            }
            return Ok(());
        }

        // Uncached path (`cache_capacity: None`).
        output.reserve(spans.len());
        for (_span, sequence) in pre_tokens.iter() {
            if sequence.is_empty() {
                continue;
            }
            if let Some(id) = self.fold_id_bytes(sequence.as_bytes()) {
                output.push(Token::from(id));
                continue;
            }
            self.merge_word(sequence, symbols, queue);
            output.extend(
                symbols
                    .iter()
                    .map(|&symbol| Token::from(self.tables.unmap.at(symbol as usize))),
            );
        }
        Ok(())
    }

    fn init_scratch(&self) -> Self::Scratch {
        let word_cache = self.cache_capacity.map(|cap| {
            if cap >= DEFAULT_CACHE_CAPACITY {
                let seed = self.cache_seed.get_or_init(|| {
                    let count = self
                        .vocab
                        .iter_foldable_bytes()
                        .filter(|(b, _)| {
                            !b.is_empty()
                                && b.len() <= MAX_INLINE_KEY_BYTES
                                && std::str::from_utf8(b).is_ok()
                        })
                        .count();
                    WordCacheSeed::build(
                        self.vocab.iter_foldable_bytes().filter(|(b, _)| {
                            !b.is_empty()
                                && b.len() <= MAX_INLINE_KEY_BYTES
                                && std::str::from_utf8(b).is_ok()
                        }),
                        count,
                    )
                });
                if let Some(seed) = seed {
                    return WordCache::from_seed(seed);
                }
            }
            WordCache::new(cap)
        });
        Self::Scratch {
            symbols: Vec::with_capacity(64),
            queue: QueueScratch::default(),
            word_cache,
            span_chunk: Box::new(SpanChunk::new()),
        }
    }
}
