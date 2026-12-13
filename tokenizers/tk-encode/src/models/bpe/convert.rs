//! Converting a pretoken into internal symbols, in the shape the merge engine that will process
//! it (`merge_multipass` or `merge_hot_cold_queue`) wants to start from.
use crate::models::bpe::At;
use crate::models::bpe::merge_hot_cold_queue::{Entry, MergeQueue, QueueScratch};
use crate::models::bpe::model::{Atoms, BPE, Unk};
use crate::models::bpe::tables::{BpeTables, ID_MASK, NO_SYMBOL, RANK_MASK};
use crate::vocab::bucket_vocab_store::BucketVocabStore;

/// Set only for the few models that decorate their atoms: `end_of_word_suffix` (CLIP, openai-gpt,
/// XLM) and `continuing_subword_prefix`. An atom's symbol then depends on its position in the
/// word, so those models take a slow path that looks each decorated atom up in the vocab.
pub(super) struct Affixes {
    /// `continuing_subword_prefix` mapped to raw bytes
    pub(super) prefix: Box<[u8]>,
    /// `end_of_word_suffix` mapped to raw bytes
    pub(super) suffix: Box<[u8]>,
    /// Dense `external vocab id -> internal symbol id`, [`NO_SYMBOL`] where there is none. Dense
    /// beats a hash here because external ids are `0..vocab_size`: 4 bytes a slot and one load,
    /// against 8-16 for any map. It is the array `BpeTables::build` makes anyway.
    pub(super) to_internal: Box<[u32]>,
}

/// Longest `prefix + one character + suffix` the stack buffer holds.
pub(super) const AFFIX_BUF: usize = 64;

/// UTF-8 sequence length by lead byte.
const UTF8_LEN: [u8; 256] = {
    let mut l = [1u8; 256];
    let mut b = 0xC0usize;
    while b < 0xE0 {
        l[b] = 2;
        b += 1;
    }
    while b < 0xF0 {
        l[b] = 3;
        b += 1;
    }
    while b < 0xF8 {
        l[b] = 4;
        b += 1;
    }
    l
};

/// Collects the converted symbols of a sequence into whatever the engine that merges it needs.
/// The implementing type picks which: [`MultipassSink`] or [`QueueSink`]. The mode is a type
/// rather than a runtime flag so the conversion loops are compiled once per engine, without a
/// per-symbol test.
trait SinkMode {
    /// Whether pair lookups go through the Bloom filter (worth it where most lookups miss).
    const FILTER: bool;
    /// Records the looked-up value of the pair the last two symbols form.
    fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32);
    /// Records the symbol itself.
    fn push_symbol(&mut self, symbol: u32);
}

#[cfg(tk_plain_mp)]
/// The flat symbol array plus the lowest-ranked adjacent pair, which is the first merge multipass
/// applies.
struct MultipassSink<'a> {
    symbols: &'a mut Vec<u32>,
    lowest_merge: u64,
}

#[cfg(tk_plain_mp)]
impl SinkMode for MultipassSink<'_> {
    const FILTER: bool = false;
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {
        self.lowest_merge = self.lowest_merge.min(merge);
    }
    #[inline(always)]
    fn push_symbol(&mut self, symbol: u32) {
        self.symbols.push(symbol);
    }
}

/// The symbols, every adjacent pair's value and the lowest of them, for cached multipass.
struct MultipassValuesSink<'a> {
    symbols: &'a mut Vec<u32>,
    values: &'a mut Vec<u64>,
    lowest_merge: u64,
}

impl SinkMode for MultipassValuesSink<'_> {
    const FILTER: bool = false;
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {
        self.lowest_merge = self.lowest_merge.min(merge);
        self.values.push(merge);
    }
    #[inline(always)]
    fn push_symbol(&mut self, symbol: u32) {
        self.symbols.push(symbol);
    }
}

/// The symbols plus every adjacent pair's value, for the neighbour-refresh engine.
struct RefreshSink<'a> {
    symbols: &'a mut Vec<u32>,
    values: &'a mut Vec<u64>,
}

impl SinkMode for RefreshSink<'_> {
    const FILTER: bool = true;
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {
        self.values.push(merge);
    }
    #[inline(always)]
    fn push_symbol(&mut self, symbol: u32) {
        self.symbols.push(symbol);
    }
}

/// The pair entries and cold queue keys, built as the symbols are produced, so the hot/cold queue
/// needs no intermediate array to read back.
struct QueueSink<'a> {
    entries: &'a mut Vec<Entry>,
    queue: &'a mut MergeQueue,
}

impl SinkMode for QueueSink<'_> {
    const FILTER: bool = true;
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32) {
        let index = self.entries.len() as u32;
        self.entries.push(Entry {
            rank: (merge >> 32) as u32,
            merged_symbol: (merge & ID_MASK) as u32,
            left_symbol: previous,
            right_symbol: symbol,
            left_pair_index: index.wrapping_sub(1), // u32::MAX at index 0, which is NONE
            right_pair_index: index + 1,            // the final entry is patched in `convert_queue`
        });
        if merge != u64::MAX {
            self.queue.push_cold((merge & RANK_MASK) | index as u64);
        }
    }
    #[inline(always)]
    fn push_symbol(&mut self, _symbol: u32) {}
}

/// Feeds each converted symbol to the [`SinkMode`], with its pair looked up exactly once: both
/// engines want that same value, multipass for the minimum and the queue for the pair's rank and
/// product.
struct SymbolSink<M> {
    mode: M,
    previous_symbol: u32,
    unk: Option<Unk>,
    /// True when the last symbol came from [`SymbolSink::push_unk`], so [`Unk::fuse`] can merge
    /// the next one into it.
    previous_is_unk: bool,
}

impl<M: SinkMode> SymbolSink<M> {
    /// Called when an atom maps to no symbol.
    /// Depending on the model's config, this can push the symbol for the `unk` token,
    /// or do nothing.
    /// It maintains necessary state to fuse contiguous unk token spans.
    fn push_unknown(&mut self, tables: &BpeTables) {
        let Some(unk) = self.unk else {
            return;
        };
        if !(unk.fuse && self.previous_is_unk) {
            self.push_symbol(tables, unk.symbol);
        }
        self.previous_is_unk = true;
    }

    /// Push a symbol in the sink.
    // inlining here is very important!!!
    #[inline(always)]
    fn push_symbol(&mut self, tables: &BpeTables, symbol: u32) {
        if self.previous_symbol != NO_SYMBOL {
            let merge = if M::FILTER {
                tables.get_value_f::<true>(&self.previous_symbol, &symbol)
            } else {
                tables.get_value_f::<false>(&self.previous_symbol, &symbol)
            };
            self.mode.record_pair(merge, self.previous_symbol, symbol);
        }
        self.previous_symbol = symbol;
        self.previous_is_unk = false;
        self.mode.push_symbol(symbol);
    }

    /// Maps each byte of `bytes` to a symbol via `bytes_symbol`, and pushes the result.
    /// Defers to [`push_symbol`] or [`push_unknown`].
    #[inline(always)]
    fn push_byte_symbols(&mut self, tables: &BpeTables, byte_symbols: &[u32; 256], bytes: &[u8]) {
        for &byte in bytes {
            match byte_symbols.at(byte as usize) {
                NO_SYMBOL => self.push_unknown(tables),
                symbol => self.push_symbol(tables, symbol),
            }
        }
    }
}

impl BPE {
    fn make_sink<M: SinkMode>(&self, mode: M) -> SymbolSink<M> {
        SymbolSink {
            mode,
            previous_symbol: NO_SYMBOL,
            unk: self.unk,
            previous_is_unk: false,
        }
    }

    #[cfg(tk_plain_mp)]
    /// Converts one pretoken to internal IDs, returning the lowest-ranked adjacent pair,
    /// `u64::MAX` when no pair merges.
    pub(super) fn convert_multipass(&self, sequence: &str, symbols: &mut Vec<u32>) -> u64 {
        symbols.clear();
        // a word never has more symbols than bytes, so one reserve covers every push
        symbols.reserve(sequence.len());
        let mut sink = self.make_sink(MultipassSink {
            symbols,
            lowest_merge: u64::MAX,
        });
        self.convert(sequence, &mut sink);
        sink.mode.lowest_merge
    }

    /// Converts one pretoken to symbols plus each adjacent pair's value, for cached multipass.
    /// Returns the lowest pair value, the first merge to apply.
    pub(super) fn convert_multipass_values(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        values: &mut Vec<u64>,
    ) -> u64 {
        symbols.clear();
        values.clear();
        symbols.reserve(sequence.len());
        values.reserve(sequence.len());
        let mut sink = self.make_sink(MultipassValuesSink {
            symbols,
            values,
            lowest_merge: u64::MAX,
        });
        self.convert(sequence, &mut sink);
        sink.mode.lowest_merge
    }

    /// Converts one pretoken to symbols plus the value of each adjacent pair, for `merge_refresh`.
    pub(super) fn convert_refresh(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        values: &mut Vec<u64>,
    ) {
        symbols.clear();
        values.clear();
        symbols.reserve(sequence.len());
        values.reserve(sequence.len());
        let mut sink = self.make_sink(RefreshSink { symbols, values });
        self.convert(sequence, &mut sink);
    }

    /// Converts one pretoken to pair entries and cold queue keys for the hot/cold queue.
    ///
    /// A pretoken of fewer than two symbols has no pairs and so no entries; its single symbol is
    /// left in `symbols` instead, and the queue engine sees an empty entry list.
    pub(super) fn convert_queue(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        scratch: &mut QueueScratch,
    ) {
        let QueueScratch { entries, queue, .. } = scratch;
        symbols.clear();
        entries.clear();
        // a word never has more symbols than bytes, so one reserve covers every push
        entries.reserve(sequence.len());
        queue.clear(sequence.len());
        let mut sink = self.make_sink(QueueSink { entries, queue });
        self.convert(sequence, &mut sink);
        let last = sink.previous_symbol;
        match entries.last_mut() {
            Some(entry) => entry.right_pair_index = u32::MAX, // NONE: nothing right of the final pair
            None if last != NO_SYMBOL => symbols.push(last),
            None => {}
        }
    }

    fn convert<M: SinkMode>(&self, sequence: &str, sink: &mut SymbolSink<M>) {
        if let Some(affixes) = &self.affixes {
            convert_affixed(
                &self.tables,
                &self.vocab,
                &self.atoms,
                affixes,
                sequence,
                sink,
            );
        } else {
            match &self.atoms {
                Atoms::Bytes => convert_bytes(&self.tables, sequence.as_bytes(), sink),
                Atoms::Chars { byte_fallback } => {
                    convert_chars(&self.tables, byte_fallback.as_ref(), sequence, sink)
                }
            }
        }
    }
}

fn convert_bytes<M: SinkMode>(tables: &BpeTables, bytes: &[u8], sink: &mut SymbolSink<M>) {
    let mut pos = 0usize;
    while pos < bytes.len() {
        // An ASCII character is exactly one symbol whether or not it folds, so this loop needs
        // no fold branch. `get` gives the bounds check and the byte in one step.
        while let Some(&ascii) = bytes.get(pos) {
            if ascii >= 0x80 {
                break;
            }
            match tables.fold.get_ascii(ascii) {
                NO_SYMBOL => sink.push_unknown(tables),
                symbol => sink.push_symbol(tables, symbol),
            }
            pos += 1;
        }
        if pos >= bytes.len() {
            break; // the run ran to the end rather than stopping on a lead byte
        }
        let lead = bytes.at(pos);
        let char_len = UTF8_LEN[lead as usize] as usize;
        let folded = tables.fold.get_bytes(bytes, pos, lead, char_len);
        if folded != NO_SYMBOL {
            sink.push_symbol(tables, folded);
        } else {
            sink.push_byte_symbols(tables, &tables.byte_internal, &bytes[pos..pos + char_len]);
        }
        pos += char_len;
    }
}

/// Character-level conversion, for models without a byte-level pretokenizer: every vocab token
/// of one character has a fold entry, so there is no byte decomposition to do here.
fn convert_chars<M: SinkMode>(
    tables: &BpeTables,
    byte_fallback: Option<&[u32; 256]>,
    sequence: &str,
    sink: &mut SymbolSink<M>,
) {
    let sequence_bytes = sequence.as_bytes();
    for (start, character) in sequence.char_indices() {
        let symbol = tables.fold.get_char(character);
        if symbol != NO_SYMBOL {
            sink.push_symbol(tables, symbol);
            continue;
        }
        match byte_fallback {
            Some(fallback) => {
                let atom = &sequence_bytes[start..start + character.len_utf8()];
                sink.push_byte_symbols(tables, fallback, atom);
            }
            None => sink.push_unknown(tables),
        }
    }
}

/// Slow path for models that decorate their atoms: `continuing_subword_prefix` on every atom but
/// the first, `end_of_word_suffix` on the last. An atom is a byte in a byte-level model, since its
/// words reach the model spelled one character per byte, and a character otherwise. The decorated
/// form is assembled in a stack buffer and looked up in the vocab, which costs a hash per atom --
/// these models are rare enough that it is not worth a second fold table to avoid it.
fn convert_affixed<M: SinkMode>(
    tables: &BpeTables,
    vocab: &BucketVocabStore,
    atoms: &Atoms,
    affixes: &Affixes,
    sequence: &str,
    sink: &mut SymbolSink<M>,
) {
    let sequence_bytes = sequence.as_bytes();
    let mut buffer = [0u8; AFFIX_BUF];
    let mut pos = 0;
    while pos < sequence_bytes.len() {
        let atom_len = match atoms {
            Atoms::Bytes => 1,
            Atoms::Chars { .. } => UTF8_LEN[sequence_bytes[pos] as usize] as usize,
        };
        let atom = &sequence_bytes[pos..pos + atom_len];
        let mut len = 0;
        if pos > 0 {
            // Inside the sequence: insert the continuing subword prefix
            len = affixes.prefix.len();
            buffer[..len].copy_from_slice(&affixes.prefix);
        }
        buffer[len..len + atom_len].copy_from_slice(atom);
        len += atom_len;
        pos += atom_len;

        if pos == sequence_bytes.len() {
            // We've reached the end of the sequence: insert the end of word suffix
            let suffix = &affixes.suffix;
            buffer[len..len + suffix.len()].copy_from_slice(suffix);
            len += suffix.len();
        }

        let decorated_atom = &buffer[..len];
        let symbol = vocab
            .get_bytes(decorated_atom)
            .and_then(|external| affixes.to_internal.get(external as usize).copied())
            .filter(|&symbol| symbol != NO_SYMBOL);
        if let Some(symbol) = symbol {
            sink.push_symbol(tables, symbol);
        } else {
            match atoms {
                Atoms::Chars {
                    byte_fallback: Some(fallback),
                } => {
                    // Byte fallback pushes the bytes of the _decorated_ atom
                    // Mimics the 0.23 behavior
                    sink.push_byte_symbols(tables, fallback, decorated_atom)
                }
                _ => sink.push_unknown(tables),
            }
        }
    }
}
