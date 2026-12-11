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
/// Each engine gets its own conversion loop, so it needs no per-symbol runtime mode check.
trait SinkMode {
    /// Records the looked-up value of the pair the last two symbols form.
    fn record_pair(&mut self, merge: u64, previous: u32, symbol: u32);
    /// Records the symbol itself.
    fn push_symbol(&mut self, symbol: u32, range: (usize, usize));
    /// A fused unknown covers this atom as well as the atom that first emitted it.
    fn extend_previous(&mut self, _end: usize) {}
}

/// The flat symbol array plus the lowest-ranked adjacent pair, which is the first merge multipass
/// applies.
struct MultipassSink<'a> {
    symbols: &'a mut Vec<u32>,
    lowest_merge: u64,
}

impl SinkMode for MultipassSink<'_> {
    #[inline(always)]
    fn record_pair(&mut self, merge: u64, _previous: u32, _symbol: u32) {
        self.lowest_merge = self.lowest_merge.min(merge);
    }

    #[inline(always)]
    fn push_symbol(&mut self, symbol: u32, _range: (usize, usize)) {
        self.symbols.push(symbol);
    }
}

/// The pair entries and cold queue keys, built as the symbols are produced, so the hot/cold queue
/// needs no intermediate array to read back.
struct QueueSink<'a, const OFFSETS: bool> {
    entries: &'a mut Vec<Entry>,
    queue: &'a mut MergeQueue,
    offsets: &'a mut Vec<(usize, usize)>,
}

impl<const OFFSETS: bool> SinkMode for QueueSink<'_, OFFSETS> {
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
    fn push_symbol(&mut self, _symbol: u32, range: (usize, usize)) {
        if OFFSETS {
            self.offsets.push(range);
        }
    }
    #[inline(always)]
    fn extend_previous(&mut self, end: usize) {
        if OFFSETS {
            self.offsets.last_mut().unwrap().1 = end;
        }
    }
}

/// Feeds each converted symbol to the [`SinkMode`], with its pair looked up exactly once: both
/// engines want that same value, multipass for the minimum and the queue for the pair's rank and
/// product.
struct SymbolSink<M> {
    mode: M,
    previous_symbol: u32,
    unk: Option<Unk>,
    /// True when the last symbol came from [`SymbolSink::push_unknown`], so [`Unk::fuse`] can merge
    /// the next one into it.
    previous_is_unk: bool,
}

impl<M: SinkMode> SymbolSink<M> {
    /// Called when an atom maps to no symbol.
    /// Depending on the model's config, this can push the symbol for the `unk` token,
    /// or do nothing.
    /// It maintains necessary state to fuse contiguous unk token spans.
    fn push_unknown(&mut self, tables: &BpeTables, range: (usize, usize)) {
        let Some(unk) = self.unk else {
            return;
        };
        if unk.fuse && self.previous_is_unk {
            self.mode.extend_previous(range.1);
        } else {
            self.push_symbol(tables, unk.symbol, range);
        }
        self.previous_is_unk = true;
    }

    /// Push a symbol in the sink.
    // inlining here is very important!!!
    #[inline(always)]
    fn push_symbol(&mut self, tables: &BpeTables, symbol: u32, range: (usize, usize)) {
        if self.previous_symbol != NO_SYMBOL {
            let merge = tables.get_value(&self.previous_symbol, &symbol);
            self.mode.record_pair(merge, self.previous_symbol, symbol);
        }
        self.previous_symbol = symbol;
        self.previous_is_unk = false;
        self.mode.push_symbol(symbol, range);
    }

    /// Maps each byte of `bytes` to a symbol via `bytes_symbol`, and pushes the result.
    /// Defers to [`push_symbol`] or [`push_unknown`].
    #[inline(always)]
    fn push_byte_symbols(
        &mut self,
        tables: &BpeTables,
        byte_symbols: &[u32; 256],
        bytes: &[u8],
        source_range: impl Fn(usize) -> (usize, usize),
    ) {
        for (offset, &byte) in bytes.iter().enumerate() {
            let range = source_range(offset);
            match byte_symbols.at(byte as usize) {
                NO_SYMBOL => self.push_unknown(tables, range),
                symbol => self.push_symbol(tables, symbol, range),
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

    /// Converts one pretoken to internal IDs, returning the lowest-ranked adjacent pair,
    /// `u64::MAX` when no pair merges.
    pub(super) fn convert_multipass(&self, sequence: &str, symbols: &mut Vec<u32>) -> u64 {
        symbols.clear();
        // Reserve the usual case. Byte fallback can also emit affix bytes.
        symbols.reserve(sequence.len());
        let mut sink = self.make_sink(MultipassSink {
            symbols,
            lowest_merge: u64::MAX,
        });
        self.convert(sequence, &mut sink);
        sink.mode.lowest_merge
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
        self.convert_queue_impl::<false>(sequence, symbols, scratch, &mut Vec::new());
    }

    /// Also records the source range of each atom, in the order used to build the queue.
    pub(super) fn convert_queue_with_offsets(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        scratch: &mut QueueScratch,
        offsets: &mut Vec<(usize, usize)>,
    ) {
        offsets.reserve(sequence.len());
        self.convert_queue_impl::<true>(sequence, symbols, scratch, offsets);
    }

    fn convert_queue_impl<const OFFSETS: bool>(
        &self,
        sequence: &str,
        symbols: &mut Vec<u32>,
        scratch: &mut QueueScratch,
        offsets: &mut Vec<(usize, usize)>,
    ) {
        let QueueScratch { entries, queue } = scratch;
        symbols.clear();
        entries.clear();
        // Reserve the usual case. Byte fallback can also emit affix bytes.
        entries.reserve(sequence.len());
        queue.clear(sequence.len());
        let mut sink = self.make_sink(QueueSink::<OFFSETS> {
            entries,
            queue,
            offsets,
        });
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
                NO_SYMBOL => sink.push_unknown(tables, (pos, pos + 1)),
                symbol => sink.push_symbol(tables, symbol, (pos, pos + 1)),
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
            sink.push_symbol(tables, folded, (pos, pos + char_len));
        } else {
            sink.push_byte_symbols(
                tables,
                &tables.byte_internal,
                &bytes[pos..pos + char_len],
                |offset| (pos + offset, pos + offset + 1),
            );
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
        let end = start + character.len_utf8();
        let symbol = tables.fold.get_char(character);
        if symbol != NO_SYMBOL {
            sink.push_symbol(tables, symbol, (start, end));
            continue;
        }
        match byte_fallback {
            Some(fallback) => {
                let atom = &sequence_bytes[start..end];
                sink.push_byte_symbols(tables, fallback, atom, |offset| {
                    (start + offset, start + offset + 1)
                });
            }
            None => sink.push_unknown(tables, (start, end)),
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
        let start = pos;
        let atom = &sequence_bytes[start..start + atom_len];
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
            sink.push_symbol(tables, symbol, (start, pos));
        } else {
            match atoms {
                Atoms::Chars {
                    byte_fallback: Some(fallback),
                } => {
                    // Affix bytes are synthetic. Attribute the decorated atom's fallback
                    // tokens to the source of the atom, just as for a vocabulary match.
                    sink.push_byte_symbols(tables, fallback, decorated_atom, |_| (start, pos))
                }
                _ => sink.push_unknown(tables, (start, pos)),
            }
        }
    }
}
