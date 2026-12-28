use std::{
    cell::Cell,
    mem::ManuallyDrop,
    ptr,
    sync::atomic::{AtomicPtr, Ordering},
};

use bitcannon::Span;

use crate::pipeline::{Model, ModelScratch, PreTokenizerScratch, Tokenize};

const SCRATCH_POOL_SIZE: usize = 256;

/// Longest text, in bytes, whose buffers a scratch keeps for the next one. The BPE merge queue alone
/// takes 32 bytes per byte of text.
pub(crate) const MAX_REUSED_LEN: usize = 1 << 16;

thread_local! {
    /// Per-thread slot hint, initialized to a monotonic id. Updated when taking or putting a Slot
    /// to a different index in the [`ScratchPool`].
    static SLOT_HINT: Cell<usize> = Cell::new(crate::utils::thread_index());
}

#[inline]
fn scratch_slot_hint() -> usize {
    SLOT_HINT.with(Cell::get)
}

#[inline]
fn set_scratch_slot_hint(slot: usize) {
    SLOT_HINT.with(|hint| hint.set(slot));
}

#[derive(Default)]
pub(crate) struct EncodeScratch {
    pub(crate) model: ModelScratch,
    pub(crate) split: PreTokenizerScratch,
    pub(crate) pre_tokens: Vec<Span>,
    /// The piece of text being encoded, after the piece normalizers.
    pub(crate) normalized_piece: String,
}

impl EncodeScratch {
    /// Frees the buffers that grow with the text. The word cache stays, and `BPE::merge_word` frees
    /// the merge queue.
    pub(crate) fn free_buffers(&mut self) {
        self.split = PreTokenizerScratch::default();
        self.pre_tokens = Vec::new();
        self.normalized_piece = String::new();
        if let ModelScratch::BPE(bpe) = &mut self.model {
            bpe.symbols = Vec::new();
        }
    }
}

/// Bounded, lock-free pool of [`EncodeScratch`] buffers
///
/// Retains at most `N` [`EncodeScratch`] buffers even under contention and oversubscription,
/// dropping extra ones on `put`. Sharding avoids contention on high-core-count CPUs
/// (https://github.com/huggingface/tokenizers/pull/2365), and being lock-free makes it fork-safe.
pub(super) struct ScratchPool<const N: usize = SCRATCH_POOL_SIZE> {
    slots: Box<[Slot; N]>,
}

impl<const N: usize> ScratchPool<N> {
    pub(super) fn new() -> Self {
        // Ensures `% N` strength-reduces to a bitwise `and` with no division.
        const {
            assert!(
                N > 0 && N.is_power_of_two(),
                "ScratchPool slot count N must be a non-zero power of two"
            );
        }
        let slots = (0..N)
            .map(|_| Slot::empty())
            .collect::<Box<[Slot]>>()
            .try_into()
            .unwrap_or_else(|_| unreachable!("allocated exactly N slots"));
        Self { slots }
    }

    /// Borrows a scratch buffer from the pool, returning it on drop.
    pub(super) fn get<'a>(&'a self, model: &Model) -> ScratchGuard<'a, N> {
        self.get_with(|| EncodeScratch {
            model: model.init_scratch(),
            split: PreTokenizerScratch::default(),
            pre_tokens: Vec::new(),
            normalized_piece: String::new(),
        })
    }

    fn get_with<'a>(&'a self, init: impl FnOnce() -> EncodeScratch) -> ScratchGuard<'a, N> {
        let initial_slot = scratch_slot_hint() % N;
        let (scratch, slot) = self
            .take(initial_slot)
            .unwrap_or_else(|| (Box::new(init()), initial_slot));
        ScratchGuard {
            scratch: ManuallyDrop::new(scratch),
            pool: self,
            slot,
        }
    }

    fn take(&self, initial_slot: usize) -> Option<(Box<EncodeScratch>, usize)> {
        let initial_slot = initial_slot % N;
        for step in 0..N {
            let idx = (initial_slot + step) % N;
            if let Some(scratch) = self.slots[idx].try_take() {
                if step > 0 {
                    set_scratch_slot_hint(idx);
                }
                return Some((scratch, idx));
            }
        }
        None
    }

    fn put(&self, initial_slot: usize, mut scratch: Box<EncodeScratch>) {
        let initial_slot = initial_slot % N;
        for step in 0..N {
            let idx = (initial_slot + step) % N;
            scratch = match self.slots[idx].try_put(scratch) {
                Ok(()) => {
                    if step > 0 {
                        set_scratch_slot_hint(idx);
                    }
                    return;
                }
                Err(scratch) => scratch,
            };
        }

        // Pool is full: drop the `scratch`
    }
}
#[cfg(test)]
impl<const N: usize> ScratchPool<N> {
    fn len(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| !slot.0.load(Ordering::Relaxed).is_null())
            .count()
    }
}

/// RAII handle to a pooled `Box<EncodeScratch>`; returns it to [`ScratchPool`] on drop.
pub(super) struct ScratchGuard<'a, const N: usize = SCRATCH_POOL_SIZE> {
    scratch: ManuallyDrop<Box<EncodeScratch>>,
    pool: &'a ScratchPool<N>,
    slot: usize,
}

impl<const N: usize> Drop for ScratchGuard<'_, N> {
    fn drop(&mut self) {
        // SAFETY: `Drop::drop` runs at most once, and `self.scratch` is never read again.
        let scratch = unsafe { ManuallyDrop::take(&mut self.scratch) };
        self.pool.put(self.slot, scratch);
    }
}

impl<const N: usize> std::ops::Deref for ScratchGuard<'_, N> {
    type Target = EncodeScratch;
    fn deref(&self) -> &EncodeScratch {
        &self.scratch
    }
}

impl<const N: usize> std::ops::DerefMut for ScratchGuard<'_, N> {
    fn deref_mut(&mut self) -> &mut EncodeScratch {
        &mut self.scratch
    }
}

/// A single slot holding an optional boxed [`EncodeScratch`].
///
/// `EncodeScratch` is ~400 B and `std` has no `AtomicOptionBox`, so we store a raw pointer for
/// 1-instruction lock-free transfer and read-only `load(Relaxed)` checks. Aligned to 128 bytes
/// for Apple Silicon cache lines and x86-64 adjacent-line prefetching.
#[repr(align(128))]
struct Slot(AtomicPtr<EncodeScratch>);

impl Slot {
    const fn empty() -> Self {
        Self(AtomicPtr::new(ptr::null_mut()))
    }

    /// Try to take an EncodeScratch from this slot, returns `None` if the slot is empty
    #[inline]
    fn try_take(&self) -> Option<Box<EncodeScratch>> {
        // This load with Relaxed ordering is read-only and does not require the executing CPU core
        // to claim the cache line for write. This way, concurrent threads can probe for occupied slots
        // without cache lines bouncing from core to core.
        if self.0.load(Ordering::Relaxed).is_null() {
            return None;
        }
        let ptr = self.0.swap(ptr::null_mut(), Ordering::Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: Non-null pointers stored in a slot always come from `Box::into_raw` with a `Release`
        // store and unique ownership; our `Acquire` swap synchronizes-with it and takes ownership.
        Some(unsafe { Box::from_raw(ptr) })
    }

    /// Attempts to store `scratch` if this slot is empty, returning it back on failure.
    #[inline]
    fn try_put(&self, scratch: Box<EncodeScratch>) -> Result<(), Box<EncodeScratch>> {
        // This load with Relaxed ordering is read-only and does not require the executing CPU core
        // to claim the cache line for write. This way, concurrent threads can probe for empty slots
        // without cache lines bouncing from core to core.
        if !self.0.load(Ordering::Relaxed).is_null() {
            return Err(scratch);
        }
        let ptr = Box::into_raw(scratch);
        if self
            .0
            .compare_exchange(ptr::null_mut(), ptr, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            Ok(())
        } else {
            // SAFETY: compare_exchange failed, so we still hold exclusive ownership of `ptr`
            Err(unsafe { Box::from_raw(ptr) })
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let ptr = *self.0.get_mut();
        if !ptr.is_null() {
            // SAFETY: `&mut self` grants exclusive access; non-null pointers are uniquely owned.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

// SAFETY: Slots transfer unique ownership of `Box<EncodeScratch>` across threads, and
// `EncodeScratch` is `Send` (checked below).
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<EncodeScratch>();
    assert!(std::mem::size_of::<Slot>() == 128);
    assert!(std::mem::align_of::<Slot>() == 128);
};

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeSet;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::models::bpe::BPE;
    use crate::pipeline::{EncodeOptions, Model, PostProcessor, PreTokenizer, Tokenizer};
    use crate::pre_tokenizers::sequence::Sequence;
    use crate::pre_tokenizers::whitespace::Whitespace;
    use crate::vocab::bucket_added_vocabulary::AddedVocabulary as BucketAddedVocabulary;

    fn hello_bpe() -> BPE {
        use crate::models::bpe::{BpeConfig, Merges, Vocab};

        let vocab: Vocab = [
            ("h", 0u32),
            ("e", 1),
            ("l", 2),
            ("o", 3),
            ("he", 4),
            ("hel", 5),
            ("hell", 6),
            ("hello", 7),
        ]
        .into_iter()
        .map(|(s, i)| (s.to_string(), i))
        .collect();
        let merges: Merges = vec![
            ("h".to_string(), "e".to_string()),
            ("he".to_string(), "l".to_string()),
            ("hel".to_string(), "l".to_string()),
            ("hell".to_string(), "o".to_string()),
        ];
        BPE::from_config(BpeConfig {
            vocab,
            merges,
            ..BpeConfig::default()
        })
        .unwrap()
    }

    fn hello_pipeline_with(pre_tokenizer: PreTokenizer) -> Tokenizer {
        Tokenizer::from_parts(
            BucketAddedVocabulary::new(),
            Vec::new(),
            None,
            pre_tokenizer,
            Model::BPE(hello_bpe()),
            PostProcessor::default(),
            None,
            Default::default(),
            None,
            None,
        )
    }

    fn hello_pipeline() -> Tokenizer {
        hello_pipeline_with(PreTokenizer::None)
    }

    fn hello_pipeline_split_on_words() -> Tokenizer {
        hello_pipeline_with(PreTokenizer::Whitespace(Whitespace))
    }

    fn hello_pipeline_sequence() -> Tokenizer {
        use crate::pre_tokenizers::digits::Digits;
        use crate::pre_tokenizers::whitespace::WhitespaceSplit;

        hello_pipeline_with(PreTokenizer::Sequence(Sequence::new(vec![
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            PreTokenizer::Digits(Digits::default()),
        ])))
    }

    fn counting_init(built: &AtomicUsize) -> EncodeScratch {
        built.fetch_add(1, Ordering::Relaxed);
        EncodeScratch::default()
    }

    #[test]
    fn builds_one_scratch_and_reuses_it() {
        let pool: ScratchPool = ScratchPool::new();
        let built = Cell::new(0);

        for _ in 0..1000 {
            drop(pool.get_with(|| {
                built.set(built.get() + 1);
                EncodeScratch::default()
            }));
        }

        assert_eq!(built.get(), 1);
    }

    #[test]
    fn keeps_at_most_one_scratch_per_concurrent_holder() {
        let pool: ScratchPool = ScratchPool::new();
        let built = AtomicUsize::new(0);

        let threads = 64;
        let all_holding = Barrier::new(threads);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let scratch = pool.get_with(|| counting_init(&built));
                    all_holding.wait();
                    drop(scratch);
                });
            }
        });
        let after_burst = pool.len();
        assert!(
            after_burst <= threads && after_burst <= SCRATCH_POOL_SIZE,
            "{after_burst} scratches kept for {threads} threads ({SCRATCH_POOL_SIZE} slots)"
        );

        drop(pool.get_with(|| counting_init(&built)));
        assert_eq!(
            built.load(Ordering::Relaxed),
            threads,
            "the pool built a fresh scratch while it had {after_burst} to hand out"
        );
    }

    #[test]
    fn overflow_scratches_are_dropped_when_pool_is_full() {
        const SLOTS: usize = 16;
        let pool = ScratchPool::<SLOTS>::new();
        let built = AtomicUsize::new(0);
        let threads = SLOTS * 3;
        let all_holding = Barrier::new(threads);

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let scratch = pool.get_with(|| counting_init(&built));
                    all_holding.wait();
                    drop(scratch);
                });
            }
        });

        assert_eq!(built.load(Ordering::Relaxed), threads);
        assert_eq!(
            pool.len(),
            SLOTS,
            "pool retained {} scratches for {SLOTS} slots",
            pool.len()
        );
    }

    #[test]
    fn high_contention_oversubscription_stays_strictly_bounded() {
        let compact = ScratchPool::<8>::new();
        let compact_threads = 32;
        let compact_start = Barrier::new(compact_threads);
        std::thread::scope(|scope| {
            for _ in 0..compact_threads {
                scope.spawn(|| {
                    compact_start.wait();
                    for i in 0..1000 {
                        let mut guard = compact.get_with(EncodeScratch::default);
                        guard
                            .normalized_piece
                            .push(char::from(b'a' + (i % 26) as u8));
                        drop(guard);
                    }
                });
            }
        });
        assert!(
            compact.len() <= 8,
            "compact pool exceeded bound: {} > 8",
            compact.len()
        );

        let pool = ScratchPool::<64>::new();
        let threads = 64 * 4;
        let start = Barrier::new(threads);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    start.wait();
                    for _ in 0..200 {
                        drop(pool.get_with(EncodeScratch::default));
                    }
                });
            }
        });
        assert!(
            pool.len() <= 64,
            "64-slot pool exceeded bound: {} > 64",
            pool.len()
        );
    }

    #[test]
    fn colliding_threads_self_heal_to_distinct_slots() {
        let pool = ScratchPool::<16>::new();
        let threads = 8;
        let all_holding = Barrier::new(threads);
        let final_hints = std::sync::Mutex::new(BTreeSet::new());

        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    set_scratch_slot_hint(0);
                    let guard = pool.get_with(EncodeScratch::default);
                    all_holding.wait();
                    drop(guard);
                    final_hints.lock().unwrap().insert(scratch_slot_hint() % 16);
                });
            }
        });

        let distinct = final_hints.into_inner().unwrap().len();
        assert_eq!(
            distinct, threads,
            "expected {threads} colliding threads to spread to {threads} distinct hints, got {distinct}"
        );
        assert_eq!(pool.len(), threads);
    }

    #[test]
    fn large_pool_addresses_slots_past_min_count() {
        let pool = ScratchPool::<128>::new();
        let high_slot = 100;
        let saved = scratch_slot_hint();
        set_scratch_slot_hint(high_slot);
        drop(pool.get_with(EncodeScratch::default));
        set_scratch_slot_hint(saved);

        assert_eq!(pool.len(), 1);
        assert!(
            !pool.slots[high_slot].0.load(Ordering::Relaxed).is_null(),
            "expected scratch to land in slot {high_slot}"
        );
    }

    #[test]
    fn an_empty_slot_takes_from_another_instead_of_building() {
        let pool: ScratchPool = ScratchPool::new();
        let built = AtomicUsize::new(0);

        drop(pool.get_with(|| counting_init(&built)));
        assert_eq!(pool.len(), 1, "the scratch did not come back to the pool");

        let elsewhere = (scratch_slot_hint() + 1) % SCRATCH_POOL_SIZE;
        assert!(
            pool.take(elsewhere).is_some(),
            "an empty slot did not take the scratch another slot held"
        );
        assert_eq!(
            pool.len(),
            0,
            "the scratch was handed out and is still in the pool"
        );
    }

    #[test]
    fn a_panicking_holder_still_returns_its_scratch() {
        let pool: ScratchPool = ScratchPool::new();
        let built = AtomicUsize::new(0);

        let holder = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scratch = pool.get_with(|| counting_init(&built));
            panic!("encode blew up while holding a scratch");
        }));
        assert!(holder.is_err(), "the holder was supposed to panic");

        drop(pool.get_with(|| counting_init(&built)));
        assert_eq!(
            built.load(Ordering::Relaxed),
            1,
            "the panicking holder's scratch never made it back to the pool"
        );
    }

    #[derive(Debug, PartialEq)]
    struct Buffers {
        pre_tokens: (usize, usize),
        symbols: (usize, usize),
    }

    fn pooled_buffers(pipeline: &Tokenizer) -> Buffers {
        let scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        let ModelScratch::BPE(bpe) = &scratch.model else {
            panic!("a BPE pipeline encodes with a BPE scratch");
        };
        Buffers {
            pre_tokens: (
                scratch.pre_tokens.as_ptr() as usize,
                scratch.pre_tokens.capacity(),
            ),
            symbols: (bpe.symbols.as_ptr() as usize, bpe.symbols.capacity()),
        }
    }

    // "helo " and not "hello ": a word in the vocab is answered by the fold, skipping merge
    // buffers and the word cache.
    #[test]
    fn a_warm_scratch_reuses_the_same_allocations() {
        let pipeline = hello_pipeline_split_on_words();
        let words = 50;
        let input = "helo ".repeat(words);

        pipeline
            .encode(input.as_str(), &EncodeOptions::no_specials())
            .wait()
            .unwrap();
        pipeline
            .encode(input.as_str(), &EncodeOptions::no_specials())
            .wait()
            .unwrap();
        let warm = pooled_buffers(&pipeline);
        assert!(
            warm.pre_tokens.1 >= words && warm.symbols.1 > 0,
            "the encodes left buffers this test cannot compare: {warm:?}"
        );

        pipeline
            .encode(input.as_str(), &EncodeOptions::no_specials())
            .wait()
            .unwrap();
        assert_eq!(
            pooled_buffers(&pipeline),
            warm,
            "a warm encode did not write into the buffers the pool handed it"
        );
    }

    fn pooled_span_buffers(pipeline: &Tokenizer) -> BTreeSet<usize> {
        let scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        let [first, second] = &scratch.split.pair;
        [&scratch.pre_tokens, first, second]
            .map(|spans| spans.as_ptr() as usize)
            .into_iter()
            .collect()
    }

    // `Sequence` rotates between `pre_tokens` and its two buffers, so assert the 3-buffer set stays
    // unchanged rather than comparing individual pointers.
    #[test]
    fn a_warm_sequence_reuses_the_same_span_buffers() {
        let pipeline = hello_pipeline_sequence();
        let input = "helo ".repeat(50);

        for _ in 0..4 {
            pipeline
                .encode(input.as_str(), &EncodeOptions::no_specials())
                .wait()
                .unwrap();
        }
        let warm = pooled_span_buffers(&pipeline);
        assert_eq!(warm.len(), 3, "expected 3 distinct allocated span buffers");

        pipeline
            .encode(input.as_str(), &EncodeOptions::no_specials())
            .wait()
            .unwrap();
        assert_eq!(
            pooled_span_buffers(&pipeline),
            warm,
            "a warm sequence encode allocated a span buffer instead of reusing the pooled ones"
        );
    }

    // A pooled scratch lives as long as the tokenizer, so it must not keep the buffers of a long text.
    #[test]
    fn a_long_text_frees_its_buffers() {
        let pipeline = hello_pipeline_sequence();
        let input = "o".repeat(4 * MAX_REUSED_LEN);
        pipeline
            .encode_into(&input, &EncodeOptions::no_specials(), &mut Vec::new())
            .unwrap();

        let scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        let ModelScratch::BPE(bpe) = &scratch.model else {
            panic!("a BPE pipeline encodes with a BPE scratch");
        };
        let [first, second] = &scratch.split.pair;
        assert_eq!(
            [&scratch.pre_tokens, first, second].map(Vec::capacity),
            [0; 3]
        );
        assert_eq!(bpe.symbols.capacity(), 0);
        assert_eq!(bpe.queue.entries.capacity(), 0);
    }

    // "helo" and not "hello": only words reaching the merge engine land in the word cache.
    #[test]
    fn the_word_cache_outlives_the_encode_call() {
        let pipeline = hello_pipeline();
        pipeline
            .encode("helo", &EncodeOptions::no_specials())
            .wait()
            .unwrap();

        let mut scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        let ModelScratch::BPE(bpe) = &mut scratch.model else {
            panic!("a BPE pipeline encodes with a BPE scratch");
        };
        let cache = bpe.word_cache.as_mut().expect("BPE encodes with a cache");
        assert_eq!(cache.lookup(b"helo").hit(), Some(&[5u32, 3][..]));
    }

    #[cfg(unix)]
    #[test]
    fn child_forked_while_its_slot_is_taken_reuses_its_scratch() {
        use crate::test_utils::in_forked_child;
        use std::sync::mpsc;

        let pool: ScratchPool = ScratchPool::new();
        let shard = scratch_slot_hint() % SCRATCH_POOL_SIZE;
        drop(pool.get_with(EncodeScratch::default));

        let (drained_tx, drained_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let pool = &pool;
            scope.spawn(move || {
                let _held = pool.take(shard).expect("expected seeded scratch");
                drained_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
            drained_rx.recv().unwrap();

            let child_ok = in_forked_child(|| {
                let built = AtomicUsize::new(0);
                drop(pool.get_with(|| counting_init(&built)));
                drop(pool.get_with(|| counting_init(&built)));
                i32::from(built.load(Ordering::Relaxed) != 1)
            });

            release_tx.send(()).unwrap();
            assert!(child_ok, "the child hung, or built a second scratch");
        });
    }
}
