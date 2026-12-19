use std::{
    mem,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use bitcannon::Span;

use crate::pipeline::{Model, ModelScratch, PreTokenizerScratch, Tokenize};

#[derive(Default)]
pub(crate) struct EncodeScratch {
    pub(crate) model: ModelScratch,
    pub(crate) split: PreTokenizerScratch,
    pub(crate) pre_tokens: Vec<Span>,
    /// The piece of text being encoded, after the piece normalizers.
    pub(crate) normalized_piece: String,
}

/// How many independent sub-pools the scratch pool keeps.
const SCRATCH_SHARDS: usize = 64;

/// A stable per-thread sub-pool index, assigned once on first use.
fn scratch_shard() -> usize {
    static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) % SCRATCH_SHARDS;
    }
    SHARD.with(|shard| *shard)
}

/// A pool of [`ModelScratch`], split into [`SCRATCH_SHARDS`] independent sub-pools.
///
/// Sharding the thread pool considerably reduces contention on machines with a very high number of threads (NVIDIA Vera, Intel GNR, AMD Turin) - see https://github.com/huggingface/tokenizers/pull/2365
///
/// When calling [`Tokenizer::encode`], an instance of [`ModelScratch`] is taken out of this pool
/// and given to the tokenizer. When the encoding is done, the scratch buffer is returned to the pool and can be
/// reused by later calls.
///
/// The reusability matters because the scratch buffer may hold cache structures which are more useful when reused,
/// and less importantly it saves an extra allocation for an fresh buffer every time.
pub(super) struct ScratchPool(Box<[SubPool]>);

/// One sub-pool, and the counts that keep it from growing past what its threads use.
///
/// A take skips a busy sub-pool, so it can miss a pooled scratch and build another. Keeping every
/// such scratch would grow the pool on each contended call, so a sub-pool's threads keep no more
/// scratches than the most of them that ever held one at once. The counts are per sub-pool, as the
/// lock is: an encode touches only its own sub-pool's cache line.
#[repr(align(128))]
struct SubPool {
    scratches: Mutex<Vec<EncodeScratch>>,
    /// Scratches this sub-pool's threads hold right now.
    holders: AtomicUsize,
    /// The most scratches this sub-pool's threads ever held at once.
    peak_holders: AtomicUsize,
    /// Scratches this sub-pool's threads built and did not drop, wherever they are now.
    live: AtomicUsize,
}

impl SubPool {
    fn new() -> Self {
        Self {
            scratches: Mutex::new(Vec::new()),
            holders: AtomicUsize::new(0),
            peak_holders: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
        }
    }

    fn hold(&self) {
        let holders = self.holders.fetch_add(1, Ordering::Relaxed) + 1;
        if holders > self.peak_holders.load(Ordering::Relaxed) {
            self.peak_holders.fetch_max(holders, Ordering::Relaxed);
        }
    }

    /// Counts one fewer live scratch, unless the count is already 0. A scratch built by one
    /// sub-pool's thread can be dropped by another's, so one count can reach 0 before its own
    /// scratches are gone.
    fn forget_one(&self) {
        let _ = self
            .live
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                live.checked_sub(1)
            });
    }

    /// Counts a returned scratch as dropped if this sub-pool's threads have more live scratches
    /// than they ever held at once.
    fn drop_if_surplus(&self) -> bool {
        let peak = self.peak_holders.load(Ordering::Relaxed);
        self.live
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                (live > peak).then(|| live - 1)
            })
            .is_ok()
    }
}

impl ScratchPool {
    pub(crate) fn new() -> Self {
        Self((0..SCRATCH_SHARDS).map(|_| SubPool::new()).collect())
    }

    /// Get a scratch buffer from the pool, wrapped in a [`ScratchGuard`].
    /// When the [`ScratchGuard`] gets dropped, the scratch buffer is pushed back to the pool.
    pub(crate) fn get<'a>(&'a self, model: &Model) -> ScratchGuard<'a> {
        self.get_with(|| EncodeScratch {
            model: model.init_scratch(),
            split: PreTokenizerScratch::default(),
            pre_tokens: Vec::new(),
            normalized_piece: String::new(),
        })
    }

    pub(crate) fn get_with<'a>(&'a self, init: impl FnOnce() -> EncodeScratch) -> ScratchGuard<'a> {
        let shard = scratch_shard();
        let own = &self.0[shard];
        own.hold();
        let scratch = self.take(shard).unwrap_or_else(|| {
            own.live.fetch_add(1, Ordering::Relaxed);
            init()
        });
        ScratchGuard {
            scratch,
            pool: self,
            shard,
        }
    }

    /// Takes a scratch from the sub-pool `own`, or else from the first other one that has one.
    ///
    /// Never waits on a lock: a busy sub-pool is skipped. In a forked child, a sub-pool locked by
    /// a thread the fork didn't copy stays locked forever.
    fn take(&self, own: usize) -> Option<EncodeScratch> {
        for step in 0..SCRATCH_SHARDS {
            let shard = (own + step) % SCRATCH_SHARDS;
            let Ok(mut scratches) = self.0[shard].scratches.try_lock() else {
                continue;
            };
            if let Some(scratch) = scratches.pop() {
                return Some(scratch);
            }
        }
        None
    }

    /// Returns a scratch to the sub-pool `own`, or else to the first other one that is free.
    ///
    /// Never waits on a lock, like [`Self::take`]. Drops the scratch if every sub-pool is busy, or
    /// if `own`'s threads already have a scratch for the most of them that ever held one at once.
    fn put(&self, own: usize, scratch: EncodeScratch) {
        if self.0[own].drop_if_surplus() {
            return;
        }
        for step in 0..SCRATCH_SHARDS {
            let shard = (own + step) % SCRATCH_SHARDS;
            if let Ok(mut scratches) = self.0[shard].scratches.try_lock() {
                scratches.push(scratch);
                return;
            }
        }
        self.0[own].forget_one();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        use std::sync::PoisonError;
        self.0
            .iter()
            .map(|shard| {
                shard
                    .scratches
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .len()
            })
            .sum()
    }
}

/// A wrapper around [`ModelScratch`].
/// Implements [`Deref`] and [`DerefMut`], so it behaves as [`ModelScratch`].
///
/// When it gets dropped, it pushes [`Self::scratch`] back into the shared [`Self::pool`] so it can
/// get reused by a later call to [`Tokenizer::encode`].
///
pub(super) struct ScratchGuard<'a> {
    scratch: EncodeScratch,
    pool: &'a ScratchPool,
    /// Which sub-pool to return the scratch to; a borrowed scratch stays with the borrower.
    shard: usize,
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        // Steals the scratch buffer from self, replaces it with ModelScratch::default()
        let scratch = mem::take(&mut self.scratch);
        self.pool.put(self.shard, scratch);
        self.pool.0[self.shard]
            .holders
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl std::ops::Deref for ScratchGuard<'_> {
    type Target = EncodeScratch;
    fn deref(&self) -> &EncodeScratch {
        &self.scratch
    }
}

impl std::ops::DerefMut for ScratchGuard<'_> {
    fn deref_mut(&mut self) -> &mut EncodeScratch {
        &mut self.scratch
    }
}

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

    /// A BPE model that merges "hello" into the single id 7.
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

    /// Assembled through `from_parts` rather than from a `Tokenizer`: the config layer lives in
    /// `tk-convert` now, and the scratch pool does not care which reader filled the parts.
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

    /// The same model, with a pre-tokenizer that cuts one span per word. A pipeline with no
    /// pre-tokenizer leaves the whole chunk as a single span, which barely exercises
    /// [`EncodeScratch::pre_tokens`].
    fn hello_pipeline_split_on_words() -> Tokenizer {
        hello_pipeline_with(PreTokenizer::Whitespace(Whitespace))
    }

    /// The same model, with a `Sequence` of two real children: the shape that runs
    /// [`Sequence`]'s child loop, where a single child or a recognized deepseek
    /// composition would take a fast path above it instead.
    fn hello_pipeline_sequence() -> Tokenizer {
        use crate::pre_tokenizers::digits::Digits;
        use crate::pre_tokenizers::whitespace::WhitespaceSplit;

        hello_pipeline_with(PreTokenizer::Sequence(Sequence::new(vec![
            PreTokenizer::WhitespaceSplit(WhitespaceSplit),
            PreTokenizer::Digits(Digits::default()),
        ])))
    }

    /// Builds a default scratch and counts the call, for the tests that assert the pool reuses
    /// what it has instead of building.
    fn counting_init(built: &AtomicUsize) -> EncodeScratch {
        built.fetch_add(1, Ordering::Relaxed);
        EncodeScratch::default()
    }

    // Reusing scratches is the whole point of the pool, so one caller coming back a thousand
    // times must keep getting the one scratch the first call built.
    #[test]
    fn builds_one_scratch_and_reuses_it() {
        let pool = ScratchPool::new();
        let built = Cell::new(0);

        for _ in 0..1000 {
            drop(pool.get_with(|| {
                built.set(built.get() + 1);
                EncodeScratch::default()
            }));
        }

        assert_eq!(built.get(), 1);
    }

    // N callers holding at once need N scratches, and the pool must keep no more than that: it is
    // there to hand scratches back out, not to grow. The barrier makes all N hold before any of
    // them drops, so all N really are live at the same time.
    #[test]
    fn keeps_at_most_one_scratch_per_concurrent_holder() {
        let pool = ScratchPool::new();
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
            after_burst <= threads,
            "{after_burst} scratches kept for {threads} threads"
        );

        drop(pool.get_with(|| counting_init(&built)));
        assert_eq!(
            built.load(Ordering::Relaxed),
            threads,
            "the pool built a fresh scratch while it had {after_burst} to hand out"
        );
    }

    // Sharding must not turn "the pool has a scratch" into "this thread has none". A thread whose
    // own sub-pool is empty has to take one that exists somewhere else rather than build, or a pool
    // serving threads that come and go would allocate alongside the scratches it is already
    // holding. Driven through `take` rather than through a second thread on purpose:
    // sub-pool indices come from a counter shared with every other test in the binary, so which
    // index a spawned thread lands on is not something a test can pin down.
    #[test]
    fn an_empty_sub_pool_takes_from_another_instead_of_building() {
        let pool = ScratchPool::new();
        let built = AtomicUsize::new(0);

        drop(pool.get_with(|| counting_init(&built)));
        assert_eq!(pool.len(), 1, "the scratch did not come back to the pool");

        let elsewhere = (scratch_shard() + 1) % SCRATCH_SHARDS;
        assert!(
            pool.take(elsewhere).is_some(),
            "a sub-pool with nothing in it did not find the scratch another one held"
        );
        assert_eq!(
            pool.len(),
            0,
            "the scratch was handed out and is still in the pool"
        );
    }

    // A take that finds its own sub-pool busy misses the scratch pooled there and builds another.
    // Two threads on one sub-pool hit that on most calls, and keeping each of those scratches grew
    // the pool, and the process, without bound (#2908). Locking the sub-pool here stands in for
    // the other thread holding it while it takes or returns.
    #[test]
    fn a_scratch_built_past_a_busy_sub_pool_is_not_kept() {
        let pool = ScratchPool::new();
        let built = AtomicUsize::new(0);
        drop(pool.get_with(|| counting_init(&built)));

        let shard = scratch_shard();
        for _ in 0..100 {
            let busy = pool.0[shard].scratches.lock().unwrap();
            let scratch = pool.get_with(|| counting_init(&built));
            drop(busy);
            drop(scratch);
        }

        assert_eq!(
            built.load(Ordering::Relaxed),
            101,
            "the busy sub-pool did not make the take miss"
        );
        assert_eq!(
            pool.len(),
            1,
            "a pool that never had more than one holder at once kept extra scratches"
        );
    }

    // `Drop` runs while a panic unwinds, so an encode that blows up half way through still hands
    // its scratch back rather than taking it with it.
    //
    // The panic message on stderr during this test is the one raised here on purpose.
    #[test]
    fn a_panicking_holder_still_returns_its_scratch() {
        let pool = ScratchPool::new();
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

    // ScratchGuard::drop moves the scratch to the pool with mem::take, which leaves a default
    // EncodeScratch, holding the None model variant, behind in the guard. The pool must end up
    // holding the scratch the model used: if the default leftover were pushed instead, the pool
    // would still count one scratch, and the next encode would take it and panic in
    // Model::tokenize.
    #[test]
    fn the_pool_gets_back_the_used_scratch_not_the_none_leftover() {
        let pipeline = hello_pipeline();
        pipeline
            .encode("hello", &EncodeOptions::no_specials())
            .wait()
            .unwrap();
        assert_eq!(pipeline.inner.scratch_pool.len(), 1);
        let scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        assert!(
            matches!(scratch.model, ModelScratch::BPE(_)),
            "the pooled scratch is not the BPE scratch the model used"
        );
    }

    /// Where the buffers of the pooled scratch live, and how much room each has. The capacities
    /// are what keep the addresses honest: a `Vec` that never allocated owns no buffer, and every
    /// one of those reports the same dangling address.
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

    // What pooling buys is the allocation the previous call already made, for the pre-token spans
    // as much as for the model's own buffers. A warm scratch must therefore come back with the
    // same buffers, not merely with buffers large enough: an address moves when a `Vec`
    // reallocates, so this catches a call that replaces or regrows what the last one left.
    //
    // "helo " and not "hello ": a word that is itself a vocabulary entry is answered by the fold,
    // and the merge engines that write the symbols never run.
    #[test]
    fn a_warm_scratch_reuses_the_same_allocations() {
        let pipeline = hello_pipeline_split_on_words();
        let words = 50;
        let input = "helo ".repeat(words);

        // The first encode grows the buffers to what this input needs, the second runs inside
        // them. Anything from there on has nothing left to grow.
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

    /// The addresses of the three span buffers a sequence encode rotates between.
    fn pooled_span_buffers(pipeline: &Tokenizer) -> BTreeSet<usize> {
        let scratch = pipeline.inner.scratch_pool.get(&pipeline.inner.model);
        let [first, second] = &scratch.split.pair;
        [&scratch.pre_tokens, first, second]
            .map(|spans| spans.as_ptr() as usize)
            .into_iter()
            .collect()
    }

    // `Sequence` swaps its two buffers with `pre_tokens` rather than copying out of them,
    // so no one buffer keeps the same allocation from call to call and the per-buffer comparison
    // above would not hold here. What must hold is that the three allocations a warm pipeline
    // rotates are still the three it uses: a call that allocated a fresh buffer instead of taking
    // the pooled one would show an address the warm set does not have.
    #[test]
    fn a_warm_sequence_reuses_the_same_span_buffers() {
        let pipeline = hello_pipeline_sequence();
        let input = "helo ".repeat(50);

        // The buffers rotate, so they take a few encodes to all have been grown once.
        for _ in 0..4 {
            pipeline
                .encode(input.as_str(), &EncodeOptions::no_specials())
                .wait()
                .unwrap();
        }
        let warm = pooled_span_buffers(&pipeline);
        assert_eq!(
            warm.len(),
            3,
            "the encodes left buffers this test cannot compare: a `Vec` that never allocated \
             reports the same dangling address as every other one, so a set smaller than three \
             is comparing addresses that prove nothing"
        );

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

    // A scratch coming back out of the pool has to still know the words of the last
    // encode: a cache emptied between calls would never hit.
    //
    // "helo" and not "hello": a whole word that is itself a vocabulary entry is answered
    // by the fold in one probe, before the cache is ever consulted, so it would never be
    // stored. Only words that reach the merge engines land in the cache.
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

    /// A thread the fork didn't copy may hold this thread's sub-pool lock, and it never unlocks
    /// in the child. The child must still encode, and still reuse its scratch.
    #[cfg(unix)]
    #[test]
    fn child_forked_while_its_sub_pool_is_locked_reuses_its_scratch() {
        use crate::test_utils::in_forked_child;
        use std::sync::mpsc;

        let pool = ScratchPool::new();
        let shard = scratch_shard();
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let pool = &pool;
            scope.spawn(move || {
                let _held = pool.0[shard].scratches.lock().unwrap();
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
            locked_rx.recv().unwrap();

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
