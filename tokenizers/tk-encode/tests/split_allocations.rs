use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tk_encode::SplitDelimiterBehavior;
use tk_encode::pipeline::{PreTokenize, PreTokenizerScratch, Span};
use tk_encode::pre_tokenizers::Split;

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> (usize, usize) {
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    (
        ALLOC_COUNT.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

#[test]
fn split_streams_without_intermediate_heap_allocations() {
    use SplitDelimiterBehavior::*;

    let text = "▁the▁quick▁brown▁fox▁jumps▁over▁the▁lazy▁dog▁▁".repeat(512);
    let space_text = " the quick brown fox jumps over the lazy dog  ".repeat(512);
    let mut scratch = PreTokenizerScratch::default();
    let mut out = Vec::<Span>::with_capacity(text.len());

    for (pat, sample) in [("▁", text.as_str()), (" ", space_text.as_str())] {
        for behavior in [
            Removed,
            Isolated,
            MergedWithPrevious,
            MergedWithNext,
            Contiguous,
        ] {
            for invert in [false, true] {
                let pretok = Split::new(pat, behavior, invert).unwrap();
                out.clear();
                let (allocs, bytes) = measure_allocs(|| {
                    pretok.pre_tokenize(sample, &mut scratch, &mut out).unwrap();
                });
                assert!(!out.is_empty());
                assert_eq!(
                    (allocs, bytes),
                    (0, 0),
                    "literal Split({pat:?}, {behavior:?}, invert={invert}) must not allocate intermediates"
                );
            }
        }
    }

    #[cfg(feature = "fancy-regex")]
    {
        use tk_encode::pre_tokenizers::SplitPattern;

        let regex_text = "How are you doing today? 12345 foo_bar! ".repeat(256);
        out.reserve(regex_text.len());
        for pat in [r"\s+", r"\w+|[^\w\s]+"] {
            for behavior in [
                Removed,
                Isolated,
                MergedWithPrevious,
                MergedWithNext,
                Contiguous,
            ] {
                for invert in [false, true] {
                    let pretok =
                        Split::new(SplitPattern::Regex(pat.into()), behavior, invert).unwrap();
                    // Warm up the per-thread regex slot before measuring steady-state allocations.
                    out.clear();
                    pretok
                        .pre_tokenize(&regex_text, &mut scratch, &mut out)
                        .unwrap();

                    out.clear();
                    let (allocs, bytes) = measure_allocs(|| {
                        pretok
                            .pre_tokenize(&regex_text, &mut scratch, &mut out)
                            .unwrap();
                    });
                    assert!(!out.is_empty());
                    assert_eq!(
                        (allocs, bytes),
                        (0, 0),
                        "regex Split({pat:?}, {behavior:?}, invert={invert}) must not allocate intermediates"
                    );
                }
            }
        }
    }
}
