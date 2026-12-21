//! `Tokenizer::encode` thread scaling benchmark for `ScratchPool`.
//!
//! Four groups sharing one persistent-worker harness (filter with `cargo bench --bench scratch_scaling -- <group>`):
//! - `distinct`: ~12 KB real text (mostly `WordCache` misses)
//! - `repeated`: ~12 KB single line repeated (mostly `WordCache` hits)
//! - `empty`: `""` (minimal pipeline overhead; highlights pool contention)
//! - `tiny-word`: `"hello"` (minimal BPE fold + pool round-trip)
//!
//! Covers normal (`1..=available_parallelism`) and oversubscribed (`64, 128, 256`) thread counts.
//! Override with `SCRATCH_THREADS=1,2,4,...`.

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use criterion::{
    BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group, criterion_main,
};
use tk_encode::pipeline::{EncodeOptions, Tokenizer};

const PROMPT_BYTES: usize = 12_000;
const FIXTURE: &str = "../data/deepseek-v4.json";

/// Powers of two up to host parallelism plus oversubscription points (`64, 128, 256`),
/// or an explicit comma-separated list via `SCRATCH_THREADS`.
fn thread_counts() -> Vec<usize> {
    if let Ok(spec) = std::env::var("SCRATCH_THREADS") {
        let parsed: Vec<usize> = spec
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }

    let max = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut counts: Vec<usize> = std::iter::successors(Some(1usize), |n| Some(n * 2))
        .take_while(|n| *n < max)
        .collect();
    counts.push(max);
    counts.extend([64usize, 128, 256].into_iter().filter(|&n| n > max));
    counts
}

/// Builds a ~[`PROMPT_BYTES`] prompt from real text (`repeated` tiles one line).
fn prompt(text: &str, repeated: bool) -> String {
    let mut lines = text.lines().filter(|line| !line.trim().is_empty()).cycle();
    let first = lines.next().unwrap();
    let mut out = String::with_capacity(PROMPT_BYTES + 256);
    while out.len() < PROMPT_BYTES {
        out.push_str(if repeated {
            first
        } else {
            lines.next().unwrap()
        });
        out.push('\n');
    }
    out
}

/// Persistent workers synced with start/end barriers so timings exclude thread spawn/join.
struct WorkerGroup {
    start_barrier: Arc<Barrier>,
    end_barrier: Arc<Barrier>,
    iters: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl WorkerGroup {
    fn new(
        tokenizer: &Arc<Tokenizer>,
        prompt: &Arc<String>,
        options: EncodeOptions,
        threads: usize,
    ) -> Self {
        let start_barrier = Arc::new(Barrier::new(threads + 1));
        let end_barrier = Arc::new(Barrier::new(threads + 1));
        let iters = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let handles = (0..threads)
            .map(|_| {
                let tokenizer = Arc::clone(tokenizer);
                let prompt = Arc::clone(prompt);
                let options = options.clone();
                let start_barrier = Arc::clone(&start_barrier);
                let end_barrier = Arc::clone(&end_barrier);
                let iters = Arc::clone(&iters);
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    loop {
                        start_barrier.wait();
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let n = iters.load(Ordering::Acquire);
                        for _ in 0..n {
                            black_box(tokenizer.encode(prompt.as_str(), &options).wait().unwrap());
                        }
                        end_barrier.wait();
                    }
                })
            })
            .collect();

        Self {
            start_barrier,
            end_barrier,
            iters,
            stop,
            handles,
        }
    }

    fn run_batch(&self, n: u64) -> Duration {
        self.iters.store(n, Ordering::Release);
        self.start_barrier.wait();
        let start = Instant::now();
        self.end_barrier.wait();
        start.elapsed()
    }
}

impl Drop for WorkerGroup {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.start_barrier.wait();
        for handle in self.handles.drain(..) {
            handle.join().unwrap();
        }
    }
}

pub fn scratch_scaling(c: &mut Criterion) {
    let canonical = tk_convert::canonicalize_file(FIXTURE).unwrap();
    let text = std::fs::read_to_string("../data/big.txt").unwrap();
    let cases = [
        (
            "distinct",
            Arc::new(prompt(&text, false)),
            EncodeOptions::default(),
            1,
        ),
        (
            "repeated",
            Arc::new(prompt(&text, true)),
            EncodeOptions::default(),
            1,
        ),
        (
            "empty",
            Arc::new(String::new()),
            EncodeOptions::no_specials(),
            100,
        ),
        (
            "tiny-word",
            Arc::new("hello".to_string()),
            EncodeOptions::no_specials(),
            100,
        ),
    ];
    let threads = thread_counts();
    let warmup_width = std::thread::available_parallelism().map_or(1, |n| n.get());

    for (name, input, options, warmup_iters) in &cases {
        // Fresh Tokenizer per group so later rows don't inherit pool/cache state from earlier ones.
        let tokenizer = Arc::new(tk_serialize::from_json(&canonical).unwrap());
        {
            let warmup = WorkerGroup::new(&tokenizer, input, options.clone(), warmup_width);
            black_box(warmup.run_batch(*warmup_iters));
        }

        let mut group = c.benchmark_group(format!("scratch-scaling/{name}"));
        group.sampling_mode(SamplingMode::Flat);
        group.sample_size(10);
        group.warm_up_time(Duration::from_secs(1));
        group.measurement_time(Duration::from_secs(2));
        for &count in &threads {
            let workers = WorkerGroup::new(&tokenizer, input, options.clone(), count);
            // Elements = total encodes across all threads in one batch (rate is encodes/s).
            group.throughput(Throughput::Elements(count as u64));
            group.bench_function(BenchmarkId::from_parameter(count), |b| {
                b.iter_custom(|iters| workers.run_batch(iters))
            });
        }
        group.finish();
    }
}

criterion_group!(scratch_scaling_benches, scratch_scaling);
criterion_main!(scratch_scaling_benches);
