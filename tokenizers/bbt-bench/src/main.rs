//! BBT baseline harness.
//!
//! Measures the *reference* pipeline's throughput on a large sequential corpus:
//! text GB/s, tokens/s, and a stable checksum of the token id stream so any BBT
//! implementation can be proven bit-identical against it.
//!
//! Usage:
//!   bbt-bench --tokenizer <tokenizer.json> --corpus <text-file>
//!             [--threads N] [--chunk-mib N] [--repeat N] [--limit-bytes N]
//!             [--stage full|pretok|classify] [--cursors N] [--interleaved]
//!
//! Corpora live outside the repo (e.g. `~/.cache/bbt-corpus/`); never commit them.

use std::time::Instant;

use tk_encode::pipeline::{EncodeOptions, Encoding, Model, Tokenizer};

/// What a run measures: the full pipeline, the pretokenizer alone (classify + grammar),
/// or the classify pass alone. Milestone 6+ tooling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Full,
    Pretok,
    Classify,
}

struct Args {
    tokenizer: String,
    corpus: String,
    threads: Option<usize>,
    chunk_mib: usize,
    repeat: usize,
    limit_bytes: Option<usize>,
    stage: Stage,
    cursors: usize,
    interleaved: bool,
}

fn parse_args() -> Args {
    let mut tokenizer = None;
    let mut corpus = None;
    let mut threads = None;
    let mut chunk_mib = 64usize;
    let mut repeat = 3usize;
    let mut limit_bytes = None;
    let mut stage = Stage::Full;
    let mut cursors = 1usize;
    let mut interleaved = false;

    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        let mut value = || {
            argv.next()
                .unwrap_or_else(|| panic!("--{arg} needs a value"))
        };
        match arg.as_str() {
            "--tokenizer" => tokenizer = Some(value()),
            "--corpus" => corpus = Some(value()),
            "--threads" => threads = Some(value().parse().expect("--threads must be a number")),
            "--chunk-mib" => chunk_mib = value().parse().expect("--chunk-mib must be a number"),
            "--repeat" => repeat = value().parse().expect("--repeat must be a number"),
            "--limit-bytes" => {
                limit_bytes = Some(value().parse().expect("--limit-bytes must be a number"))
            }
            "--cursors" => cursors = value().parse().expect("--cursors must be a number"),
            "--interleaved" => interleaved = true,
            "--stage" => {
                stage = match value().as_str() {
                    "full" => Stage::Full,
                    "pretok" => Stage::Pretok,
                    "classify" => Stage::Classify,
                    other => panic!("--stage must be full|pretok|classify, got {other}"),
                }
            }
            "--help" | "-h" => {
                eprintln!(
                    "bbt-bench --tokenizer <tokenizer.json> --corpus <text-file> \
                     [--threads N] [--chunk-mib N] [--repeat N] [--limit-bytes N] \
                     [--stage full|pretok|classify] [--cursors N] [--interleaved]"
                );
                std::process::exit(0);
            }
            other => panic!("unknown argument {other}"),
        }
    }
    Args {
        tokenizer: tokenizer.expect("--tokenizer is required"),
        corpus: corpus.expect("--corpus is required"),
        threads,
        chunk_mib,
        repeat,
        limit_bytes,
        stage,
        cursors,
        interleaved,
    }
}

/// A stable, order-sensitive fold of the token id stream: FNV-1a over the ids plus
/// xor and sum aggregates and the token count. u64 arithmetic on u32 ids only, so the
/// value is identical on every machine and every run: two encoders that agree here
/// agree bit-for-bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Checksum {
    fnv: u64,
    xor: u64,
    sum: u64,
    count: u64,
}

impl Checksum {
    fn of(encodings: &[Encoding]) -> Self {
        let mut fnv: u64 = 0xcbf29ce484222325;
        let mut xor: u64 = 0;
        let mut sum: u64 = 0;
        let mut count: u64 = 0;
        for enc in encodings {
            for &id in enc.ids() {
                fnv = (fnv ^ u64::from(id)).wrapping_mul(0x100000001b3);
                xor ^= u64::from(id);
                sum = sum.wrapping_add(u64::from(id));
                count += 1;
            }
        }
        Self {
            fnv,
            xor,
            sum,
            count,
        }
    }

    fn report(&self) -> String {
        format!(
            "fnv1a={:016x} xor={:016x} sum={} count={}",
            self.fnv, self.xor, self.sum, self.count
        )
    }
}

/// Split `text` into line-aligned chunks of roughly `chunk_bytes`. Cut points are line
/// boundaries, hence char boundaries; a single line longer than `chunk_bytes` becomes
/// an oversized chunk and the pool splits it further internally.
fn chunk_by_lines(text: &str, chunk_bytes: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        if pos - start >= chunk_bytes {
            chunks.push(&text[start..pos]);
            start = pos;
        }
        pos += line.len();
    }
    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

/// Stable fold of a pretoken span stream: FNV-1a over `(count, start, end)` triples.
/// Two pretokenizers that agree here emit the same spans in the same order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct SpanChecksum {
    fnv: u64,
    count: u64,
}

impl SpanChecksum {
    fn fold(&mut self, spans: &[bitcannon::Span]) {
        self.fnv = (self.fnv ^ (spans.len() as u64)).wrapping_mul(0x100000001b3);
        for &s in spans {
            self.fnv = (self.fnv ^ u64::from(s.start)).wrapping_mul(0x100000001b3);
            self.fnv = (self.fnv ^ u64::from(s.end)).wrapping_mul(0x100000001b3);
        }
        self.count += spans.len() as u64;
    }

    fn report(&self) -> String {
        format!("fnv1a={:016x} spans={}", self.fnv, self.count)
    }
}

/// Milestone 6 harness: the pretokenizer alone (classify + native qwen4 grammar), no model.
/// Reports per-pass GB/s and a span checksum, single- or multi-threaded over line-aligned
/// chunks, so multi-cursor pretokenization can be measured without the merge path in the way.
fn run_pretok(args: &Args, text: &str, workers: usize) {
    let chunks = chunk_by_lines(text, args.chunk_mib * 1024 * 1024);
    let total_bytes = text.len();
    let do_split = args.stage == Stage::Pretok;
    println!("stage     : {:?}   chunks: {}", args.stage, chunks.len());

    let mut tags: Vec<u8> = Vec::new();
    let mut starts: Vec<u64> = Vec::new();
    let mut flags: Vec<u64> = Vec::new();
    let mut spans: Vec<bitcannon::Span> = Vec::new();

    // One serial pass first: establishes the checksum and warms everything.
    let mut chk = SpanChecksum::default();
    let mut classify_time = std::time::Duration::ZERO;
    let mut split_time = std::time::Duration::ZERO;
    for chunk in &chunks {
        let bytes = chunk.as_bytes();
        let n = bytes.len();
        tags.clear();
        tags.resize(n, 0);
        let words = n.div_ceil(64) + 1;
        starts.clear();
        starts.resize(words, 0);
        flags.clear();
        flags.resize(words, 0);
        spans.clear();
        spans.resize(n + 1, bitcannon::Span::default());

        let t0 = Instant::now();
        bitcannon::classify::classify(bytes, &mut tags[..n]);
        classify_time += t0.elapsed();
        let t0 = Instant::now();
        let k = if do_split {
            if args.cursors > 1 {
                bitcannon::bitcannon_qwen4_seg(bytes, &tags[..n], &mut starts[..words], &mut flags[..words], &mut spans[..n + 1], args.cursors, args.interleaved)
            } else {
                bitcannon::bitcannon_qwen4(bytes, &tags[..n], &mut starts[..words], &mut flags[..words], &mut spans[..n + 1])
            }
        } else {
            0
        };
        split_time += t0.elapsed();
        chk.fold(&spans[..k]);
    }
    let gb = |d: std::time::Duration| total_bytes as f64 / d.as_secs_f64().max(1e-9) / 1e9;
    println!(
        "serial    : classify {classify_time:.3?} ({:.2} GB/s)   split {split_time:.3?} ({:.2} GB/s)  [cursors: {}{}]",
        gb(classify_time),
        gb(split_time),
        args.cursors,
        if args.interleaved { ", interleaved" } else { "" }
    );
    println!("span checksum (serial): {}", chk.report());

    if workers > 1 {
        let t0 = Instant::now();
        let results: Vec<Vec<bitcannon::Span>> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in &chunks {
                let h = s.spawn(move || {
                    let bytes = chunk.as_bytes();
                    let n = bytes.len();
                    let mut tags = vec![0u8; n];
                    let words = n.div_ceil(64) + 1;
                    let mut starts = vec![0u64; words];
                    let mut flags = vec![0u64; words];
                    let mut spans = vec![bitcannon::Span::default(); n + 1];
                    bitcannon::classify::classify(bytes, &mut tags);
                    let k = if do_split {
                        bitcannon::bitcannon_qwen4(bytes, &tags, &mut starts, &mut flags, &mut spans)
                    } else {
                        0
                    };
                    spans.truncate(k);
                    spans
                });
                handles.push(h);
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let elapsed = t0.elapsed();
        let mut merged = SpanChecksum::default();
        for chunk_spans in &results {
            merged.fold(chunk_spans);
        }
        println!(
            "parallel  : {elapsed:.3?}  {:.2} GB/s   checksum {}  (serial match: {})",
            total_bytes as f64 / elapsed.as_secs_f64() / 1e9,
            merged.report(),
            merged == chk
        );
    }
}

fn main() {
    let args = parse_args();

    // 1. Load the tokenizer (v1.0 configs go through the canonicalizing upgrade pass).
    let t0 = Instant::now();
    let canonical = tk_convert::canonicalize_file(&args.tokenizer)
        .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", args.tokenizer));
    let tokenizer: Tokenizer = tk_serialize::from_json(&canonical)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", args.tokenizer));
    let load = t0.elapsed();

    // 2. Read the corpus. Keep it as one contiguous `String`: the whole point is that
    //    every stage streams over it without copies.
    let t0 = Instant::now();
    let bytes = std::fs::read(&args.corpus)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", args.corpus));
    let text = String::from_utf8(bytes)
        .unwrap_or_else(|e| panic!("corpus {} is not valid UTF-8: {e}", args.corpus));
    let text: &str = match args.limit_bytes {
        Some(limit) => {
            // Cut on a char boundary so the slice stays valid UTF-8.
            let mut end = limit.min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            &text[..end]
        }
        None => &text,
    };
    let read = t0.elapsed();

    let chunks = chunk_by_lines(text, args.chunk_mib * 1024 * 1024);
    let total_bytes = text.len();

    if let Some(threads) = args.threads {
        tk_encode::parallelism::set_max_threads(threads);
    }
    let workers = tk_encode::parallelism::max_threads();

    if args.stage != Stage::Full {
        run_pretok(&args, text, workers);
        return;
    }

    println!("tokenizer : {}", args.tokenizer);
    println!("corpus    : {} ({} bytes)", args.corpus, total_bytes);
    println!(
        "load      : {load:.3?}   corpus read: {read:.3?}   chunks: {} (~{} MiB each)",
        chunks.len(),
        args.chunk_mib
    );
    println!("threads   : {workers}");
    println!();

    let options = EncodeOptions::no_specials();

    // BBT milestone 8: report the vocabulary store's layout once per run, so the fold-probe
    // lever's footprint trade is visible next to the throughput numbers.
    if let Model::BPE(bpe) = tokenizer.get_model() {
        let fp = bpe.vocab_footprint();
        let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
        println!(
            "vocab store : n={} slots={} entries={:.2} MiB bytes={:.2} MiB spans={:.2} MiB \
             id_to_slot={:.2} MiB total={:.2} MiB",
            fp.n,
            fp.n_slots,
            mib(fp.entries_bytes),
            mib(fp.bytes_slab),
            mib(fp.spans_bytes),
            mib(fp.id_to_slot_bytes),
            mib(fp.total_bytes())
        );
    }

    // 3. Warm-up pass: page cache, branch predictors, cache tables all warm.
    let t0 = Instant::now();
    let encodings = tokenizer
        .encode(chunks.as_slice(), &options)
        .wait()
        .expect("warm-up encode failed");
    let warm = t0.elapsed();
    let warm_checksum = Checksum::of(&encodings);
    // The warm-up pass is a cold-cache encode of the whole corpus: its counters are the
    // single-cold-pass numbers (BBT milestone 7 regime analysis). Drained here so the timed
    // runs' deltas below still belong to the timed runs alone.
    #[cfg(feature = "stats")]
    {
        let warm_counts = tk_encode::models::bpe::stats::take();
        tk_encode::models::bpe::stats::report_labelled(&warm_counts, "bbt-stats-warmup");
    }
    println!(
        "warm-up   : {warm:.3?}  {:.2} GB/s text   {:.2} Mtok/s",
        total_bytes as f64 / warm.as_secs_f64() / 1e9,
        warm_checksum.count as f64 / warm.as_secs_f64() / 1e6
    );
    println!(
        "checksum  : {}  (any BBT run must match this exactly)",
        warm_checksum.report()
    );
    println!();

    // 4. Timed repeats.
    for run in 1..=args.repeat {
        let t0 = Instant::now();
        let encodings = tokenizer
            .encode(chunks.as_slice(), &options)
            .wait()
            .expect("encode failed");
        let elapsed = t0.elapsed();
        let checksum = Checksum::of(&encodings);
        let match_str = if checksum == warm_checksum {
            "OK"
        } else {
            "MISMATCH vs warm-up!"
        };
        println!(
            "run {run}     : {elapsed:.3?}  {:.2} GB/s text   {:.2} Mtok/s   checksum {match_str}",
            total_bytes as f64 / elapsed.as_secs_f64() / 1e9,
            checksum.count as f64 / elapsed.as_secs_f64() / 1e6
        );
        #[cfg(feature = "stats")]
        tk_encode::models::bpe::stats::report(&tk_encode::models::bpe::stats::take());
    }
}
