//! BBT baseline harness.
//!
//! Measures the *reference* pipeline's throughput on a large sequential corpus:
//! text GB/s, tokens/s, and a stable checksum of the token id stream so any BBT
//! implementation can be proven bit-identical against it.
//!
//! Usage:
//!   bbt-bench --tokenizer <tokenizer.json> --corpus <text-file>
//!             [--threads N] [--chunk-mib N] [--repeat N] [--limit-bytes N]
//!
//! Corpora live outside the repo (e.g. `~/.cache/bbt-corpus/`); never commit them.

use std::time::Instant;

use tk_encode::pipeline::{EncodeOptions, Encoding, Tokenizer};

struct Args {
    tokenizer: String,
    corpus: String,
    threads: Option<usize>,
    chunk_mib: usize,
    repeat: usize,
    limit_bytes: Option<usize>,
}

fn parse_args() -> Args {
    let mut tokenizer = None;
    let mut corpus = None;
    let mut threads = None;
    let mut chunk_mib = 64usize;
    let mut repeat = 3usize;
    let mut limit_bytes = None;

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
            "--help" | "-h" => {
                eprintln!(
                    "bbt-bench --tokenizer <tokenizer.json> --corpus <text-file> \
                     [--threads N] [--chunk-mib N] [--repeat N] [--limit-bytes N]"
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

    // 3. Warm-up pass: page cache, branch predictors, cache tables all warm.
    let t0 = Instant::now();
    let encodings = tokenizer
        .encode(chunks.as_slice(), &options)
        .wait()
        .expect("warm-up encode failed");
    let warm = t0.elapsed();
    let warm_checksum = Checksum::of(&encodings);
    // Drain the merge-path counters accumulated by the warm-up so every printed delta
    // belongs to a timed run alone.
    #[cfg(feature = "stats")]
    let _ = tk_encode::models::bpe::stats::take();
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
