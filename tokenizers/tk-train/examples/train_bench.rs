//! Training benchmark in the tokbench style: the same trainer, corpus and
//! settings trained repeatedly, with feed and train timed separately and the
//! resulting vocabulary hashed so a run that produced different output is
//! marked `differ` instead of ranked. Unlike encode, training is not a
//! deterministic function today (hash-map order feeds the EM sums; the same
//! drift vs main appears on an unmodified main), so the hard gate is
//! token-set identity, score drift is reported and gated only when
//! `--score-tolerance` is given, and the exact order+score hash is still
//! reported for `--expect-hash` checks on deterministic paths.
//!
//! Corpora come from the public
//! [`huggingface/tokbench-corpora`](https://huggingface.co/datasets/huggingface/tokbench-corpora)
//! dataset (cached under `data/fixtures/`, downloaded with the `hf` CLI on
//! first use, like tokbench's Makefile), a local text file (one sentence per
//! line), or a built-in synthetic corpus.
//!
//! ```console
//! Corpus sources combine and cross with every `--vocab-size`, tokbench's
//! full-matrix sweep: `--corpus-name english --synthetic-sents 2000
//! --vocab-size 2000 --vocab-size 8000` trains four cells. `--all-corpora`
//! sweeps every public tokbench corpus.
//!
//! cargo run --release --example train_bench -p tk-train -- --corpus-name english --reps 3
//! cargo run --release --example train_bench -p tk-train -- --synthetic-sents 100000 --reps 3
//! cargo run --release --example train_bench -p tk-train -- --corpus corpus.txt --vocab-size 8000 --json-out result.json
//! ```

#[cfg(feature = "unigram")]
use std::error::Error;
#[cfg(feature = "unigram")]
use std::time::Instant;

#[cfg(not(feature = "unigram"))]
fn main() {
    eprintln!(
        "train_bench requires the `unigram` feature: cargo run -p tk-train --features unigram --example train_bench"
    );
}

#[cfg(feature = "unigram")]
fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    use tk_encode::models::unigram::Unigram;
    use tk_train::{Trainer, UnigramTrainer};

    let args = Args::parse()?;
    let sources = load_sources(&args)?;

    let train_once = |corpus: &[String],
                      vocab_size: u32,
                      timed: bool|
     -> Result<Rep, Box<dyn Error + Send + Sync>> {
        let mut trainer = UnigramTrainer::builder()
            .show_progress(false)
            .vocab_size(vocab_size)
            .n_sub_iterations(args.n_sub_iterations)
            .seed_size(args.seed_size)
            .build()?;

        let feed_start = Instant::now();
        trainer.feed_borrowed(corpus.iter().map(String::as_str), |sentence| {
            Ok(vec![std::borrow::Cow::Borrowed(sentence)])
        })?;
        let feed_secs = feed_start.elapsed().as_secs_f64();

        let mut model = Unigram::default();
        let train_start = Instant::now();
        trainer.train(&mut model)?;
        let train_secs = train_start.elapsed().as_secs_f64();

        let rep = Rep {
            feed_secs: if timed { feed_secs } else { 0.0 },
            train_secs: if timed { train_secs } else { 0.0 },
            hash: vocab_hash(model.vocab()),
            token_hash: token_set_hash(model.vocab()),
            vocab: model.vocab().to_vec(),
            unk_id: model.unk_id(),
        };
        if let Some(path) = &args.dump_vocab {
            let mut text = String::from("[\n");
            for (index, (token, score)) in model.vocab().iter().enumerate() {
                if index > 0 {
                    text.push_str(",\n");
                }
                text.push_str(&format!("  [\"{}\", {score}]", json_escape(token)));
            }
            text.push_str("\n]\n");
            std::fs::write(path, text)?;
        }
        Ok(rep)
    };

    if args.dump_vocab.is_some() && sources.len() * args.vocab_sizes.len() > 1 {
        return Err("--dump-vocab supports a single corpus/vocab-size cell".into());
    }

    println!(
        "{:<10} {:<16} {:>9} {:>8} {:>10} {:>10} {:>18}  ids_hash",
        "trainer", "corpus", "sentences", "vocab", "feed (s)", "train (s)", "train MB/s",
    );

    let mut results = Vec::with_capacity(sources.len());
    let mut all_verified = true;
    for (label, corpus) in &sources {
        for &vocab_size in &args.vocab_sizes {
            let corpus_bytes: usize = corpus.iter().map(String::len).sum();

            for _ in 0..args.warmup {
                train_once(corpus, vocab_size, false)?;
            }
            let mut reps = Vec::with_capacity(args.reps as usize);
            for _ in 0..args.reps {
                reps.push(train_once(corpus, vocab_size, true)?);
            }
            if reps.is_empty() {
                return Err("--reps must be at least 1".into());
            }

            // Training is not a deterministic function today (hash-map iteration
            // order feeds the EM sums), so exact-hash equality is reported but
            // the gate is: same token set in every rep, score drift in tolerance.
            let same_tokens = reps.iter().all(|rep| rep.token_hash == reps[0].token_hash);
            let max_score_delta = if same_tokens {
                let baseline: std::collections::HashMap<&str, f64> = reps[0]
                    .vocab
                    .iter()
                    .map(|(token, score)| (token.as_str(), *score))
                    .collect();
                reps.iter()
                    .flat_map(|rep| {
                        rep.vocab
                            .iter()
                            .map(|(token, score)| (score - baseline[token.as_str()]).abs())
                    })
                    .fold(0.0_f64, f64::max)
            } else {
                f64::INFINITY
            };
            let verified = same_tokens
                && args
                    .score_tolerance
                    .is_none_or(|tolerance| max_score_delta <= tolerance);
            all_verified &= verified;

            let median_train = median(reps.iter().map(|rep| rep.train_secs).collect());
            let median_feed = median(reps.iter().map(|rep| rep.feed_secs).collect());
            let mbps = corpus_bytes as f64 / median_train / 1e6;

            println!(
                "{:<10} {:<16} {:>9} {:>8} {:>10.4} {:>10.4} {:>18.2}  {} {}",
                "unigram",
                label,
                corpus.len(),
                reps[0].vocab.len(),
                median_feed,
                median_train,
                mbps,
                reps[0].hash,
                if verified { "" } else { "differ" }
            );
            println!(
                "  vocab_size={vocab_size} token_hash={} same_tokens={same_tokens} max_score_delta={max_score_delta:e} score_tolerance={}",
                reps[0].token_hash,
                args.score_tolerance
                    .map_or_else(|| "none".to_string(), |tolerance| format!("{tolerance:e}"))
            );
            if !verified {
                for (index, rep) in reps.iter().enumerate() {
                    println!(
                        "  rep {index}: feed={:.4}s train={:.4}s hash={}",
                        rep.feed_secs, rep.train_secs, rep.hash
                    );
                }
            }

            results.push(ResultRow {
                corpus: label.clone(),
                sentences: corpus.len(),
                bytes: corpus_bytes,
                vocab_size,
                vocab: reps[0].vocab.len(),
                median_feed,
                median_train,
                mbps,
                ids_hash: reps[0].hash.clone(),
                token_hash: reps[0].token_hash.clone(),
                same_tokens,
                max_score_delta: if same_tokens {
                    Some(max_score_delta)
                } else {
                    None
                },
                verified,
                unk_id: reps[0].unk_id,
                runs: reps
                    .into_iter()
                    .map(|rep| (rep.feed_secs, rep.train_secs, rep.hash))
                    .collect(),
            });
        }
    }

    if let Some(path) = &args.json_out {
        let rows: Vec<String> = results
            .iter()
            .map(|row| {
                let runs: Vec<String> = row
                    .runs
                    .iter()
                    .map(|(feed, train, hash)| {
                        format!("{{\"feed_seconds\":{feed},\"train_seconds\":{train},\"ids_hash\":\"{hash}\"}}")
                    })
                    .collect();
                format!(
                    "{{\"trainer\":\"unigram\",\"corpus\":\"{}\",\"sentences\":{},\"bytes\":{},\"vocab_size\":{},\"vocab\":{},\
                     \"reps\":{},\"median_feed_seconds\":{},\"median_train_seconds\":{},\"train_mbps\":{},\
                     \"ids_hash\":\"{}\",\"token_hash\":\"{}\",\"same_tokens\":{},\"max_score_delta\":{},\
                     \"score_tolerance\":{},\"verified\":{},\"unk_id\":{},\"runs\":[{}]}}",
                    json_escape(&row.corpus),
                    row.sentences,
                    row.bytes,
                    row.vocab_size,
                    row.vocab,
                    row.runs.len(),
                    row.median_feed,
                    row.median_train,
                    row.mbps,
                    row.ids_hash,
                    row.token_hash,
                    row.same_tokens,
                    row.max_score_delta.map_or_else(|| "null".to_string(), |delta| format!("{delta:e}")),
                    args.score_tolerance
                        .map_or_else(|| "null".to_string(), |tolerance| format!("{tolerance:e}")),
                    row.verified,
                    row.unk_id.map_or_else(|| "null".to_string(), |id| id.to_string()),
                    runs.join(","),
                )
            })
            .collect();
        std::fs::write(
            path,
            format!(
                "{{\"results\":[{}],\"verified\":{all_verified}}}\n",
                rows.join(",")
            ),
        )?;
        println!("wrote {path}");
    }

    let first_mismatch = args.expect_hash.as_ref().and_then(|expected| {
        results.iter().find_map(|row| {
            row.runs.iter().enumerate().find_map(|(rep, (_, _, hash))| {
                (hash != expected).then_some((row.corpus.clone(), rep, hash.clone()))
            })
        })
    });
    let matches_expectation = first_mismatch.is_none();
    if !all_verified || !matches_expectation {
        if let Some((corpus, rep, hash)) = &first_mismatch {
            eprintln!(
                "ids_hash mismatch: corpus {corpus} rep {rep} has {hash}, \
                 expected {} (or training differed between reps)",
                args.expect_hash.as_deref().unwrap_or_default()
            );
            if !all_verified {
                eprintln!("training output differs between reps (see hashes above)");
            }
        } else if let Some(expected) = &args.expect_hash {
            eprintln!(
                "ids_hash does not match expected {expected} (or training differed between reps)"
            );
        } else {
            eprintln!("training output differs between reps (see hashes above)");
        }
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(feature = "unigram")]
struct ResultRow {
    corpus: String,
    sentences: usize,
    bytes: usize,
    vocab_size: u32,
    vocab: usize,
    median_feed: f64,
    median_train: f64,
    mbps: f64,
    ids_hash: String,
    token_hash: String,
    same_tokens: bool,
    max_score_delta: Option<f64>,
    verified: bool,
    unk_id: Option<u32>,
    runs: Vec<(f64, f64, String)>,
}

/// Public tokbench corpora (`FIXTURE_CORPORA` in tokbench's Makefile minus
/// the internal, non-redistributable ones), for `--all-corpora`.
#[cfg(feature = "unigram")]
const PUBLIC_CORPORA: &[&str] = &[
    "amharic",
    "arabic",
    "bengali",
    "chinese",
    "english",
    "georgian",
    "greek",
    "hebrew",
    "hindi",
    "japanese",
    "korean",
    "russian",
    "tamil",
    "thai",
    "agentic-swe",
    "math-latex",
    "added-special-dense",
    "added-special-sparse",
    "added-normalized-dense",
    "added-normalized-sparse",
    "chat-llama3",
    "chat-chatml",
    "chat-mistral",
    "chat-deepseek",
];

/// Resolve every requested corpus source to `(label, sentences)`, in flag
/// order: tokbench-corpora names (downloaded via `hf` into
/// `<data-dir>/fixtures/` when missing, like tokbench's Makefile), a local
/// file, and/or the synthetic corpus. Sources combine — pass several to
/// sweep them all. No source at all means the synthetic corpus.
#[cfg(feature = "unigram")]
#[allow(clippy::type_complexity)]
fn load_sources(args: &Args) -> Result<Vec<(String, Vec<String>)>, Box<dyn Error + Send + Sync>> {
    let mut names = args.corpus_names.clone();
    if args.all_corpora {
        for name in PUBLIC_CORPORA {
            if !names.iter().any(|existing| existing == name) {
                names.push((*name).to_string());
            }
        }
    }

    let mut sources = Vec::new();
    for name in &names {
        let path = format!("{}/fixtures/{name}.txt", args.data_dir);
        if !std::path::Path::new(&path).exists() {
            download_corpus(name, &args.data_dir, &path)?;
        }
        sources.push((name.clone(), read_sentences(&path)?));
    }
    if let Some(path) = &args.corpus {
        sources.push((path.clone(), read_sentences(path)?));
    }
    if let Some(sentence_count) = args.synthetic_sents {
        sources.push(("synthetic".to_string(), synthetic_corpus(sentence_count)));
    }
    if sources.is_empty() {
        sources.push(("synthetic".to_string(), synthetic_corpus(10_000)));
    }
    Ok(sources)
}

#[cfg(feature = "unigram")]
fn read_sentences(path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let text = std::fs::read_to_string(path)?;
    let sentences: Vec<String> = text
        .lines()
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    if sentences.is_empty() {
        return Err(format!("corpus {path} has no sentences").into());
    }
    Ok(sentences)
}

/// `hf download huggingface/tokbench-corpora fixtures/<name>.txt`, staged
/// through `<data-dir>/_dl/` and copied into `<data-dir>/fixtures/`.
#[cfg(feature = "unigram")]
fn download_corpus(
    name: &str,
    data_dir: &str,
    dest: &str,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let downloads = format!("{data_dir}/_dl");
    let status = std::process::Command::new("hf")
        .args([
            "download",
            "huggingface/tokbench-corpora",
            &format!("fixtures/{name}.txt"),
            "--repo-type",
            "dataset",
            "--local-dir",
            &downloads,
        ])
        .status()
        .map_err(|error| {
            format!(
                "failed to run `hf` ({error}); install huggingface_hub (`pip install huggingface_hub` \
                 or `uvx --from huggingface_hub hf ...`), or download fixtures/{name}.txt from \
                 https://huggingface.co/datasets/huggingface/tokbench-corpora into {dest}"
            )
        })?;
    if !status.success() {
        return Err(format!("`hf download` for corpus {name} exited with {status}").into());
    }
    let staged = format!("{downloads}/fixtures/{name}.txt");
    if let Some(parent) = std::path::Path::new(dest).parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(&staged, dest)?;
    Ok(())
}

#[cfg(feature = "unigram")]
struct Rep {
    feed_secs: f64,
    train_secs: f64,
    hash: String,
    token_hash: String,
    vocab: Vec<(String, f64)>,
    unk_id: Option<u32>,
}

/// FNV-1a over each piece's bytes and score bits, in vocabulary order.
#[cfg(feature = "unigram")]
fn vocab_hash(vocab: &[(String, f64)]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (token, score) in vocab {
        mix(token.as_bytes());
        mix(&[0xff]);
        mix(&score.to_bits().to_le_bytes());
    }
    format!("{hash:016x}")
}

/// FNV-1a over the sorted token bytes: order-insensitive token-set identity.
#[cfg(feature = "unigram")]
fn token_set_hash(vocab: &[(String, f64)]) -> String {
    let mut tokens: Vec<&str> = vocab.iter().map(|(token, _)| token.as_str()).collect();
    tokens.sort_unstable();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for token in tokens {
        for &byte in token.as_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Escape a string for interpolation into the hand-built JSON rows: corpus
/// labels are file paths and can hold backslashes or quotes.
#[cfg(feature = "unigram")]
fn json_escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                escaped.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => escaped.push(c),
        }
    }
    escaped
}

#[cfg(feature = "unigram")]
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

/// N unique sentences from five templates, so a run needs no corpus file and
/// two runs see the same text.
#[cfg(feature = "unigram")]
fn synthetic_corpus(sentence_count: usize) -> Vec<String> {
    let templates = [
        "the quick brown fox jumps over the lazy dog",
        "a tokenizer converts text into useful pieces",
        "reusable buffers reduce repeated allocation costs",
        "language models learn common patterns from data",
        "unicode text includes characters beyond ascii",
    ];
    (0..sentence_count)
        .map(|index| {
            format!(
                "{} sample{:08} {}",
                templates[index % templates.len()],
                index,
                templates[(index / templates.len()) % templates.len()]
            )
        })
        .collect()
}

#[cfg(feature = "unigram")]
struct Args {
    corpus: Option<String>,
    corpus_names: Vec<String>,
    all_corpora: bool,
    data_dir: String,
    synthetic_sents: Option<usize>,
    vocab_sizes: Vec<u32>,
    n_sub_iterations: u32,
    seed_size: usize,
    reps: u32,
    warmup: u32,
    expect_hash: Option<String>,
    json_out: Option<String>,
    dump_vocab: Option<String>,
    score_tolerance: Option<f64>,
}

#[cfg(feature = "unigram")]
impl Args {
    fn parse() -> Result<Self, Box<dyn Error + Send + Sync>> {
        let mut args = Self {
            corpus: None,
            corpus_names: Vec::new(),
            all_corpora: false,
            data_dir: "data".to_string(),
            synthetic_sents: None,
            vocab_sizes: Vec::new(),
            n_sub_iterations: 2,
            seed_size: 1_000_000,
            reps: 3,
            warmup: 1,
            expect_hash: None,
            json_out: None,
            dump_vocab: None,
            score_tolerance: None,
        };
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            let (key, inline_value) = match arg.split_once('=') {
                Some((key, value)) => (key.to_owned(), Some(value.to_owned())),
                None => (arg, None),
            };
            macro_rules! value {
                () => {
                    match inline_value {
                        Some(value) => value,
                        None => iter
                            .next()
                            .ok_or_else(|| format!("missing value for {key}"))?,
                    }
                };
            }
            match key.as_str() {
                "--help" | "-h" => {
                    println!(
                        "usage: train_bench [--corpus-name NAME ...] [--all-corpora] [--corpus FILE] \
                         [--synthetic-sents N] [--data-dir DIR] [--vocab-size N ...] \
                         [--n-sub-iterations N] [--seed-size N] [--reps N] [--warmup N] \
                         [--expect-hash HEX] [--json-out FILE] [--dump-vocab FILE] [--score-tolerance F]\n\
                         Corpus sources combine and cross with every --vocab-size (the full matrix); \
                         no source means the synthetic corpus, no --vocab-size means 8000."
                    );
                    std::process::exit(0);
                }
                "--corpus" => args.corpus = Some(value!()),
                "--corpus-name" => args.corpus_names.push(value!()),
                "--all-corpora" => args.all_corpora = true,
                "--data-dir" => args.data_dir = value!(),
                "--synthetic-sents" => args.synthetic_sents = Some(value!().parse()?),
                "--vocab-size" => args.vocab_sizes.push(value!().parse()?),
                "--n-sub-iterations" => args.n_sub_iterations = value!().parse()?,
                "--seed-size" => args.seed_size = value!().parse()?,
                "--reps" => args.reps = value!().parse()?,
                "--warmup" => args.warmup = value!().parse()?,
                "--expect-hash" => args.expect_hash = Some(value!()),
                "--json-out" => args.json_out = Some(value!()),
                "--dump-vocab" => args.dump_vocab = Some(value!()),
                "--score-tolerance" => {
                    let tol: f64 = value!().parse()?;
                    if !tol.is_finite() {
                        return Err("--score-tolerance must be finite".into());
                    }
                    if tol < 0.0 {
                        return Err("--score-tolerance must be non-negative".into());
                    }
                    args.score_tolerance = Some(tol);
                }
                other => return Err(format!("unknown argument {other} (try --help)").into()),
            }
        }
        if args.vocab_sizes.is_empty() {
            args.vocab_sizes.push(8000);
        }
        Ok(args)
    }
}
