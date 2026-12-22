//! Zero-dependency microbenchmark harness for `bitcannon`.
//!
//! Covers:
//! - Individual kernels (`classify`, `classify_scalar`, `literal::Literal` exercising `any64`/`eq64`)
//! - Class-run splitter (`class_runs_into` exercising `build_block::<AUX_NONE, false>`)
//! - Full model splitters (`gpt2`, `cl100k`, `o200k`, `deepseek`) — both splitter-only and end-to-end
//! - Input sizes: 16B, 64B, 1KB, 4KB, 64KB, 1MB
//! - Input distributions: `ascii_prose`, `source_code`, `whitespace`, `unicode_cjk_emoji`
//!
//! Usage:
//!   cargo bench -p bitcannon --bench microbench -- [--filter <substr>] [--sizes 64,4096,...] [--dists ascii_prose,...] [--csv] [--samples 11]

use bitcannon::classes::class_runs_into;
use bitcannon::classify::{CONT, classify, classify_scalar, mask};
use bitcannon::kernels::{self, AUX_CJK, AUX_NONE, AUX_SLASH};
use bitcannon::literal::Literal;
use bitcannon::{
    Span, bitcannon_byte_level, bitcannon_cl100k, bitcannon_deepseek, bitcannon_o200k,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

const SIZES: &[(usize, &str)] = &[
    (16, "16B"),
    (64, "64B"),
    (1024, "1KB"),
    (4096, "4KB"),
    (65_536, "64KB"),
    (1_048_576, "1MB"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dist {
    AsciiProse,
    SourceCode,
    Whitespace,
    UnicodeCjkEmoji,
}

impl Dist {
    const ALL: &[Dist] = &[
        Dist::AsciiProse,
        Dist::SourceCode,
        Dist::Whitespace,
        Dist::UnicodeCjkEmoji,
    ];

    fn name(self) -> &'static str {
        match self {
            Dist::AsciiProse => "ascii_prose",
            Dist::SourceCode => "source_code",
            Dist::Whitespace => "whitespace",
            Dist::UnicodeCjkEmoji => "unicode_cjk_emoji",
        }
    }

    fn seed(self) -> &'static str {
        match self {
            Dist::AsciiProse => concat!(
                "We're building a fast, portable pre-tokenizer that doesn't rely on backtracking regex engines. ",
                "In 2026, it's common to process 1,048,576 bytes in milliseconds; they'll notice any regression!\n",
                "Don't assume auto-vectorization matches hand-tuned SIMD until you've measured every size and input class.\n",
            ),
            Dist::SourceCode => concat!(
                "pub fn build_block<const AUX: u8, const P3: bool>(text: &[u8], tags: &[u8]) -> usize {\n",
                "    // Fast path: 64-byte chunks with bit-parallel carry propagation\n",
                "    let mut acc = 0usize;\n",
                "    for i in (0..text.len()).step_by(64) {\n",
                "        acc = acc.wrapping_add((text[i] as usize) ^ (tags[i] as usize) / 3 + 42);\n",
                "    }\n",
                "    acc\n",
                "}\n",
            ),
            Dist::Whitespace => concat!(
                "    hello   \t  world  \r\n\r\n   foo\t\tbar   \n\n\n   ",
                "        spaces    and\r\n\tnewlines   123   \n  end   \r\n",
            ),
            Dist::UnicodeCjkEmoji => concat!(
                "東京の天気は晴れです。カタカナとひらがな、漢字（日本語・中文测试）が混ざっています！\n",
                "Café naïve résumé — Ελληνικά, Кириллица, العربية 2026.\n",
                "Rocket 🚀 fire 🔥 dev 👩‍💻 sparkles ✨ flag 🇫🇷 and numbers 12345!\n",
            ),
        }
    }
}

/// Generate a valid UTF-8 input of at most `target_bytes` (exact for ASCII, nearest char boundary
/// for multi-byte distributions).
fn make_input(dist: Dist, target_bytes: usize) -> Vec<u8> {
    let seed = dist.seed();
    let mut out = String::with_capacity(target_bytes + seed.len());
    while out.len() < target_bytes {
        out.push_str(seed);
    }
    let mut cut = target_bytes.min(out.len());
    while cut > 0 && !out.is_char_boundary(cut) {
        cut -= 1;
    }
    out.truncate(cut);
    out.into_bytes()
}

struct BenchStats {
    median_ns: f64,
    iqr_pct: f64,
    gb_per_s: f64,
}

fn measure<F: FnMut() -> usize>(bytes: usize, samples: usize, mut f: F) -> BenchStats {
    // Warmup (~30ms)
    let warm_start = Instant::now();
    let mut warm_iters = 0u64;
    while warm_start.elapsed() < Duration::from_millis(30) || warm_iters < 3 {
        black_box(f());
        warm_iters += 1;
    }

    // Calibrate inner loop so each sample takes ~8-15ms (avoiding timer quantization on 16B inputs)
    let cal_start = Instant::now();
    let mut cal_iters = 0u64;
    while cal_start.elapsed() < Duration::from_millis(5) || cal_iters < 1 {
        black_box(f());
        cal_iters += 1;
    }
    let ns_per_iter = cal_start.elapsed().as_nanos() as f64 / cal_iters as f64;
    let target_sample_ns = 8_000_000.0; // 8ms per sample
    let iters = ((target_sample_ns / ns_per_iter.max(1.0)).ceil() as u64).clamp(1, 2_000_000);

    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            sink = sink.wrapping_add(black_box(f()));
        }
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(sink);
        timings.push(dt / iters as f64);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = samples / 2;
    let median_ns = timings[mid];
    let q1 = timings[samples / 4];
    let q3 = timings[(samples * 3) / 4];
    let iqr_pct = if median_ns > 0.0 {
        ((q3 - q1) / median_ns) * 100.0
    } else {
        0.0
    };
    let gb_per_s = (bytes as f64) / median_ns; // bytes / ns == GB/s (10^9 B/s)
    BenchStats {
        median_ns,
        iqr_pct,
        gb_per_s,
    }
}

struct Config {
    filter: Option<String>,
    sizes: Vec<(usize, &'static str)>,
    dists: Vec<Dist>,
    csv: bool,
    samples: usize,
}

fn parse_args() -> Config {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut filter = None;
    let mut sizes = SIZES.to_vec();
    let mut dists = Dist::ALL.to_vec();
    let mut csv = false;
    let mut samples = 11usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" if i + 1 < args.len() => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            "--sizes" if i + 1 < args.len() => {
                let wanted: Vec<&str> = args[i + 1].split(',').collect();
                sizes = SIZES
                    .iter()
                    .copied()
                    .filter(|(n, label)| {
                        wanted.contains(label) || wanted.contains(&n.to_string().as_str())
                    })
                    .collect();
                i += 2;
            }
            "--dists" if i + 1 < args.len() => {
                let wanted: Vec<&str> = args[i + 1].split(',').collect();
                dists = Dist::ALL
                    .iter()
                    .copied()
                    .filter(|d| wanted.contains(&d.name()))
                    .collect();
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                if let Ok(s) = args[i + 1].parse::<usize>() {
                    samples = s.max(3);
                }
                i += 2;
            }
            "--csv" => {
                csv = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    Config {
        filter,
        sizes,
        dists,
        csv,
        samples,
    }
}

fn run_case<F: FnMut() -> usize>(
    cfg: &Config,
    bench: &str,
    dist: Dist,
    size_label: &str,
    actual_bytes: usize,
    f: F,
) {
    let full_name = format!("{bench}/{}/{size_label}", dist.name());
    if let Some(ref flt) = cfg.filter {
        if !full_name.contains(flt.as_str()) {
            return;
        }
    }
    let st = measure(actual_bytes, cfg.samples, f);
    if cfg.csv {
        println!(
            "{bench},{},{size_label},{actual_bytes},{:.2},{:.3},{:.2}",
            dist.name(),
            st.median_ns,
            st.gb_per_s,
            st.iqr_pct
        );
    } else {
        println!(
            "{bench:<26} {dist:<18} {size_label:<5} {ns:>10.1} ns  {gb:>7.3} GB/s  (IQR {iqr:>4.1}%)",
            dist = dist.name(),
            ns = st.median_ns,
            gb = st.gb_per_s,
            iqr = st.iqr_pct,
        );
    }
}

fn main() {
    let cfg = parse_args();
    if cfg.csv {
        println!("bench,dist,size,bytes,median_ns,gb_per_s,iqr_pct");
    } else {
        println!(
            "{:<26} {:<18} {:<5} {:>13}  {:>12}  {}",
            "benchmark", "dist", "size", "median", "throughput", "spread"
        );
        println!("{}", "-".repeat(86));
    }

    let lit_space = Literal::new(b" ").unwrap();
    let lit_word = Literal::new(b"function").unwrap();

    // Realistic 64-entry LUT for isolated build64 microbenchmarks (CONT -> 7).
    let mut bench_lut = [0u8; 64];
    for i in 0..64 {
        bench_lut[i] = ((i * 5 + 1) & 15) as u8;
        if bench_lut[i] == 7 {
            bench_lut[i] = 6;
        }
    }
    bench_lut[CONT as usize] = 7;

    for &dist in &cfg.dists {
        for &(target_size, size_label) in &cfg.sizes {
            let text = make_input(dist, target_size);
            let n = text.len();
            let nblk = n.div_ceil(64).max(1);
            let mut tags = vec![0u8; n];
            let mut starts = vec![0u64; nblk];
            let mut flag = vec![0u64; nblk];
            let mut later = vec![0u64; 2 * nblk];
            let mut out = vec![Span::default(); n];

            // 1. Isolated classify kernels (same-binary comparison)
            run_case(&cfg, "kern_classify_hw", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                kernels::handwritten::classify(t, &mut tags);
                black_box(tags.as_slice());
                tags[n - 1] as usize
            });
            run_case(&cfg, "kern_classify_safe", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                kernels::safe::classify(t, &mut tags);
                black_box(tags.as_slice());
                tags[n - 1] as usize
            });
            run_case(&cfg, "kern_classify_scalar", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                classify_scalar(t, &mut tags);
                black_box(tags.as_slice());
                tags[n - 1] as usize
            });

            // Pre-classify once for isolated simd & splitter-only microbenchmarks
            classify(&text, &mut tags);

            // 2. Isolated 64B SIMD kernels (same-binary comparison, swept across all full 64B blocks)
            let full_bytes = (n / 64) * 64;
            if full_bytes >= 64 {
                run_case(&cfg, "kern_eq64_hw", dist, size_label, full_bytes, || {
                    let t = black_box(text.as_slice());
                    let b = black_box(b' ');
                    let mut acc = 0u64;
                    for base in (0..full_bytes).step_by(64) {
                        acc ^= kernels::handwritten::eq64(t, base, b);
                    }
                    acc as usize
                });
                run_case(&cfg, "kern_eq64_safe", dist, size_label, full_bytes, || {
                    let t = black_box(text.as_slice());
                    let b = black_box(b' ');
                    let mut acc = 0u64;
                    for base in (0..full_bytes).step_by(64) {
                        acc ^= kernels::safe::eq64(t, base, b);
                    }
                    acc as usize
                });
                run_case(&cfg, "kern_any64_hw", dist, size_label, full_bytes, || {
                    let t = black_box(text.as_slice());
                    let b = black_box(0xFFu8); // miss -> exercises full 64B scan
                    let mut acc = 0usize;
                    for base in (0..full_bytes).step_by(64) {
                        acc += usize::from(kernels::handwritten::any64(t, base, b));
                    }
                    acc
                });
                run_case(&cfg, "kern_any64_safe", dist, size_label, full_bytes, || {
                    let t = black_box(text.as_slice());
                    let b = black_box(0xFFu8);
                    let mut acc = 0usize;
                    for base in (0..full_bytes).step_by(64) {
                        acc += usize::from(kernels::safe::any64(t, base, b));
                    }
                    acc
                });
                run_case(
                    &cfg,
                    "kern_build64_none_hw",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::handwritten::build64::<{ AUX_NONE }, false>(
                                t, g, base, l, code, false,
                            );
                            code = next_c;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2;
                        }
                        acc as usize
                    },
                );
                run_case(
                    &cfg,
                    "kern_build64_none_safe",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::safe::build64::<{ AUX_NONE }, false>(
                                t, g, base, l, code, false,
                            );
                            code = next_c;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2;
                        }
                        acc as usize
                    },
                );
                run_case(
                    &cfg,
                    "kern_build64_slash_p3_hw",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::handwritten::build64::<{ AUX_SLASH }, true>(
                                t, g, base, l, code, false,
                            );
                            code = next_c;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2 ^ blk.p3 ^ blk.aux;
                        }
                        acc as usize
                    },
                );
                run_case(
                    &cfg,
                    "kern_build64_slash_p3_safe",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::safe::build64::<{ AUX_SLASH }, true>(
                                t, g, base, l, code, false,
                            );
                            code = next_c;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2 ^ blk.p3 ^ blk.aux;
                        }
                        acc as usize
                    },
                );
                run_case(
                    &cfg,
                    "kern_build64_cjk_hw",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        let mut aux = false;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::handwritten::build64::<{ AUX_CJK }, false>(
                                t, g, base, l, code, aux,
                            );
                            code = next_c;
                            aux = (blk.aux >> 63) != 0;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2 ^ blk.aux;
                        }
                        acc as usize
                    },
                );
                run_case(
                    &cfg,
                    "kern_build64_cjk_safe",
                    dist,
                    size_label,
                    full_bytes,
                    || {
                        let t = black_box(text.as_slice());
                        let g = black_box(tags.as_slice());
                        let l = black_box(&bench_lut);
                        let mut acc = 0u64;
                        let mut code = 0u8;
                        let mut aux = false;
                        for base in (0..full_bytes).step_by(64) {
                            let (blk, next_c) = kernels::safe::build64::<{ AUX_CJK }, false>(
                                t, g, base, l, code, aux,
                            );
                            code = next_c;
                            aux = (blk.aux >> 63) != 0;
                            acc ^= blk.cont ^ blk.p0 ^ blk.p1 ^ blk.p2 ^ blk.aux;
                        }
                        acc as usize
                    },
                );
            }

            // 3. Literal matchers (exercises simd::any64 / simd::eq64)
            run_case(&cfg, "literal_space", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                lit_space.matches(t).count()
            });
            run_case(&cfg, "literal_rare_word", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                lit_word.matches(t).count()
            });

            // 4. class_runs_into (exercises build_block::<AUX_NONE, false> + minimal algebra)
            run_case(&cfg, "class_runs_ws", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                let g = black_box(tags.as_slice());
                let k = class_runs_into::<{ mask::WS }, 0, { mask::WORD }>(
                    t,
                    g,
                    &mut starts,
                    &mut flag,
                    &mut out,
                );
                black_box(&out[..k]);
                k
            });

            // 5. Splitter-only (pre-classified tags)
            run_case(&cfg, "split_gpt2", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                let g = black_box(tags.as_slice());
                let k = bitcannon_byte_level(t, g, &mut starts, &mut flag, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "split_cl100k", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                let g = black_box(tags.as_slice());
                let k = bitcannon_cl100k(t, g, &mut starts, &mut flag, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "split_o200k", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                let g = black_box(tags.as_slice());
                let k = bitcannon_o200k(t, g, &mut starts, &mut flag, &mut later, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "split_deepseek", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                let g = black_box(tags.as_slice());
                let k = bitcannon_deepseek(t, g, &mut starts, &mut out);
                black_box(&out[..k]);
                k
            });

            // 6. End-to-end (classify + splitter)
            run_case(&cfg, "e2e_gpt2", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                classify(t, &mut tags);
                let k = bitcannon_byte_level(t, &tags, &mut starts, &mut flag, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "e2e_cl100k", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                classify(t, &mut tags);
                let k = bitcannon_cl100k(t, &tags, &mut starts, &mut flag, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "e2e_o200k", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                classify(t, &mut tags);
                let k = bitcannon_o200k(t, &tags, &mut starts, &mut flag, &mut later, &mut out);
                black_box(&out[..k]);
                k
            });
            run_case(&cfg, "e2e_deepseek", dist, size_label, n, || {
                let t = black_box(text.as_slice());
                classify(t, &mut tags);
                let k = bitcannon_deepseek(t, &tags, &mut starts, &mut out);
                black_box(&out[..k]);
                k
            });
        }
    }
}
