//! BBT milestone 9 — Metal pretokenization prototype harness.
//!
//! Ports the qwen4 pretokenization path (classify stays on CPU; build+rule+emit
//! run as Metal kernels) and gates it on the track's parity contract: the GPU
//! span stream must fold (fnv1a over `(count, start, end)` triples — the bench's
//! `SpanChecksum`) to the SAME value as the CPU `bitcannon_qwen4` path on the
//! same corpus.
//!
//! Usage:
//!   bbt-metal --corpus <text-file> [--mode cpu|gpu|both] [--repeat N]
//!             [--min-gap BLOCKS] [--chunk-words N] [--sweep]
//!
//! `--sweep` runs the systematic parity gate instead of a corpus: every 1/2/3-byte
//! sequence (all byte values — LUT coverage), phase-shifted adversarial constructs
//! (straddling chars, ws/digit runs, contractions at every block phase), and a
//! sampled 4-byte sweep.

use std::time::Instant;

use bbt_metal::{
    selftest, gpu_segments, lut_qwen4, CHUNK_WORDS, MIN_GAP_BLOCKS, Span,
    bbt_metal_carries_out, bbt_metal_debug_carries, bbt_metal_emit_only, bbt_metal_free,
    bbt_metal_patch, bbt_metal_run, bbt_metal_selftest_out, bbt_metal_setup,
    bbt_metal_split_only, bbt_metal_starts, bbt_metal_spans,
};

// ── span checksum (the bench's SpanChecksum contract) ───────────────────────

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct SpanChecksum {
    fnv: u64,
    count: u64,
}

impl SpanChecksum {
    fn fold(&mut self, spans: &[Span]) {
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

// ── CPU path ────────────────────────────────────────────────────────────────

struct CpuScratch {
    tags: Vec<u8>,
    starts: Vec<u64>,
    flags: Vec<u64>,
    spans: Vec<Span>,
}

fn cpu_split(text: &[u8], sc: &mut CpuScratch) -> (usize, std::time::Duration, std::time::Duration) {
    let n = text.len();
    sc.tags.clear();
    sc.tags.resize(n, 0);
    let words = n.div_ceil(64) + 1;
    sc.starts.clear();
    sc.starts.resize(words, 0);
    sc.flags.clear();
    sc.flags.resize(words, 0);
    sc.spans.clear();
    sc.spans.resize(n + 1, Span::default());
    let t0 = Instant::now();
    bitcannon::classify::classify(text, &mut sc.tags[..n]);
    let t_classify = t0.elapsed();
    let t0 = Instant::now();
    let k = bitcannon::bitcannon_qwen4(
        text,
        &sc.tags[..n],
        &mut sc.starts[..words],
        &mut sc.flags[..words],
        &mut sc.spans[..n + 1],
    );
    let t_split = t0.elapsed();
    (k, t_classify, t_split)
}

// ── sweep corpora (the systematic parity gate) ──────────────────────────────

fn sweep_corpus() -> Vec<u8> {
    // The parity contract is valid UTF-8 (the pipeline's actual domain: the bench
    // reads a String, the encode API never sees invalid bytes). On valid UTF-8 the
    // CPU's NEON build fill (two-step, covers cont runs <= 3 — exactly what a
    // 4-byte char allows) is bit-identical to the scalar reference the GPU ports;
    // on INVALID utf-8 with long cont runs the CPU's NEON fast path and its own
    // scalar tail path already diverge, so invalid sequences are out of contract
    // (documented in BBT-M9-REPORT.md).
    let mut v: Vec<u8> = Vec::with_capacity(12 << 20);
    // ASCII: every byte value 0x00..=0x7F, phase-shifted.
    for phase in 0..64 {
        v.extend(std::iter::repeat(b'a').take(phase));
        for b in 0u8..=0x7F {
            v.push(b);
        }
    }
    // All valid 2-byte sequences (C2..DF leads), phase-shifted.
    for phase in 0..8 {
        v.extend(std::iter::repeat(b'x').take(phase * 8));
        for a in 0xC2u8..=0xDF {
            for b in 0x80u8..=0xBF {
                v.push(a);
                v.push(b);
            }
        }
    }
    // All valid 3-byte sequences (excluding overlongs and surrogates), phase-shifted.
    for phase in 0..8 {
        v.extend(std::iter::repeat(b'y').take(phase * 8));
        for a in 0xE0u8..=0xEF {
            let (lo, hi) = match a {
                0xE0 => (0xA0, 0xBF), // no overlongs (E0 80..9F), no surrogates here
                0xED => (0x80, 0x9F), // no surrogates (ED A0..BF)
                _ => (0x80, 0xBF),
            };
            for b in lo..=hi {
                for c in 0x80u8..=0xBF {
                    v.push(a);
                    v.push(b);
                    v.push(c);
                }
            }
        }
    }
    // Valid 4-byte sequences (F0..F4 with overlong/surrogate bounds), single pass.
    for a in 0xF0u8..=0xF4 {
        let (lo, hi) = match a {
            0xF0 => (0x90, 0xBF), // no overlongs
            0xF4 => (0x80, 0x8F), // no > U+10FFFF
            _ => (0x80, 0xBF),
        };
        for b in lo..=hi {
            for c in 0x80u8..=0xBF {
                for d in 0x80u8..=0xBF {
                    v.push(a);
                    v.push(b);
                    v.push(c);
                    v.push(d);
                }
            }
        }
    }
    // Adversarial constructs at every block phase: straddling chars, ws/digit
    // runs, contractions, marks, CJK, emoji — each placed at every phase of a
    // 64-byte block so its critical bytes land on block edges. All valid UTF-8.
    let constructs: &[&[u8]] = &[
        b" ",
        b"\n",
        b"\r\n",
        b"\t",
        b"\xc2\xa0", // NBSP (2-byte ws)
        b"\xe2\x80\x80", // U+2000 (3-byte ws)
        b"\xe2\x80\xa8", // U+2028 line separator (ws)
        b"\xc2\x85", // NEL
        b"1234567890", // digit run
        b"\xd6\xa00", // Arabic-Indic digit + ASCII
        b"'s",
        b"'t",
        b"'re",
        b"'ve",
        b"'m",
        b"'ll",
        b"'d",
        b"'\xc5\xbfs", // long-s contraction
        b"'",
        b"\xd0\x9f", // Cyrillic letter
        b"\xe4\xb8\x80", // CJK letter
        b"\xcc\x81", // combining mark
        b"\xf0\x9f\x98\x80", // emoji (4-byte)
        b"!",
        b".",
        b"\xe2\x80\x99", // U+2019 right quote (punctuation)
        b"ab\xc2\xa0cd", // ws mid-token
        b"1\xc2\xa02", // digit + ws
        b"\xc2\xa0\xc2\xa0", // doubled NBSP
        b"'s't", // chained contractions
        b"\xe4\xb8\x80\xe4\xb8\x81\xe4\xb8\x82", // CJK run (3 chars, 9 bytes)
        b"\xf0\x9f\x98\x80\xf0\x9f\x98\x81", // emoji run (2 chars, 8 bytes)
    ];
    for phase in 0..64 {
        for con in constructs {
            v.extend(std::iter::repeat(b'q').take(phase));
            v.extend_from_slice(con);
            v.extend_from_slice(b"tail");
        }
    }
    v
}

// ── main ────────────────────────────────────────────────────────────────────

fn main() {
    let mut corpus: Option<String> = None;
    let mut mode = "both";
    let mut repeat = 5usize;
    let mut min_gap = MIN_GAP_BLOCKS;
    let mut chunk_words = CHUNK_WORDS;
    let mut sweep = false;
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        let mut value = || argv.next().unwrap_or_else(|| panic!("--{arg} needs a value"));
        match arg.as_str() {
            "--corpus" => corpus = Some(value()),
            "--mode" => mode = value().leak(),
            "--repeat" => repeat = value().parse().unwrap(),
            "--min-gap" => min_gap = value().parse().unwrap(),
            "--chunk-words" => chunk_words = value().parse().unwrap(),
            "--sweep" => sweep = true,
            other => panic!("unknown argument {other}"),
        }
    }

    // Init Metal.
    let (m, dev) = bbt_metal::create();
    println!("metal device: {dev}");
    if !selftest(m) {
        panic!("kernel selftest failed");
    }
    println!("selftest: OK (ctz/clz/popcount/reverse_bits/to_lead)");

    let lut = lut_qwen4();
    let lut_u32: Vec<u32> = lut.to_vec();

    let bytes: Vec<u8> = if sweep {
        sweep_corpus()
    } else {
        let path = corpus.expect("--corpus is required (or --sweep)");
        std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
    };
    let n = bytes.len();
    println!("corpus: {n} bytes{} ", if sweep { " (sweep)" } else { "" });

    // Benchmark hygiene: report the machine's load at measurement time (a quiet
    // GPU/machine is the precondition; the caveat goes in the report).
    let loadavg = std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    println!("load    : {loadavg}");

    // ── CPU path: checksum + scratch ──
    let mut sc = CpuScratch {
        tags: vec![],
        starts: vec![],
        flags: vec![],
        spans: vec![],
    };
    let (k_cpu, t_cpu_classify, t_cpu_split) = cpu_split(&bytes, &mut sc);
    let mut chk_cpu = SpanChecksum::default();
    chk_cpu.fold(&sc.spans[..k_cpu]);
    println!(
        "cpu   : split {t_cpu_split:.3?} ({:.2} GB/s)  classify {t_cpu_classify:.3?} ({:.2} GB/s)",
        n as f64 / t_cpu_split.as_secs_f64() / 1e9,
        n as f64 / t_cpu_classify.as_secs_f64() / 1e9,
    );
    println!("cpu   : span checksum {}", chk_cpu.report());

    // ── GPU path ──
    let (seg_lo, seg_hi) = gpu_segments(&sc.tags[..n], n, min_gap);
    let nseg = seg_lo.len();
    println!("gpu   : segments {nseg} (min-gap {min_gap} blocks), chunk {chunk_words} words");
    let rc = unsafe {
        bbt_metal_setup(
            m,
            bytes.as_ptr(),
            n as u32,
            sc.tags.as_ptr(),
            lut_u32.as_ptr(),
            seg_lo.as_ptr(),
            seg_hi.as_ptr(),
            nseg as u32,
            chunk_words,
        )
    };
    assert_eq!(rc, 0, "bbt_metal_setup failed: {rc}");

    // Warm-up + timed runs, interleaved with CPU passes (A/B discipline).
    // The scan is deterministic from the tags — measure it once and fold it into
    // the GPU end-to-end number (classify is shared CPU work on both paths).
    let t0 = Instant::now();
    let (seg_lo2, seg_hi2) = gpu_segments(&sc.tags[..n], n, min_gap);
    let t_scan = t0.elapsed();
    assert_eq!((seg_lo2.len(), seg_hi2.len()), (nseg, nseg));
    let _ = (seg_lo2, seg_hi2);

    let mut gpu_times: Vec<std::time::Duration> = Vec::new();
    let mut cpu_classify_times: Vec<std::time::Duration> = Vec::new();
    let mut cpu_split_times: Vec<std::time::Duration> = Vec::new();
    let mut chk_gpu = SpanChecksum::default();
    let mut gpu_spans: Vec<Span> = Vec::new();
    for r in 0..repeat {
        // CPU pass (classify + split, interleaved as one stage).
        let (k, t_classify, t_split) = cpu_split(&bytes, &mut sc);
        cpu_classify_times.push(t_classify);
        cpu_split_times.push(t_split);
        if r == 0 {
            let _ = k;
        }
        // GPU pass (kernels only; buffers resident).
        let t0 = Instant::now();
        let rc = unsafe { bbt_metal_run(m) };
        assert_eq!(rc, 0, "bbt_metal_run failed: status {rc}");
        let t_gpu = t0.elapsed();
        gpu_times.push(t_gpu);
        if std::env::var("BBT_METAL_STAGE").is_ok() {
            // Stage breakdown in the interleaved context: split+patch, then emit.
            let t0 = Instant::now();
            assert_eq!(unsafe { bbt_metal_split_only(m) }, 0);
            let d_sp = t0.elapsed();
            let t0 = Instant::now();
            assert_eq!(unsafe { bbt_metal_emit_only(m) }, 0);
            let d_em = t0.elapsed();
            eprintln!(
                "stage[{r}]: full={:.2}ms split+patch={:.2}ms emit={:.2}ms",
                t_gpu.as_secs_f64() * 1e3,
                d_sp.as_secs_f64() * 1e3,
                d_em.as_secs_f64() * 1e3
            );
        }
        // Checksum on the first pass (spans are deterministic).
        if r == 0 {
            let nblk = n.div_ceil(64);
            let starts = unsafe { std::slice::from_raw_parts(bbt_metal_starts(m), nblk) };
            let patch = unsafe { std::slice::from_raw_parts(bbt_metal_patch(m), nblk) };
            // Span count = popcount of the EFFECTIVE bitmap (starts | deferred
            // patch OR — the emit kernels apply it; the raw starts buffer does
            // not carry it).
            let count: usize = (0..nblk)
                .map(|w| {
                    let mut m = starts[w];
                    if w + 1 < nblk {
                        m |= patch[w + 1];
                    }
                    m.count_ones() as usize
                })
                .sum();
            gpu_spans.resize(count, Span::default());
            let src = unsafe {
                std::slice::from_raw_parts(bbt_metal_spans(m) as *const Span, count)
            };
            gpu_spans.copy_from_slice(src);
            chk_gpu.fold(&gpu_spans);
            println!("gpu   : span checksum {}", chk_gpu.report());
        }
    }

    let med = |v: &mut Vec<std::time::Duration>| -> std::time::Duration {
        v.sort();
        v[v.len() / 2]
    };
    println!("gpu   : run times (ms): {:?}", gpu_times.iter().map(|d| d.as_secs_f64() * 1e3).collect::<Vec<f64>>());
    let cpu_classify_med = med(&mut cpu_classify_times);
    let cpu_split_med = med(&mut cpu_split_times);
    let gpu_run_med = med(&mut gpu_times);
    let cpu_stage = cpu_classify_med + cpu_split_med;
    let gpu_e2e = cpu_classify_med + t_scan + gpu_run_med;
    let gb = |d: std::time::Duration| n as f64 / d.as_secs_f64() / 1e9;
    println!(
        "A/B   : cpu split-stage {:.2} GB/s   gpu end-to-end {:.2} GB/s ({:.1}x)   gpu kernels-only {:.2} GB/s",
        gb(cpu_stage), gb(gpu_e2e),
        cpu_stage.as_secs_f64() / gpu_e2e.as_secs_f64(), gb(gpu_run_med),
    );
    println!(
        "      : cpu classify {:.2} + split {:.2}   |   gpu classify {:.2} + scan + kernels {:.2}",
        gb(cpu_classify_med), gb(cpu_split_med), gb(cpu_classify_med), gb(gpu_run_med),
    );

    // Kernel-only numbers (split+patch, then emit) on the final buffers.
    let mut t_split_only = std::time::Duration::MAX;
    let mut t_emit_only = std::time::Duration::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        assert_eq!(unsafe { bbt_metal_split_only(m) }, 0);
        let d = t0.elapsed();
        if d < t_split_only { t_split_only = d; }
        let t0 = Instant::now();
        assert_eq!(unsafe { bbt_metal_emit_only(m) }, 0);
        let d = t0.elapsed();
        if d < t_emit_only { t_emit_only = d; }
    }
    println!(
        "gpu   : split+patch {:.2} GB/s   emit {:.2} GB/s",
        n as f64 / t_split_only.as_secs_f64() / 1e9,
        n as f64 / t_emit_only.as_secs_f64() / 1e9,
    );

    // ── debug: GPU per-block carry dump ──
    if std::env::var("BBT_METAL_CARRIES").is_ok() {
        assert_eq!(unsafe { bbt_metal_debug_carries(m) }, 0);
        let nblk = n.div_ceil(64);
        let dump = unsafe { std::slice::from_raw_parts(bbt_metal_carries_out(m), nblk * 6) };
        for bi in 0..nblk {
            let d = &dump[bi * 6..bi * 6 + 6];
            println!(
                "blk {bi:3}: flags={:02x} since={} anl={} contr0={:016x} contr1={:016x} st={:016x}",
                d[0], d[1], d[2] as i64, d[3], d[4], d[5]
            );
        }
    }

    // ── debug: tags + CPU starts around a window ──
    if let Some(w) = std::env::var("BBT_METAL_TAGS").ok() {
        let mut it = w.split(':');
        let w0: usize = it.next().and_then(|v| v.parse().ok()).unwrap_or(96);
        let w1: usize = it.next().and_then(|v| v.parse().ok()).unwrap_or(112);
        print!("tags[{}..{}]: ", w0, w1);
        for i in w0..w1 { print!("{:02x} ", sc.tags[i]); }
        println!();
        print!("text: ");
        for i in w0..w1 { print!("{:02x} ", bytes[i]); }
        println!();
        let nblk = n.div_ceil(64);
        let gpu_starts = unsafe { std::slice::from_raw_parts(bbt_metal_starts(m), nblk) };
        for w in 0..nblk.min(6) {
            let mark = if sc.starts[w] != gpu_starts[w] { "  <<< DIFF" } else { "" };
            println!("blk {w}: cpu={:016x} gpu={:016x}{mark}", sc.starts[w], gpu_starts[w]);
        }
    }

    // ── debug: bitmap diff ──
    if std::env::var("BBT_METAL_DEBUG").is_ok() {
        let nblk = n.div_ceil(64);
        let gpu_starts = unsafe { std::slice::from_raw_parts(bbt_metal_starts(m), nblk) };
        let mut diffs = 0;
        for w in 0..nblk {
            if gpu_starts[w] != sc.starts[w] {
                diffs += 1;
                let extra = gpu_starts[w] & !sc.starts[w];
                let missing = sc.starts[w] & !gpu_starts[w];
                println!(
                    "diff blk {w}: gpu={:016x} cpu={:016x} extra={:016x} missing={:016x}",
                    gpu_starts[w], sc.starts[w], extra, missing
                );
                if diffs >= 12 { break; }
            }
        }
        println!("diff words: {diffs} (shown up to 12)");
    }

    // ── debug: span mismatch census ──
    if std::env::var("BBT_METAL_CENSUS").is_ok() && chk_gpu != chk_cpu {
        let n = gpu_spans.len().min(k_cpu);
        let mut firsts: Vec<usize> = Vec::new();
        let mut mism = 0;
        for i in 0..n {
            if gpu_spans[i] != sc.spans[i] {
                mism += 1;
                if firsts.len() < 6 { firsts.push(i); }
            }
        }
        println!("census: {mism} mismatched spans of {n}; firsts: {firsts:?}");
        for &i in &firsts {
            println!(
                "  [{i}] gpu=({}, {}) cpu=({}, {}) gpu_bytes={:?} cpu_bytes={:?}",
                gpu_spans[i].start, gpu_spans[i].end, sc.spans[i].start, sc.spans[i].end,
                std::str::from_utf8(&bytes[gpu_spans[i].start as usize..gpu_spans[i].end as usize]).unwrap_or("?"),
                std::str::from_utf8(&bytes[sc.spans[i].start as usize..sc.spans[i].end as usize]).unwrap_or("?"),
            );
        }
    }

    // ── debug: first divergent span ──
    if std::env::var("BBT_METAL_SPANDIFF").is_ok() && chk_gpu != chk_cpu {
        let n = gpu_spans.len().min(k_cpu);
        for i in 0..n {
            if gpu_spans[i] != sc.spans[i] {
                println!(
                    "span[{i}]: gpu=({}, {}) cpu=({}, {})  bytes: gpu={:?} cpu={:?}",
                    gpu_spans[i].start, gpu_spans[i].end, sc.spans[i].start, sc.spans[i].end,
                    &bytes[gpu_spans[i].start as usize..gpu_spans[i].end as usize],
                    &bytes[sc.spans[i].start as usize..sc.spans[i].end as usize],
                );
                break;
            }
        }
        if gpu_spans.len() != k_cpu {
            println!("span count differs: gpu={} cpu={}", gpu_spans.len(), k_cpu);
        }
    }

    // ── verdict ──
    if chk_gpu == chk_cpu {
        println!("PARITY: OK — GPU spans bit-identical to the CPU path ({})", chk_cpu.report());
    } else {
        println!(
            "PARITY: MISMATCH — cpu {} vs gpu {}",
            chk_cpu.report(),
            chk_gpu.report()
        );
        std::process::exit(1);
    }

    unsafe { bbt_metal_free(m) };
}
// debug
