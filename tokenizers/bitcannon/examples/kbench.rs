//! Kernel microbench: classify + every grammar + a literal split, GB/s per corpus.
//! `cargo run --release --example kbench -- corpus1.txt corpus2.txt ...`
use bitcannon::{Span, classify::classify};
use std::{hint::black_box, time::Instant};

fn best_of(bytes: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::MAX;
    for _ in 0..15 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    bytes as f64 / best / 1e9
}

fn main() {
    for path in std::env::args().skip(1) {
        let text = std::fs::read(&path).unwrap();
        let n = text.len();
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let mut tags = vec![0u8; n];
        let mut starts = vec![0u64; n.div_ceil(64) + 1];
        let mut flag = vec![0u64; n.div_ceil(64) + 1];
        let mut later = vec![0u64; 2 * n.div_ceil(64) + 2];
        let mut out = vec![Span::default(); n + 1];
        let cls = best_of(n, || classify(black_box(&text), &mut tags));
        let mut row = vec![("classify", cls)];
        macro_rules! g {
            ($label:literal, $e:expr) => {
                row.push((
                    $label,
                    best_of(n, || {
                        black_box($e);
                    }),
                ));
            };
        }
        g!(
            "gpt2",
            bitcannon::bitcannon_byte_level(&text, &tags, &mut starts, &mut flag, &mut out)
        );
        g!(
            "cl100k",
            bitcannon::bitcannon_cl100k(&text, &tags, &mut starts, &mut flag, &mut out)
        );
        g!(
            "qwen4",
            bitcannon::bitcannon_qwen4(&text, &tags, &mut starts, &mut flag, &mut out)
        );
        g!(
            "o200k",
            bitcannon::bitcannon_o200k(&text, &tags, &mut starts, &mut flag, &mut later, &mut out)
        );
        g!(
            "kimi",
            bitcannon::bitcannon_kimi(&text, &tags, &mut starts, &mut flag, &mut later, &mut out)
        );
        g!(
            "deepseek",
            bitcannon::bitcannon_deepseek(&text, &tags, &mut starts, &mut out)
        );
        let lit = bitcannon::literal::Literal::new("\u{2581}".as_bytes()).unwrap();
        g!("literal", lit.matches(&text).count());
        let lit = bitcannon::literal::Literal::new(b"the").unwrap();
        g!("lit-the", lit.matches(&text).count());
        print!("{name:>14}");
        for (k, v) in &row {
            print!("  {k}={v:.2}");
        }
        println!();
    }
}
