//! Equivalence harness: a digest of every grammar's spans over real corpora, to diff two builds.
//! `cargo run --release --example spans -- corpus1.txt corpus2.txt ... > digests.txt`
//!
//! Per corpus and grammar it hashes the spans of three input shapes:
//! - `whole`: the corpus as one input;
//! - `shift`: the corpus from start offsets 1, 7 and 33 (rounded up to a char boundary), which
//!   moves every byte to a different position in its 64-byte block;
//! - `pieces`: the corpus cut at char boundaries into pseudo-random 1..=400-byte inputs, each
//!   tokenized on its own — short inputs and partial last blocks, as real callers send them.
use bitcannon::{Span, classify::classify};
use std::hash::{DefaultHasher, Hash, Hasher};

type Grammar = fn(&[u8], &[u8], &mut Scratch) -> usize;

struct Scratch {
    starts: Vec<u64>,
    flag: Vec<u64>,
    later: Vec<u64>,
    out: Vec<Span>,
}

const GRAMMARS: [(&str, Grammar); 8] = [
    ("gpt2", |t, g, s| {
        bitcannon::bitcannon_byte_level(t, g, &mut s.starts, &mut s.flag, &mut s.out)
    }),
    ("cl100k", |t, g, s| {
        bitcannon::bitcannon_cl100k(t, g, &mut s.starts, &mut s.flag, &mut s.out)
    }),
    ("qwen", |t, g, s| {
        bitcannon::bitcannon_qwen(t, g, &mut s.starts, &mut s.flag, &mut s.out)
    }),
    ("qwen4", |t, g, s| {
        bitcannon::bitcannon_qwen4(t, g, &mut s.starts, &mut s.flag, &mut s.out)
    }),
    ("o200k", |t, g, s| {
        bitcannon::bitcannon_o200k(t, g, &mut s.starts, &mut s.flag, &mut s.later, &mut s.out)
    }),
    ("kimi", |t, g, s| {
        bitcannon::bitcannon_kimi(t, g, &mut s.starts, &mut s.flag, &mut s.later, &mut s.out)
    }),
    ("tekken", |t, g, s| {
        bitcannon::bitcannon_tekken(t, g, &mut s.starts, &mut s.flag, &mut s.later, &mut s.out)
    }),
    ("deepseek", |t, g, s| {
        bitcannon::bitcannon_deepseek(t, g, &mut s.starts, &mut s.out)
    }),
];

fn boundary(text: &[u8], mut i: usize) -> usize {
    while i < text.len() && (text[i] & 0xC0) == 0x80 {
        i += 1;
    }
    i
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let cap = paths
        .iter()
        .map(|p| std::fs::metadata(p).unwrap().len() as usize)
        .max()
        .expect("corpus paths")
        + 64;
    let mut s = Scratch {
        starts: vec![0; cap.div_ceil(64) + 1],
        flag: vec![0; cap.div_ceil(64) + 1],
        later: vec![0; 2 * cap.div_ceil(64) + 2],
        out: vec![Span::default(); cap + 1],
    };
    let mut tags = vec![0u8; cap];
    for path in &paths {
        let text = std::fs::read(path).unwrap();
        let name = std::path::Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy();
        // the inputs of each shape, as byte ranges of `text`
        let mut shapes: Vec<(&str, Vec<(usize, usize)>)> = vec![("whole", vec![(0, text.len())])];
        shapes.push((
            "shift",
            [1, 7, 33]
                .iter()
                .map(|&o| (boundary(&text, o), text.len()))
                .collect(),
        ));
        let (mut pieces, mut at, mut x) = (Vec::new(), 0usize, 0x9E37_79B9_7F4A_7C15u64);
        while at < text.len() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let end = boundary(&text, (at + 1 + (x % 400) as usize).min(text.len()));
            pieces.push((at, end));
            at = end;
        }
        shapes.push(("pieces", pieces));
        for (g, run) in GRAMMARS {
            for (shape, inputs) in &shapes {
                let mut h = DefaultHasher::new();
                let mut count = 0usize;
                for &(a, b) in inputs {
                    let t = &text[a..b];
                    classify(t, &mut tags[..t.len()]);
                    let n = run(t, &tags[..t.len()], &mut s);
                    s.out[..n].hash(&mut h);
                    count += n;
                }
                println!(
                    "{name:>24} {g:>8} {shape:>6} spans={count:>9} digest={:016x}",
                    h.finish()
                );
            }
        }
    }
}
