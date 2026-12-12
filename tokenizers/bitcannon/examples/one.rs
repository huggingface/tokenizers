//! One classify + one grammar pass, for callgrind. `one <file> <grammar>`
use bitcannon::{Span, classify::classify};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read(&a[1]).unwrap();
    let n = text.len();
    let mut tags = vec![0u8; n];
    let (mut st, mut fl, mut la) = (
        vec![0u64; n / 64 + 2],
        vec![0u64; n / 64 + 2],
        vec![0u64; n / 32 + 4],
    );
    let mut out = vec![Span::default(); n + 1];
    classify(&text, &mut tags);
    let k = match a[2].as_str() {
        "gpt2" => bitcannon::bitcannon_byte_level(&text, &tags, &mut st, &mut fl, &mut out),
        "o200k" => bitcannon::bitcannon_o200k(&text, &tags, &mut st, &mut fl, &mut la, &mut out),
        "deepseek" => bitcannon::bitcannon_deepseek(&text, &tags, &mut st, &mut out),
        _ => 0,
    };
    println!("{k}");
}
