//! Portable block kernels: 64 tag/text bytes → the bitstreams of one [`Blk`], plus the byte-match
//! bitmaps the literal splitter needs.
//!
//! There is no `unsafe`, no `core::arch` and no `asm!` here: plain Rust over `&[u8; 64]` blocks,
//! in shapes LLVM vectorizes (or, where vectorizing loses, keeps as branch-free scalar code) on
//! every target. The three things the old per-arch kernels needed intrinsics for:
//!
//! - **movemask** (`pmovmskb` / NEON's `vpaddq` fold). Stable Rust cannot spell `<64 x i1>` →
//!   `i64`, and LLVM does not recognise `m |= (x == b) << i` as one (it vectorizes that loop in
//!   64-bit lanes). [`gather`] isolates one bit per byte and collects eight per `u64` word with a
//!   multiply. The compares feeding it vectorize; the gather stays scalar.
//! - **tag → code lookup** (`pshufb` ×4 / `vqtbl4q`). No target-independent IR becomes a byte
//!   shuffle, so this is one L1 load per byte — from [`Lut::wide`](crate::Lut), a table built at
//!   compile time that spreads each code's bits a byte apart, so eight OR-ed, lane-shifted loads
//!   leave all of a word's bit-planes in one register. No second extraction pass.
//! - **continuation fill** (`alignr` / `vext` + blend, twice). Done *after* extraction, in the
//!   bitstream domain, with one carry-propagating add per plane — see [`fill`]. That is exact for
//!   any run length, where the old two-step lane shift stopped at three continuation bytes.
//!
//! Byte-exact with [`crate::build_block_scalar`] (`tests::build64_matches_scalar`).
use crate::{AUX_CJK, AUX_NONE, AUX_SLASH, Blk, Lut, lead_run};

#[cfg(target_arch = "x86_64")]
mod avx2;

/// One full block of `s` starting at `base`. The single bounds check every kernel pays.
#[inline(always)]
fn block(s: &[u8], base: usize) -> &[u8; 64] {
    s[base..base + 64].try_into().expect("full block")
}

/// The high bit of each of 64 bytes, as a bitmap (`movemask`): [`gather`] of bit 7. (Measured
/// against a shift-OR fold, which LLVM vectorizes but then moves to scalar registers lane by lane,
/// and against stride-2 halving rounds, which it scalarizes: both slower.)
#[inline(always)]
pub(crate) fn pack(lanes: &[u8; 64]) -> u64 {
    gather(lanes, 7)
}

/// Bit `k` of each of 64 bytes, as a bitmap. Per `u64` word of eight lanes: isolate bit `k` of
/// every byte, then one multiply drops byte `j`'s bit at position `56 + j`. LLVM keeps this as a
/// scalar `imul` chain (the 64-bit vector multiply it would need does not exist below AVX-512DQ),
/// which is still five branch-free ops per eight lanes.
#[inline(always)]
pub(crate) fn gather(lanes: &[u8; 64], k: u32) -> u64 {
    const LOW: u64 = 0x0101_0101_0101_0101;
    const GATHER: u64 = 0x0102_0408_1020_4080;
    let mut m = 0u64;
    for w in 0..8 {
        let x = u64::from_le_bytes(lanes[w * 8..w * 8 + 8].try_into().unwrap());
        m |= (((x >> k) & LOW).wrapping_mul(GATHER) >> 56) << (8 * w);
    }
    m
}

/// `pred` over 64 lanes, as a bitmap. `pred` must be a pure lane function for this to vectorize.
#[inline(always)]
pub(crate) fn bits(pred: impl Fn(usize) -> bool) -> u64 {
    pack(&lanes(|i| if pred(i) { 0xFF } else { 0 }))
}

/// `[f(0), .., f(63)]`. A plain indexed loop, not `core::array::from_fn`: `from_fn`'s
/// drop-guarded iterator is not vectorized once inlined into a kernel this size.
#[inline(always)]
pub(crate) fn lanes(f: impl Fn(usize) -> u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    for (i, x) in a.iter_mut().enumerate() {
        *x = f(i);
    }
    a
}

/// Fill every run of continuation bytes with the bit of the char it continues. `x` holds the
/// bit at every lead (anything at a `cont` lane is ignored); `carry` is the bit of the char open
/// before the block. `seed` marks the first continuation byte of each run whose char has the bit;
/// adding it to `cont` carries through that run, and the XOR leaves exactly the run's bits.
#[inline(always)]
fn fill(x: u64, cont: u64, carry: bool) -> u64 {
    let x = x & !cont;
    let seed = ((x << 1) | u64::from(carry)) & cont;
    x | (cont.wrapping_add(seed) ^ cont) & cont
}

/// 64 bytes of `text[base..]` compared against `b`, as a bitmap.
#[inline]
pub(crate) fn eq64_portable(text: &[u8], base: usize, b: u8) -> u64 {
    let c = block(text, base);
    bits(|i| c[i] == b)
}

/// Is `b` anywhere in `text[base..base + 64]`? An OR-reduction of the compares: the gate in front of
/// [`eq64`], cheaper than the full pack.
#[inline]
pub(crate) fn any64_portable(text: &[u8], base: usize, b: u8) -> bool {
    block(text, base)
        .iter()
        .fold(0u8, |a, &x| a | u8::from(x == b))
        != 0
}

/// deepseek Split-2's CJK range on the raw bytes, at every lead of the block: Hiragana/Katakana
/// U+3040..30FF is E3 [81-83] xx; Han U+4E00..9FA5 is E4 [B8-BF] xx / E5-E8 xx xx / E9 [80-BD] xx /
/// E9 BE [80-A5]. A lane reads two bytes past itself, so the window runs two bytes into the next
/// block, zero-padded at the end of the input. Same predicate as [`crate::is_cjk_at`].
#[inline(always)]
fn cjk_leads(text: &[u8], base: usize, kernel: impl FnOnce(&[u8; 66]) -> u64) -> u64 {
    // Borrow the window in place when the input holds it all: copying it out costs a `memcpy`
    // call (variable length), and loads that then stall on store forwarding.
    // One kernel call site, so the kernel is inlined once.
    let mut tail = [0u8; 66];
    let w: &[u8; 66] = match text.get(base..base + 66) {
        Some(w) => w.try_into().unwrap(),
        None => {
            tail[..text.len() - base].copy_from_slice(&text[base..]);
            &tail
        }
    };
    let leads = kernel(w);
    // `is_cjk_at` needs all three bytes in the input; refuse a truncated tail.
    let lim = text.len().saturating_sub(base + 2);
    if lim < 64 {
        leads & ((1u64 << lim) - 1)
    } else {
        leads
    }
}

/// The CJK predicate at each of the 64 leads of a [`cjk_leads`] window, in portable Rust.
#[inline(always)]
fn cjk_bits_portable(w: &[u8; 66]) -> u64 {
    bits(|i| {
        let (b0, b1, b2) = (w[i], w[i + 1], w[i + 2]);
        let kana = b0 == 0xE3 && b1.wrapping_sub(0x81) <= 2;
        let e4 = b0 == 0xE4 && b1 >= 0xB8;
        let mid = b0.wrapping_sub(0xE5) <= 3;
        let e9 = b0 == 0xE9 && (b1 < 0xBE || (b1 == 0xBE && b2 <= 0xA5));
        kana | e4 | mid | e9
    })
}

/// Build one **full** 64-byte block. `cur_code`/`cur_aux` describe the char open before it, so a
/// block opening mid-char keeps inheriting its lead's class. Returns the block's last filled code.
/// Byte-exact with [`crate::build_block_scalar`]. Runs the AVX2 kernel when this CPU has it.
#[inline(always)]
pub(crate) fn build64<const AUX: u8, const P3: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &Lut,
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = crate::isa::v3() {
        return avx2::build64::<AUX, P3>(v, text, tags, base, lut, cur_code, cur_aux);
    }
    build64_portable::<AUX, P3>(text, tags, base, lut, cur_code, cur_aux)
}

/// 64 bytes of `text[base..]` compared against `b`, as a bitmap.
#[inline(always)]
pub(crate) fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = crate::isa::v3() {
        return avx2::eq64(v, text, base, b);
    }
    eq64_portable(text, base, b)
}

/// Is `b` anywhere in `text[base..base + 64]`? Always the portable OR-reduction: compare + OR is
/// what LLVM vectorizes well on its own, and inside the AVX2 copy it beats an explicit kernel
/// that has to re-check the ISA token every block.
#[inline(always)]
pub(crate) fn any64(text: &[u8], base: usize, b: u8) -> bool {
    any64_portable(text, base, b)
}

/// [`build64`] in portable Rust.
#[inline(always)]
pub(crate) fn build64_portable<const AUX: u8, const P3: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &Lut,
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    let t = block(tags, base);
    // tag → dense code, already split into planes: `lut.wide` has code bit `k` at bit `8k`, so
    // shifting by the lane and OR-ing eight lanes leaves plane `k` of this word in byte `k`. One
    // load per byte, all in registers, and a `u8` index into 256 entries needs no bounds check.
    let mut r = [0u64; 4];
    for w in 0..8 {
        let mut acc = 0u64;
        for j in 0..8 {
            acc |= u64::from(lut.wide[usize::from(t[w * 8 + j])]) << j;
        }
        for (k, rk) in r.iter_mut().enumerate() {
            *rk |= (acc >> (8 * k) & 0xFF) << (8 * w);
        }
    }
    finish::<AUX, P3>(
        text,
        base,
        r,
        cur_code,
        cur_aux,
        || eq64_portable(text, base, b'/'),
        cjk_bits_portable,
    )
}

/// Everything after the table lookup, shared by both builders: `r[k]` is bit `k` of every lane's
/// unfilled code; `slash` is the block's `/` bitmap, computed only for [`AUX_SLASH`]; `cjk` is the
/// CJK predicate over a [`cjk_leads`] window, run only for [`AUX_CJK`] blocks with a lead byte.
#[inline(always)]
fn finish<const AUX: u8, const P3: bool>(
    text: &[u8],
    base: usize,
    r: [u64; 4],
    cur_code: u8,
    cur_aux: bool,
    slash: impl FnOnce() -> u64,
    cjk: impl FnOnce(&[u8; 66]) -> u64,
) -> (Blk, u8) {
    let [r0, r1, r2, r3] = r;
    let r3 = if P3 { r3 } else { 0 };
    // Code 7 (`CODE_CONT`) is reserved for continuation bytes in every grammar's table (pinned by
    // `tests::luts_reserve_code_7`), so `cont` falls out of the planes: no compare, no extra pass.
    let cont = r0 & r1 & r2 & !r3;
    let plane = |r: u64, k: u32| fill(r, cont, cur_code & (1 << k) != 0);
    let mut b = Blk {
        cont,
        p0: plane(r0, 0),
        p1: plane(r1, 1),
        p2: plane(r2, 2),
        p3: if P3 { plane(r3, 3) } else { 0 },
        aux: 0,
    };
    let last_code =
        ((b.p0 >> 63) | (b.p1 >> 63) << 1 | (b.p2 >> 63) << 2 | (b.p3 >> 63) << 3) as u8;

    match AUX {
        AUX_NONE => {}
        // single ASCII byte: never continued, so no fill.
        AUX_SLASH => b.aux = slash(),
        AUX_CJK => {
            // Every CJK char in the range has a lead in E3..E9: gate the whole test on that.
            let c = block(text, base);
            if c.iter()
                .fold(0u8, |a, &x| a | u8::from(x.wrapping_sub(0xE3) <= 6))
                != 0
            {
                let leads = cjk_leads(text, base, cjk);
                // every char in the range is 3 bytes; one cut by the block edge is picked up on
                // the other side by `cur_aux`.
                b.aux = leads | (leads << 1) | (leads << 2);
            }
            if cur_aux {
                b.aux |= lead_run(cont, !0);
            }
        }
        _ => unreachable!("unknown AUX stream"),
    }
    (b, last_code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_block_scalar;

    /// xorshift: deterministic, no dev-dependency.
    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Text over a byte alphabet weighted towards the CJK leads and continuation bytes, with tags
    /// from the real classifier, so runs of continuation bytes and edge-straddling chars are common.
    fn sample(seed: &mut u64, n: usize) -> (Vec<u8>, Vec<u8>) {
        const PIECES: &[&str] = &[
            "a", "/", " ", "\n", "1", "'", "é", "中", "国", "ぁ", "鿿", "龥", "𝔘", "–", "_",
        ];
        let mut s = String::new();
        while s.len() < n {
            s.push_str(PIECES[(rng(seed) % PIECES.len() as u64) as usize]);
        }
        let text = s.into_bytes();
        let mut tags = vec![0u8; text.len()];
        crate::classify::classify_scalar(&text, &mut tags);
        (text, tags)
    }

    fn check<const AUX: u8, const P3: bool>(text: &[u8], tags: &[u8], lut: &[u8; 64]) {
        let lut = &Lut::new(*lut);
        for base in (0..text.len().saturating_sub(63)).step_by(7) {
            for (code, aux) in [(0, false), (5, true), (lut.code[0x0F], false)] {
                let aux = aux && AUX == AUX_CJK; // only deepseek seeds an aux carry; the rest pass `false`
                let (r, cr) = build_block_scalar::<AUX, P3>(text, tags, base, 64, lut, code, aux);
                // the dispatching builder (AVX2 where the CPU has it) and the portable one
                for (kernel, (a, ca)) in [
                    (
                        "dispatch",
                        build64::<AUX, P3>(text, tags, base, lut, code, aux),
                    ),
                    (
                        "portable",
                        build64_portable::<AUX, P3>(text, tags, base, lut, code, aux),
                    ),
                ] {
                    let ctx =
                        || format!("{kernel} AUX={AUX} P3={P3} base={base} code={code} aux={aux}");
                    assert_eq!(ca, cr, "last code, {}", ctx());
                    for (x, y, n) in [
                        (a.cont, r.cont, "cont"),
                        (a.p0, r.p0, "p0"),
                        (a.p1, r.p1, "p1"),
                        (a.p2, r.p2, "p2"),
                        (a.p3, r.p3, "p3"),
                        (a.aux, r.aux, "aux"),
                    ] {
                        assert_eq!(x, y, "{n}, {}", ctx());
                    }
                }
            }
        }
    }

    #[test]
    fn build64_matches_scalar() {
        let gpt = crate::models::family_gpt::LUT;
        let ds = crate::models::deepseek::LUT;
        let mut o200k = [8u8; 64];
        for (i, v) in o200k.iter_mut().enumerate() {
            *v = (i as u8 * 5) % 16; // every 4-bit code, including bit 3 ...
            if *v == crate::CODE_CONT {
                *v = 15; // ... except the one reserved for continuation bytes
            }
        }
        o200k[0x0F] = crate::CODE_CONT;
        let mut seed = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..40 {
            let (text, tags) = sample(&mut seed, 300);
            check::<{ AUX_NONE }, false>(&text, &tags, &gpt);
            check::<{ AUX_CJK }, false>(&text, &tags, &ds);
            check::<{ AUX_SLASH }, true>(&text, &tags, &o200k);
            check::<{ AUX_NONE }, true>(&text, &tags, &o200k);
        }
    }

    #[test]
    fn match_bitmaps_match_scalar() {
        let mut seed = 7;
        let text: Vec<u8> = (0..4096)
            .map(|_| (rng(&mut seed) % 6) as u8 + b'a')
            .collect();
        for base in 0..text.len() - 64 {
            for b in b'a'..=b'g' {
                let r = (0..64).fold(0u64, |m, i| m | u64::from(text[base + i] == b) << i);
                assert_eq!(eq64(&text, base, b), r);
                assert_eq!(any64(&text, base, b), r != 0);
                assert_eq!(eq64_portable(&text, base, b), r);
                assert_eq!(any64_portable(&text, base, b), r != 0);
            }
        }
    }

    #[test]
    fn gather_extracts_planes() {
        let mut seed = 99;
        for _ in 0..200 {
            let mut l = [0u8; 64];
            l.iter_mut().for_each(|x| *x = rng(&mut seed) as u8);
            for k in 0..8 {
                assert_eq!(gather(&l, k), bits(|i| l[i] >> k & 1 != 0), "plane {k}");
            }
            assert_eq!(pack(&l), gather(&l, 7));
        }
    }

    /// `build64` reads `cont` off the planes as code 7, so every table must give code 7 to the
    /// continuation tag and to nothing else.
    #[test]
    fn luts_reserve_code_7() {
        use crate::models::family_o200k::lut;
        let tables: [(&str, [u8; 64], bool); 4] = [
            ("gpt", crate::models::family_gpt::LUT, false),
            ("deepseek", crate::models::deepseek::LUT, false),
            ("o200k", lut::<false>(), true),
            ("kimi", lut::<true>(), true),
        ];
        for (name, t, p3) in tables {
            for (tag, &c) in t.iter().enumerate() {
                let is7 = if p3 { c == 7 } else { c & 7 == 7 };
                assert_eq!(
                    is7,
                    tag == usize::from(crate::CONT),
                    "{name}: tag {tag:#04x} -> code {c}"
                );
            }
        }
    }

    #[test]
    fn fill_handles_long_runs() {
        // five continuation bytes in a row (malformed): every one inherits, like the scalar walk.
        let cont = 0b111110u64;
        assert_eq!(fill(0b1, cont, false), 0b111111);
        assert_eq!(fill(0, cont, false), 0);
        assert_eq!(fill(0, 0b11, true), 0b11);
        assert_eq!(fill(1 << 63, 0, false), 1 << 63);
    }
}
