//! NEON block builder: 64 tag bytes + 64 text bytes → the 10 class bitstreams of one [`Blk`].
//!
//! This is the step the paper spends its GPU budget on too — turning bytes into bitstreams. The
//! shape here is a 64×8 bit-matrix transpose done 8 lanes at a time: weight each compare result by
//! its lane's power of two (`POW`) and let three `vpaddq_u8` rounds fold 64 lanes into the 8 bytes
//! of one `u64`. That is ~9 ops per stream per 64 bytes, versus 4 separate 16-bit movemasks.
//!
//! Continuation bytes are resolved **before** extraction (≤3 `vext`+`vbsl`, the same trick
//! `bitcannon::simd_fsm` uses), so every stream comes out *filled* — a multi-byte char sets its bit
//! on all of its bytes. That is what lets the bitstream program read "previous char's class" as a
//! plain `<< 1` with no char-width arithmetic.

use crate::{AUX_NONE, AUX_SLASH, Blk, lead_run};
use core::arch::aarch64::*;

const POW: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

/// 64 lanes of `0x00`/`0xFF` → one `u64`. Three `vpaddq_u8` rounds: lane pairs, then quads, then
/// octets — after which the low 8 bytes of the result are the 8 bytes of the mask, in order.
#[inline(always)]
unsafe fn mm64(v: [uint8x16_t; 4], pow: uint8x16_t) -> u64 {
    unsafe {
        let ab = vpaddq_u8(vandq_u8(v[0], pow), vandq_u8(v[1], pow));
        let cd = vpaddq_u8(vandq_u8(v[2], pow), vandq_u8(v[3], pow));
        let x = vpaddq_u8(ab, cd);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(x, x)))
    }
}

/// 64 bytes of `text[base..]` compared against `b`, as a bitmap. Same fold the block builder uses.
///
/// # Safety
/// `base + 64 <= text.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
    unsafe {
        let pow = vld1q_u8(POW.as_ptr());
        let n = vdupq_n_u8(b);
        mm64(
            [
                vceqq_u8(vld1q_u8(text.as_ptr().add(base)), n),
                vceqq_u8(vld1q_u8(text.as_ptr().add(base + 16)), n),
                vceqq_u8(vld1q_u8(text.as_ptr().add(base + 32)), n),
                vceqq_u8(vld1q_u8(text.as_ptr().add(base + 48)), n),
            ],
            pow,
        )
    }
}

/// Is `b` anywhere in `text[base..base + 64]`? The cheap gate in front of [`eq64`]: the bitmap fold
/// is three serial `vpaddq` rounds, so on a block that holds nothing, skipping the fold is worth
/// more than the compares themselves.
///
/// # Safety
/// `base + 64 <= text.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn any64(text: &[u8], base: usize, b: u8) -> bool {
    unsafe {
        let n = vdupq_n_u8(b);
        let p = text.as_ptr().add(base);
        let a = vorrq_u8(vceqq_u8(vld1q_u8(p), n), vceqq_u8(vld1q_u8(p.add(16)), n));
        let c = vorrq_u8(
            vceqq_u8(vld1q_u8(p.add(32)), n),
            vceqq_u8(vld1q_u8(p.add(48)), n),
        );
        vmaxvq_u8(vorrq_u8(a, c)) != 0
    }
}

/// Fused one-pass NEON block builder reading `text[base..base + 64]` directly (zero `tags` array).
/// When all 64 bytes are ASCII (`< 0x80`), maps bytes directly to dense codes via the compile-time
/// composed `(ascii_lo, ascii_hi)` tables with zero continuation-fill serial dependency and
/// `cont = 0`. When any byte is non-ASCII, classifies just the 64-byte block into an L1 stack
/// buffer and delegates to [`build64`].
///
/// # Safety
/// `base + 64 <= text.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn build64_direct<const AUX: u8, const P3: bool>(
    text: &[u8],
    base: usize,
    lut: &[u8; 64],
    ascii_lo: &[u8; 64],
    ascii_hi: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    unsafe {
        let p = text.as_ptr().add(base);
        let tv = [
            vld1q_u8(p),
            vld1q_u8(p.add(16)),
            vld1q_u8(p.add(32)),
            vld1q_u8(p.add(48)),
        ];
        let any_non_ascii = vmaxvq_u8(vorrq_u8(vorrq_u8(tv[0], tv[1]), vorrq_u8(tv[2], tv[3])));
        if any_non_ascii < 0x80 {
            let pow = vld1q_u8(POW.as_ptr());
            let tlo = vld1q_u8_x4(ascii_lo.as_ptr());
            let thi = vld1q_u8_x4(ascii_hi.as_ptr());
            let sixty4 = vdupq_n_u8(64);
            let cd = [
                vorrq_u8(
                    vqtbl4q_u8(tlo, tv[0]),
                    vqtbl4q_u8(thi, vsubq_u8(tv[0], sixty4)),
                ),
                vorrq_u8(
                    vqtbl4q_u8(tlo, tv[1]),
                    vqtbl4q_u8(thi, vsubq_u8(tv[1], sixty4)),
                ),
                vorrq_u8(
                    vqtbl4q_u8(tlo, tv[2]),
                    vqtbl4q_u8(thi, vsubq_u8(tv[2], sixty4)),
                ),
                vorrq_u8(
                    vqtbl4q_u8(tlo, tv[3]),
                    vqtbl4q_u8(thi, vsubq_u8(tv[3], sixty4)),
                ),
            ];
            let last_code = vgetq_lane_u8::<15>(cd[3]);
            let plane = |bit: u8| {
                let d = vdupq_n_u8(bit);
                mm64(
                    [
                        vtstq_u8(cd[0], d),
                        vtstq_u8(cd[1], d),
                        vtstq_u8(cd[2], d),
                        vtstq_u8(cd[3], d),
                    ],
                    pow,
                )
            };
            let aux = if AUX == AUX_SLASH {
                let sl = vdupq_n_u8(b'/');
                mm64(
                    [
                        vceqq_u8(tv[0], sl),
                        vceqq_u8(tv[1], sl),
                        vceqq_u8(tv[2], sl),
                        vceqq_u8(tv[3], sl),
                    ],
                    pow,
                )
            } else {
                0
            };
            let b = Blk {
                cont: 0,
                p0: plane(1),
                p1: plane(2),
                p2: plane(4),
                p3: if P3 { plane(8) } else { 0 },
                aux,
            };
            return (b, last_code);
        }

        // Non-ASCII block: run true fused zero-tag classifier + code builder in registers.
        if base + 80 <= text.len() {
            return build64_non_ascii::<AUX, P3>(
                text, base, lut, ascii_lo, ascii_hi, cur_code, cur_aux, tv,
            );
        }
        // Final block (<16 bytes of lookahead remaining): classify into stack `[u8; 64]`.
        let mut local_tags = [0u8; 64];
        crate::classify::classify_block(text, base, 64, &mut local_tags);
        build64_with_local_tags::<AUX, P3>(text, &local_tags, base, lut, cur_code, cur_aux, tv)
    }
}

/// True fused zero-`tags` non-ASCII 64-byte NEON builder (kept out-of-line so the ASCII fast path
/// stays register-clean and this kernel owns all 32 NEON registers).
///
/// Maps ASCII, Han, Hangul, Kana, and UTF-8 continuation bytes directly to grammar dense codes in
/// registers (zero `tags` array write/read and zero `LUT` lookup on those lanes), and only applies
/// `vqtbl4q_u8(lut_tbl, ...)` on 2-byte and non-CJK 3-byte table hits.
///
/// # Safety
/// `base + 80 <= text.len()`.
#[inline(never)]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn build64_non_ascii<const AUX: u8, const P3: bool>(
    text: &[u8],
    base: usize,
    lut: &[u8; 64],
    ascii_lo: &[u8; 64],
    ascii_hi: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
    tv: [uint8x16_t; 4],
) -> (Blk, u8) {
    use crate::classify::{ATOM_TABLES, Atom, MB};
    unsafe {
        #[inline(always)]
        unsafe fn eq(v: uint8x16_t, b: u8) -> uint8x16_t {
            unsafe { vceqq_u8(v, vdupq_n_u8(b)) }
        }
        #[inline(always)]
        unsafe fn ge(v: uint8x16_t, b: u8) -> uint8x16_t {
            unsafe { vcgeq_u8(v, vdupq_n_u8(b)) }
        }
        #[inline(always)]
        unsafe fn le(v: uint8x16_t, b: u8) -> uint8x16_t {
            unsafe { vcleq_u8(v, vdupq_n_u8(b)) }
        }
        #[inline(always)]
        unsafe fn in_range(v: uint8x16_t, lo: u8, hi: u8) -> uint8x16_t {
            unsafe { vandq_u8(ge(v, lo), le(v, hi)) }
        }
        #[inline(always)]
        unsafe fn any(mask: uint8x16_t) -> bool {
            unsafe { vmaxvq_u8(mask) != 0 }
        }
        #[inline(always)]
        unsafe fn tbl256(t: &[[u8; 64]; 4], idx: uint8x16_t) -> uint8x16_t {
            unsafe {
                vorrq_u8(
                    vorrq_u8(
                        vqtbl4q_u8(vld1q_u8_x4(t[0].as_ptr()), idx),
                        vqtbl4q_u8(vld1q_u8_x4(t[1].as_ptr()), vsubq_u8(idx, vdupq_n_u8(64))),
                    ),
                    vorrq_u8(
                        vqtbl4q_u8(vld1q_u8_x4(t[2].as_ptr()), vsubq_u8(idx, vdupq_n_u8(128))),
                        vqtbl4q_u8(vld1q_u8_x4(t[3].as_ptr()), vsubq_u8(idx, vdupq_n_u8(192))),
                    ),
                )
            }
        }

        let pow = vld1q_u8(POW.as_ptr());
        let seven = vdupq_n_u8(7);
        let sixty4 = vdupq_n_u8(64);
        let code_cjk = vdupq_n_u8(lut[Atom::Letter as usize]);
        let code_han = vdupq_n_u8(lut[Atom::HanLetter as usize]);
        let lookahead = vld1q_u8(text.as_ptr().add(base + 64));

        let mut isc = [vdupq_n_u8(0); 4];
        let mut cd = [vdupq_n_u8(0); 4];
        let mut prev = vdupq_n_u8(cur_code);

        for k in 0..4usize {
            let b0 = tv[k];
            let i = base + k * 16;

            // Fast sub-path: this 16-byte chunk is all ASCII.
            if vmaxvq_u8(b0) < 0x80 {
                let tlo = vld1q_u8_x4(ascii_lo.as_ptr());
                let thi = vld1q_u8_x4(ascii_hi.as_ptr());
                let raw = vorrq_u8(vqtbl4q_u8(tlo, b0), vqtbl4q_u8(thi, vsubq_u8(b0, sixty4)));
                isc[k] = vdupq_n_u8(0);
                prev = raw;
                cd[k] = raw;
                continue;
            }

            let next = if k < 3 { tv[k + 1] } else { lookahead };
            let b1 = vextq_u8::<1>(b0, next);
            let b2 = vextq_u8::<2>(b0, next);

            // Only load ASCII tables when this 16-byte chunk actually holds an ASCII byte.
            let mut raw = if vminvq_u8(b0) < 0x80 {
                let tlo = vld1q_u8_x4(ascii_lo.as_ptr());
                let thi = vld1q_u8_x4(ascii_hi.as_ptr());
                vorrq_u8(vqtbl4q_u8(tlo, b0), vqtbl4q_u8(thi, vsubq_u8(b0, sixty4)))
            } else {
                seven
            };
            let mut resolved = vdupq_n_u8(0);

            // ── CJK / Han / Hangul / Kana (0xE3..=0xED): emit dense codes directly (zero LUT!).
            let in_cjk_leads = in_range(b0, 0xE3, 0xED);
            if any(in_cjk_leads) {
                let han = vbicq_u8(
                    in_range(b0, 0xE4, 0xE9),
                    vandq_u8(eq(b0, 0xE4), eq(b1, 0xB7)),
                );
                let hangul = vorrq_u8(
                    vorrq_u8(
                        in_range(b0, 0xEB, 0xEC),
                        vandq_u8(eq(b0, 0xEA), ge(b1, 0xB0)),
                    ),
                    vandq_u8(eq(b0, 0xED), le(b1, 0x9D)),
                );
                let hole_3040 = vandq_u8(eq(b1, 0x81), eq(b2, 0x80));
                let hole_309x = vandq_u8(
                    eq(b1, 0x82),
                    vorrq_u8(in_range(b2, 0x97, 0x9C), eq(b2, 0xA0)),
                );
                let hole_30fb = vandq_u8(eq(b1, 0x83), eq(b2, 0xBB));
                let kana = vbicq_u8(
                    vandq_u8(eq(b0, 0xE3), in_range(b1, 0x81, 0x83)),
                    vorrq_u8(vorrq_u8(hole_3040, hole_309x), hole_30fb),
                );
                let is_cjk_letter = vorrq_u8(vorrq_u8(han, hangul), kana);
                raw = vbslq_u8(is_cjk_letter, code_cjk, raw);
                raw = vbslq_u8(han, code_han, raw);
                resolved = is_cjk_letter;
            }

            // ── 2-byte UTF-8 (0xC0..=0xDF): lookup group table, map tags -> codes in register.
            let is_lead2 = eq(vandq_u8(b0, vdupq_n_u8(0xE0)), 0xC0);
            if any(is_lead2) {
                let group_index = vorrq_u8(
                    vshlq_n_u8::<6>(vandq_u8(b0, vdupq_n_u8(3))),
                    vandq_u8(b1, vdupq_n_u8(0x3F)),
                );
                let grp = vshrq_n_u8::<2>(b0);
                let mut tags2 = vdupq_n_u8(MB);
                let mut unresolved = is_lead2;
                while any(unresolved) {
                    let group = vminvq_u8(vbslq_u8(unresolved, grp, vdupq_n_u8(0xFF)));
                    let group_lanes = vandq_u8(unresolved, eq(grp, group));
                    let group_table = &ATOM_TABLES.group_tables[(group & 7) as usize];
                    tags2 = vbslq_u8(group_lanes, tbl256(group_table, group_index), tags2);
                    unresolved = vbicq_u8(unresolved, group_lanes);
                }
                let lut_tbl = vld1q_u8_x4(lut.as_ptr());
                let codes2 = vqtbl4q_u8(lut_tbl, tags2);
                raw = vbslq_u8(is_lead2, codes2, raw);
                resolved = vorrq_u8(resolved, is_lead2);
            }

            // ── 3-byte non-CJK (0xE0..=0xEF, e.g. Devanagari/Thai/Punct): map tags -> codes in register.
            let is_lead3 = vbicq_u8(in_range(b0, 0xE0, 0xEF), resolved);
            if any(is_lead3) {
                let block_index = vorrq_u8(
                    vshlq_n_u8::<6>(vandq_u8(b1, vdupq_n_u8(1))),
                    vandq_u8(b2, vdupq_n_u8(0x3F)),
                );
                let pair = vshrq_n_u8::<1>(b1);
                let mut tags3 = vdupq_n_u8(MB);
                let mut unresolved = is_lead3;
                while any(unresolved) {
                    let lead = vminvq_u8(vbslq_u8(unresolved, b0, vdupq_n_u8(0xFF)));
                    let lead_lanes = vandq_u8(unresolved, eq(b0, lead));
                    let min_pair = vminvq_u8(vbslq_u8(lead_lanes, pair, vdupq_n_u8(0xFF)));
                    let block_lanes = vandq_u8(lead_lanes, eq(pair, min_pair));
                    let block = (lead - 0xE0) as usize * 32 + (min_pair & 0x1F) as usize;
                    let uniform_tag = ATOM_TABLES.fast3_uni[block];
                    let block_tags = if uniform_tag != 0xFF {
                        vdupq_n_u8(uniform_tag)
                    } else {
                        let (lo, hi) =
                            &ATOM_TABLES.fast3_mixed[ATOM_TABLES.fast3_slot[block] as usize];
                        vorrq_u8(
                            vqtbl4q_u8(vld1q_u8_x4(lo.as_ptr()), block_index),
                            vqtbl4q_u8(vld1q_u8_x4(hi.as_ptr()), vsubq_u8(block_index, sixty4)),
                        )
                    };
                    tags3 = vbslq_u8(block_lanes, block_tags, tags3);
                    unresolved = vbicq_u8(unresolved, block_lanes);
                }
                let ok3 = vbicq_u8(is_lead3, eq(tags3, MB));
                let lut_tbl = vld1q_u8_x4(lut.as_ptr());
                let codes3 = vqtbl4q_u8(lut_tbl, tags3);
                raw = vbslq_u8(ok3, codes3, raw);
                resolved = vorrq_u8(resolved, ok3);
            }

            // ── Continuation bytes (0x80..=0xBF) → CODE_CONT (7).
            let is_cont = eq(vandq_u8(b0, vdupq_n_u8(0xC0)), 0x80);
            isc[k] = is_cont;
            raw = vbslq_u8(is_cont, seven, raw);

            // ── Rare residual leads (4-byte astral / RLE-deferred): scalar fixup only on hit.
            let stray = vbicq_u8(ge(b0, 0xC0), resolved);
            if any(stray) {
                let mut buf = [0u8; 16];
                let mut sm = [0u8; 16];
                vst1q_u8(buf.as_mut_ptr(), raw);
                vst1q_u8(sm.as_mut_ptr(), stray);
                for j in 0..16 {
                    if sm[j] != 0 {
                        buf[j] = lut[crate::classify::classify_single(text, i + j) as usize];
                    }
                }
                raw = vld1q_u8(buf.as_ptr());
            }

            // Fill continuation lanes from the left, right in registers.
            let c = vbslq_u8(is_cont, vextq_u8::<15>(prev, raw), raw);
            let c = vbslq_u8(vceqq_u8(c, seven), vextq_u8::<14>(prev, c), c);
            prev = c;
            cd[k] = c;
        }

        let last_code = vgetq_lane_u8::<15>(prev);
        let plane = |bit: u8| {
            let d = vdupq_n_u8(bit);
            mm64(
                [
                    vtstq_u8(cd[0], d),
                    vtstq_u8(cd[1], d),
                    vtstq_u8(cd[2], d),
                    vtstq_u8(cd[3], d),
                ],
                pow,
            )
        };

        let mut b = Blk {
            cont: mm64(isc, pow),
            p0: plane(1),
            p1: plane(2),
            p2: plane(4),
            p3: if P3 { plane(8) } else { 0 },
            aux: 0,
        };
        if AUX == AUX_NONE {
            return (b, last_code);
        }
        if AUX == AUX_SLASH {
            let sl = vdupq_n_u8(b'/');
            b.aux = mm64(
                [
                    vceqq_u8(tv[0], sl),
                    vceqq_u8(tv[1], sl),
                    vceqq_u8(tv[2], sl),
                    vceqq_u8(tv[3], sl),
                ],
                pow,
            );
            return (b, last_code);
        }

        // AUX_CJK (DeepSeek): reuse already-loaded `tv` + `lookahead`.
        let ntext = text.len();
        let e3e9 = |v| vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE3)), vdupq_n_u8(6));
        let has_cjk = vmaxvq_u8(vorrq_u8(
            vorrq_u8(e3e9(tv[0]), e3e9(tv[1])),
            vorrq_u8(e3e9(tv[2]), e3e9(tv[3])),
        ));
        if has_cjk != 0 {
            let cjkv = |v: uint8x16_t, nx: uint8x16_t| {
                let (b1, b2) = (vextq_u8::<1>(v, nx), vextq_u8::<2>(v, nx));
                let e9 = vandq_u8(
                    vceqq_u8(v, vdupq_n_u8(0xE9)),
                    vorrq_u8(
                        vcltq_u8(b1, vdupq_n_u8(0xBE)),
                        vandq_u8(
                            vceqq_u8(b1, vdupq_n_u8(0xBE)),
                            vcleq_u8(b2, vdupq_n_u8(0xA5)),
                        ),
                    ),
                );
                vorrq_u8(
                    vorrq_u8(
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE3)),
                            vcleq_u8(vsubq_u8(b1, vdupq_n_u8(0x81)), vdupq_n_u8(2)),
                        ),
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE4)),
                            vcgeq_u8(b1, vdupq_n_u8(0xB8)),
                        ),
                    ),
                    vorrq_u8(vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE5)), vdupq_n_u8(3)), e9),
                )
            };
            let mut leads = mm64(
                [
                    cjkv(tv[0], tv[1]),
                    cjkv(tv[1], tv[2]),
                    cjkv(tv[2], tv[3]),
                    cjkv(tv[3], lookahead),
                ],
                pow,
            );
            let lim = ntext.saturating_sub(base + 2);
            if lim < 64 {
                leads &= (1u64 << lim) - 1;
            }
            b.aux = leads | (leads << 1) | (leads << 2);
        }
        if cur_aux {
            b.aux |= lead_run(b.cont, !0);
        }
        (b, last_code)
    }
}

/// Same as [`build64`], reading 64 tags from `local_tags[0..64]` and reusing already-loaded `tv`.
#[target_feature(enable = "neon")]
unsafe fn build64_with_local_tags<const AUX: u8, const P3: bool>(
    text: &[u8],
    local_tags: &[u8; 64],
    base: usize,
    lut: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
    tv: [uint8x16_t; 4],
) -> (Blk, u8) {
    unsafe {
        let pow = vld1q_u8(POW.as_ptr());
        let seven = vdupq_n_u8(7);
        let tbl = uint8x16x4_t(
            vld1q_u8(lut.as_ptr()),
            vld1q_u8(lut.as_ptr().add(16)),
            vld1q_u8(lut.as_ptr().add(32)),
            vld1q_u8(lut.as_ptr().add(48)),
        );

        let mut isc = [vdupq_n_u8(0); 4];
        let mut cd = [vdupq_n_u8(0); 4];
        let mut prev = vdupq_n_u8(cur_code);
        for k in 0..4 {
            let raw = vqtbl4q_u8(tbl, vld1q_u8(local_tags.as_ptr().add(k * 16)));
            isc[k] = vceqq_u8(raw, seven);
            let c = vbslq_u8(isc[k], vextq_u8::<15>(prev, raw), raw);
            let c = vbslq_u8(vceqq_u8(c, seven), vextq_u8::<14>(prev, c), c);
            prev = c;
            cd[k] = c;
        }
        let last_code = vgetq_lane_u8::<15>(prev);
        let plane = |bit: u8| {
            let d = vdupq_n_u8(bit);
            mm64(
                [
                    vtstq_u8(cd[0], d),
                    vtstq_u8(cd[1], d),
                    vtstq_u8(cd[2], d),
                    vtstq_u8(cd[3], d),
                ],
                pow,
            )
        };

        let mut b = Blk {
            cont: mm64(isc, pow),
            p0: plane(1),
            p1: plane(2),
            p2: plane(4),
            p3: if P3 { plane(8) } else { 0 },
            aux: 0,
        };
        if AUX == AUX_NONE {
            return (b, last_code);
        }
        if AUX == AUX_SLASH {
            let sl = vdupq_n_u8(b'/');
            b.aux = mm64(
                [
                    vceqq_u8(tv[0], sl),
                    vceqq_u8(tv[1], sl),
                    vceqq_u8(tv[2], sl),
                    vceqq_u8(tv[3], sl),
                ],
                pow,
            );
            return (b, last_code);
        }

        let ntext = text.len();
        let e3e9 = |v| vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE3)), vdupq_n_u8(6));
        let any = vmaxvq_u8(vorrq_u8(
            vorrq_u8(e3e9(tv[0]), e3e9(tv[1])),
            vorrq_u8(e3e9(tv[2]), e3e9(tv[3])),
        ));
        if any != 0 {
            let tail = {
                let mut buf = [0u8; 16];
                let off = base + 64;
                let avail = text.len().saturating_sub(off).min(16);
                buf[..avail].copy_from_slice(&text[off..off + avail]);
                vld1q_u8(buf.as_ptr())
            };
            let cjkv = |v: uint8x16_t, nx: uint8x16_t| {
                let (b1, b2) = (vextq_u8::<1>(v, nx), vextq_u8::<2>(v, nx));
                let e9 = vandq_u8(
                    vceqq_u8(v, vdupq_n_u8(0xE9)),
                    vorrq_u8(
                        vcltq_u8(b1, vdupq_n_u8(0xBE)),
                        vandq_u8(
                            vceqq_u8(b1, vdupq_n_u8(0xBE)),
                            vcleq_u8(b2, vdupq_n_u8(0xA5)),
                        ),
                    ),
                );
                vorrq_u8(
                    vorrq_u8(
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE3)),
                            vcleq_u8(vsubq_u8(b1, vdupq_n_u8(0x81)), vdupq_n_u8(2)),
                        ),
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE4)),
                            vcgeq_u8(b1, vdupq_n_u8(0xB8)),
                        ),
                    ),
                    vorrq_u8(vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE5)), vdupq_n_u8(3)), e9),
                )
            };
            let mut leads = mm64(
                [
                    cjkv(tv[0], tv[1]),
                    cjkv(tv[1], tv[2]),
                    cjkv(tv[2], tv[3]),
                    cjkv(tv[3], tail),
                ],
                pow,
            );
            let lim = ntext.saturating_sub(base + 2);
            if lim < 64 {
                leads &= (1u64 << lim) - 1;
            }
            b.aux = leads | (leads << 1) | (leads << 2);
        }
        if cur_aux {
            b.aux |= lead_run(b.cont, !0);
        }
        (b, last_code)
    }
}

/// Build one **full** 64-byte block, folding tags through `lut` into dense codes.
/// Build one **full** 64-byte block. `cur_code` / `cur_cjk` describe the byte just before it, so a
/// block opening mid-char keeps inheriting its lead's class. Returns the block's last filled code.
///
/// # Safety
/// `base + 64 <= tags.len()` and `base + 64 <= text.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn build64<const AUX: u8, const P3: bool>(
    text: &[u8],
    tags: &[u8],
    base: usize,
    lut: &[u8; 64],
    cur_code: u8,
    cur_aux: bool,
) -> (Blk, u8) {
    unsafe {
        let pow = vld1q_u8(POW.as_ptr());
        let seven = vdupq_n_u8(7);
        let tbl = uint8x16x4_t(
            vld1q_u8(lut.as_ptr()),
            vld1q_u8(lut.as_ptr().add(16)),
            vld1q_u8(lut.as_ptr().add(32)),
            vld1q_u8(lut.as_ptr().add(48)),
        );

        // ── tags → dense codes, then fill the continuation lanes from the left so every lane
        // carries its char's code. Two steps suffice, not three: after shifting by 1 every lane is
        // correct at distance 1, so shifting *that* by 2 covers distances 2 and 3 — which is the
        // most a 4-byte char can need.
        let mut isc = [vdupq_n_u8(0); 4];
        let mut cd = [vdupq_n_u8(0); 4];
        let mut prev = vdupq_n_u8(cur_code);
        for k in 0..4 {
            let raw = vqtbl4q_u8(tbl, vld1q_u8(tags.as_ptr().add(base + k * 16)));
            isc[k] = vceqq_u8(raw, seven);
            let c = vbslq_u8(isc[k], vextq_u8::<15>(prev, raw), raw);
            let c = vbslq_u8(vceqq_u8(c, seven), vextq_u8::<14>(prev, c), c);
            prev = c;
            cd[k] = c;
        }
        let last_code = vgetq_lane_u8::<15>(prev);
        // ── 3 bit-planes of the code. Every stream is a boolean function of these (`decode`), so
        // this is 3 extractions where one-hot class bits needed 6 — and `cont` comes from `isc`,
        // which the fill needed anyway.
        let plane = |bit: u8| {
            let d = vdupq_n_u8(bit);
            mm64(
                [
                    vtstq_u8(cd[0], d),
                    vtstq_u8(cd[1], d),
                    vtstq_u8(cd[2], d),
                    vtstq_u8(cd[3], d),
                ],
                pow,
            )
        };

        let mut b = Blk {
            cont: mm64(isc, pow),
            p0: plane(1),
            p1: plane(2),
            p2: plane(4),
            p3: if P3 { plane(8) } else { 0 },
            aux: 0,
        };
        if AUX == AUX_NONE {
            return (b, last_code);
        }
        // ── text is loaded only for the aux (text-derived) stream.
        let ntext = text.len();
        let tv = [
            vld1q_u8(text.as_ptr().add(base)),
            vld1q_u8(text.as_ptr().add(base + 16)),
            vld1q_u8(text.as_ptr().add(base + 32)),
            vld1q_u8(text.as_ptr().add(base + 48)),
        ];

        if AUX == AUX_SLASH {
            // single ASCII byte — no fill needed, `/` is its own char
            let sl = vdupq_n_u8(b'/');
            b.aux = mm64(
                [
                    vceqq_u8(tv[0], sl),
                    vceqq_u8(tv[1], sl),
                    vceqq_u8(tv[2], sl),
                    vceqq_u8(tv[3], sl),
                ],
                pow,
            );
            return (b, last_code);
        }

        // ── the CJK range test lives in the raw bytes, not the tags. It is a 3-byte predicate, so
        // it runs in vector space on `vext`-aligned b1/b2 and extracts ONE mask — testing the 9
        // byte predicates as separate bitstreams costs 9 extractions for the same answer. A
        // `vmaxvq` over the lead range gates the whole thing away on Latin/code for ~8 ops.
        let e3e9 = |v| vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE3)), vdupq_n_u8(6));
        let any = vmaxvq_u8(vorrq_u8(
            vorrq_u8(e3e9(tv[0]), e3e9(tv[1])),
            vorrq_u8(e3e9(tv[2]), e3e9(tv[3])),
        ));
        if any != 0 {
            // b1/b2 of a char at lane 15 come from the next chunk — and for the last chunk, from
            // the next block, which may not exist.
            let tail = {
                let mut buf = [0u8; 16];
                let off = base + 64;
                let avail = text.len().saturating_sub(off).min(16);
                buf[..avail].copy_from_slice(&text[off..off + avail]);
                vld1q_u8(buf.as_ptr())
            };
            // Hiragana/Katakana U+3040..30FF is exactly E3 [81-83] xx; Han U+4E00..9FA5 is
            // E4 [B8-BF] xx / E5-E8 xx xx / E9 [80-BD] xx / E9 BE [80-A5].
            let cjkv = |v: uint8x16_t, nx: uint8x16_t| {
                let (b1, b2) = (vextq_u8::<1>(v, nx), vextq_u8::<2>(v, nx));
                let e9 = vandq_u8(
                    vceqq_u8(v, vdupq_n_u8(0xE9)),
                    vorrq_u8(
                        vcltq_u8(b1, vdupq_n_u8(0xBE)),
                        vandq_u8(
                            vceqq_u8(b1, vdupq_n_u8(0xBE)),
                            vcleq_u8(b2, vdupq_n_u8(0xA5)),
                        ),
                    ),
                );
                vorrq_u8(
                    vorrq_u8(
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE3)),
                            vcleq_u8(vsubq_u8(b1, vdupq_n_u8(0x81)), vdupq_n_u8(2)),
                        ),
                        vandq_u8(
                            vceqq_u8(v, vdupq_n_u8(0xE4)),
                            vcgeq_u8(b1, vdupq_n_u8(0xB8)),
                        ),
                    ),
                    vorrq_u8(vcleq_u8(vsubq_u8(v, vdupq_n_u8(0xE5)), vdupq_n_u8(3)), e9),
                )
            };
            let mut leads = mm64(
                [
                    cjkv(tv[0], tv[1]),
                    cjkv(tv[1], tv[2]),
                    cjkv(tv[2], tv[3]),
                    cjkv(tv[3], tail),
                ],
                pow,
            );
            // `fsm_deepseek` reads 3 bytes unconditionally; refuse to classify a truncated tail.
            let lim = ntext.saturating_sub(base + 2);
            if lim < 64 {
                leads &= (1u64 << lim) - 1;
            }
            // every CJK char is 3 bytes → fill by two shifts; a char cut by the block edge is
            // picked up on the other side by `cur_aux` (its continuation bytes lead that block).
            b.aux = leads | (leads << 1) | (leads << 2);
        }
        if cur_aux {
            b.aux |= lead_run(b.cont, !0);
        }
        (b, last_code)
    }
}
