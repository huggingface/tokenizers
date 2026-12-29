//! Stack doubly-linked small-word merger for BPE pretokens up to 32 symbols, plus the
//! context-guarded multi-byte atom path backed by [`super::fold::SparseFold`].

use crate::models::bpe::tables::{BpeTables, ID_MASK, NO_SYMBOL};

const NOT_LEGAL: u64 = u64::MAX;

/// Doubly-linked stack merger for words of up to `N` symbols (`2 <= n <= N <= 128`), appending the
/// merged internal ids to `symbols_out`.
#[inline(always)]
fn merge_small_append<const N: usize>(
    tables: &BpeTables,
    ids: &mut [u32; N],
    vals: &mut [u64; N],
    n: usize,
    symbols_out: &mut Vec<u32>,
) {
    let mut next = [0u8; N];
    let mut prev = [0u8; N];
    for i in 0..n {
        next[i] = (i + 1) as u8;
        prev[i] = (i as u8).wrapping_sub(1); // prev[0] = 255 (>= n)
    }
    loop {
        let mut best = NOT_LEGAL;
        let mut i = 0usize;
        for (j, &v) in vals[..n - 1].iter().enumerate() {
            if v < best {
                best = v;
                i = j;
            }
        }
        if best == NOT_LEGAL {
            break;
        }
        let product = (best & ID_MASK) as u32;
        let dead = next[i] as usize;
        let new_right = next[dead] as usize;
        let left = prev[i] as usize;
        ids[i] = product;
        next[i] = new_right as u8;
        vals[dead] = NOT_LEGAL;
        vals[i] = if new_right < n {
            prev[new_right] = i as u8;
            tables.get_value(&product, &ids[new_right])
        } else {
            NOT_LEGAL
        };
        if left < n {
            vals[left] = tables.get_value(&ids[left], &product);
        }
    }
    let mut cur = 0usize;
    while cur < n {
        symbols_out.push(ids[cur]);
        cur = next[cur] as usize;
    }
}

/// Doubly-linked stack merger replacing `symbols_out` with the merged internal ids.
#[inline(always)]
pub(super) fn merge_small_linked<const N: usize>(
    tables: &BpeTables,
    ids: &mut [u32; N],
    vals: &mut [u64; N],
    n: usize,
    symbols_out: &mut Vec<u32>,
) {
    symbols_out.clear();
    merge_small_append::<N>(tables, ids, vals, n, symbols_out);
}

/// Fast path for short byte-level ASCII words (`<= N` bytes, no affixes): initializes `vals` via
/// direct 1-load `tables.pair_initial`, then runs [`merge_small_linked`]. Returns `false` if any
/// byte has no vocabulary token (caller falls back to general conversion).
#[inline(always)]
pub(super) fn merge_small_bytes<const N: usize>(
    tables: &BpeTables,
    bytes: &[u8],
    symbols_out: &mut Vec<u32>,
) -> bool {
    let n = bytes.len();
    debug_assert!(n > 0 && n <= N);
    let mut ids = [0u32; N];
    for (i, &b) in bytes.iter().enumerate() {
        let sym = tables.byte_internal[b as usize];
        if sym == NO_SYMBOL {
            return false;
        }
        ids[i] = sym;
    }
    if n == 1 {
        symbols_out.clear();
        symbols_out.push(ids[0]);
        return true;
    }
    let pi = &tables.pair_initial;
    let mut vals = [NOT_LEGAL; N];
    for i in 0..n - 1 {
        // SAFETY: `(bytes[i] << 8) | bytes[i + 1] < 65536 == pi.len()`.
        vals[i] = unsafe { *pi.get_unchecked(((bytes[i] as usize) << 8) | bytes[i + 1] as usize) };
    }
    merge_small_linked::<N>(tables, &mut ids, &mut vals, n, symbols_out);
    true
}

#[inline(always)]
fn merge_atom_segment(tables: &BpeTables, seg: &mut [u32; 32], n: usize, out: &mut Vec<u32>) {
    match n {
        0 => {}
        1 => out.push(seg[0]),
        2 => {
            let v = tables.get_value(&seg[0], &seg[1]);
            if v == NOT_LEGAL {
                out.push(seg[0]);
                out.push(seg[1]);
            } else {
                out.push((v & ID_MASK) as u32);
            }
        }
        _ => {
            let mut vals = [NOT_LEGAL; 32];
            for i in 0..n - 1 {
                vals[i] = tables.get_value(&seg[i], &seg[i + 1]);
            }
            merge_small_append::<32>(tables, seg, &mut vals, n, out);
        }
    }
}

/// Merge a non-ASCII byte-level pretoken (no affixes) using [`super::fold::SparseFold`]'s
/// context-guarded atoms and char-bigram cut filter (inspired by `crusoecloud/fastokens#74` and
/// `#98`).
#[inline(never)]
pub(super) fn merge_with_atoms(
    tables: &BpeTables,
    sequence: &str,
    symbols_out: &mut Vec<u32>,
) -> bool {
    let fold = &tables.fold;
    let bytes = sequence.as_bytes();
    let mut seg = [0u32; 32];
    let mut n = 0usize;
    let mut i = 0usize;
    let mut any = false;
    let mut prev_cp = u32::MAX;
    symbols_out.clear();

    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            let sym = tables.byte_internal[b0 as usize];
            if sym == NO_SYMBOL || n == 32 {
                return false;
            }
            seg[n] = sym;
            n += 1;
            prev_cp = u32::MAX;
            i += 1;
            continue;
        }
        let len = match b0 {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            _ => 4,
        };
        let at = |k: usize| (bytes[i + k] as u32) & 0x3F;
        let cp = match len {
            2 => ((b0 as u32 & 0x1F) << 6) | at(1),
            3 => ((b0 as u32 & 0x0F) << 12) | (at(1) << 6) | at(2),
            _ => ((b0 as u32 & 0x07) << 18) | (at(1) << 12) | (at(2) << 6) | at(3),
        };
        if let Some(c) = fold.atom_at(bytes, i, len, cp) {
            if prev_cp != u32::MAX && !fold.joinable(prev_cp, cp) {
                merge_atom_segment(tables, &mut seg, n, symbols_out);
                n = 0;
            }
            if n == 32 {
                return false;
            }
            seg[n] = c;
            n += 1;
            any = true;
            prev_cp = cp;
        } else {
            for &x in &bytes[i..i + len] {
                let sym = tables.byte_internal[x as usize];
                if sym == NO_SYMBOL || n == 32 {
                    return false;
                }
                seg[n] = sym;
                n += 1;
            }
            prev_cp = u32::MAX;
        }
        i += len;
    }

    if !any {
        return false;
    }
    merge_atom_segment(tables, &mut seg, n, symbols_out);
    true
}
