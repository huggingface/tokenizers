//! Stack doubly-linked small-word merger for BPE pretokens up to 32 symbols.
//!
//! Keeps every live adjacent pair's packed merge value (`rank << 32 | product_id`) in a stack
//! array `vals[..n-1]`, scans `vals` for the leftmost minimum (zero table lookups during
//! selection), and refreshes only the two neighbor pairs modified by each merge.

use crate::models::bpe::tables::{BpeTables, ID_MASK, NO_SYMBOL};

const NOT_LEGAL: u64 = u64::MAX;

/// Doubly-linked stack merger for words of up to `N` symbols (`2 <= n <= N <= 128`).
#[inline(always)]
pub(super) fn merge_small_linked<const N: usize>(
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
    symbols_out.clear();
    let mut cur = 0usize;
    while cur < n {
        symbols_out.push(ids[cur]);
        cur = next[cur] as usize;
    }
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
