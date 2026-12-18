//! Short ASCII pieces excluded by the byte trie.
//!
//! Keep the original symbol positions until the last merge. A live bit marks
//! an unconsumed symbol. A legal bit marks a left endpoint whose next live
//! neighbour can merge with it. This bounds the scratch space and avoids
//! re-probing every unchanged pair on every pass.
use super::BpeTables;
use crate::models::bpe::tables::ID_MASK;

pub(in crate::models::bpe) const LIMIT: usize = u32::BITS as usize;

// Called only for a complete byte alphabet with no affixes, after the
// whole-word fold and cache checks. An ASCII byte is one initial symbol.
pub(in crate::models::bpe) fn merge(tables: &BpeTables, bytes: &[u8], symbols: &mut Vec<u32>) {
    debug_assert!(!bytes.is_empty() && bytes.len() <= LIMIT && bytes.is_ascii());
    symbols.clear();
    symbols.reserve(bytes.len());
    let mut costs = [0u64; LIMIT];
    let mut legal = 0u32;
    let mut prev = tables.byte_internal[bytes[0] as usize];
    symbols.push(prev);
    for (i, &b) in bytes[1..].iter().enumerate() {
        let next = tables.byte_internal[b as usize];
        let cost = tables.get_value(&prev, &next);
        costs[i] = cost;
        legal |= u32::from(cost != u64::MAX) << i;
        symbols.push(next);
        prev = next;
    }
    if legal == 0 {
        return;
    }
    let mut live = u32::MAX >> (LIMIT - symbols.len());
    while legal != 0 {
        // Ranks are unique per rule. Visit candidates left to right and
        // keep the first occurrence of an equal-ranked pair.
        let mut i = legal.trailing_zeros() as usize;
        let mut remaining = legal & (legal - 1);
        while remaining != 0 {
            let k = remaining.trailing_zeros() as usize;
            if costs[k] < costs[i] {
                i = k;
            }
            remaining &= remaining - 1;
        }
        // Replace i, consume its successor, then update the two edges
        // incident on the product. Either can beat the rank just applied.
        let bit = 1u32 << i;
        let before = live & (bit - 1);
        let after = live & !(bit | (bit - 1));
        debug_assert_ne!(after, 0);
        let tail = after & (after - 1);
        let right = after ^ tail;
        live ^= right;
        legal &= !(right | bit);
        let product = (costs[i] & ID_MASK) as u32;
        symbols[i] = product;
        if before != 0 {
            let k = before.ilog2() as usize;
            let cost = tables.get_value(&symbols[k], &product);
            costs[k] = cost;
            legal = (legal & !(1 << k)) | (u32::from(cost != u64::MAX) << k);
        }
        if tail != 0 {
            let k = tail.trailing_zeros() as usize;
            let cost = tables.get_value(&product, &symbols[k]);
            costs[i] = cost;
            legal |= u32::from(cost != u64::MAX) << i;
        }
    }
    // Set bits enumerate the surviving symbols in input order.
    let mut len = 0;
    while live != 0 {
        symbols[len] = symbols[live.trailing_zeros() as usize];
        len += 1;
        live &= live - 1;
    }
    symbols.truncate(len);
}
