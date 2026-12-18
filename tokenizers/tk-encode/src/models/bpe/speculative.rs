//! Experimental byte-level adaptation of Sayan Shaw's speculative BPE
//! (microsoft/onnxruntime-extensions bdf31e3, MIT). Certify greedy boundaries
//! from precomputed merge schedules. Try one local repair per conflict,
//! falling back to the ordinary BPE engine if either new boundary fails.
pub(super) mod ascii;
mod boundary;
use super::BPE;
use super::tables::{BpeTables, NO_SYMBOL};

// Bound trie depth and the cost of replaying a token during construction.
const MAX_TOKEN: usize = 128;

// A substring-closed domain: if a pretoken is covered, every operand in
// every possible merge of it is covered too. ASCII runs retain the
// ordinary BPE engine.
fn indexed(bytes: &[u8]) -> bool {
    !bytes.windows(2).any(|p| (p[0] | p[1]).is_ascii())
}

#[derive(Clone, Copy)]
struct Node {
    // Non-root entries store the incoming byte above the 24-bit base.
    // A base is unique, so the edge byte proves which parent owns a slot.
    link: u32,
    signature: u32,
}
impl Node {
    const BASE: u32 = 0x00ff_ffff;
    const EMPTY: Self = Self {
        link: u32::MAX,
        signature: NO_SYMBOL,
    };
}
pub(super) struct Trie {
    pub(super) dense: [bool; 256],
    bounds: boundary::Boundaries,
    nodes: Vec<Node>,
}

impl Trie {
    pub(super) fn build(model: &BPE) -> Option<Box<Self>> {
        let tables = &model.tables;
        if !model.is_byte_level()
            || model.affixes.is_some()
            || tables.byte_internal.contains(&NO_SYMBOL)
        {
            return None;
        }
        let dense = tables.fold.dense_leads();
        let mut entries = Vec::new();
        let mut bounds = boundary::Builder::new(model)?;
        // The first 256 dense signature slots are addressed by raw byte.
        for (b, &sym) in tables.byte_internal.iter().enumerate() {
            let bytes = model.id_to_token_bytes(tables.unmap[sym as usize])?;
            if bytes != [b as u8] || bounds.add(tables, bytes, sym)? != b as u32 {
                return None;
            }
        }
        for (internal, &id) in tables.unmap.iter().enumerate() {
            let bytes = model.id_to_token_bytes(id)?;
            if !(2..=MAX_TOKEN).contains(&bytes.len())
                || !indexed(bytes)
                || bytes.iter().any(|&b| dense[b as usize])
            {
                continue;
            }
            // ignore_merges may fold a whole word that BPE cannot form inside another word.
            let index = bounds.add(tables, bytes, internal as u32)?;
            if index != NO_SYMBOL {
                entries.push((bytes, index));
            }
        }
        if entries.is_empty() {
            return None;
        }
        entries.sort_unstable();
        const PAIRS: usize = 1 << 16;
        let mut trie = Box::new(Self {
            dense,
            bounds: bounds.finish(),
            nodes: vec![
                Node {
                    link: 0,
                    signature: NO_SYMBOL
                };
                PAIRS
            ],
        });
        let mut cursors = [PAIRS; 9];
        let mut used = Vec::new();
        for group in entries.chunk_by(|a, b| a.0[..2] == b.0[..2]) {
            let idx = u16::from_le_bytes([group[0].0[0], group[0].0[1]]) as usize;
            trie.insert(group, 2, idx, &mut cursors, &mut used)?;
        }
        trie.nodes.shrink_to_fit();
        Some(trie)
    }

    // Double-array trie. The first two bytes address a slot directly. For
    // each longer prefix its children share an offset, with the incoming byte
    // disambiguating unrelated edges packed into the holes between children.
    fn insert(
        &mut self,
        mut entries: &[(&[u8], u32)],
        depth: usize,
        idx: usize,
        cursors: &mut [usize; 9],
        used: &mut Vec<bool>,
    ) -> Option<()> {
        if entries[0].0.len() == depth {
            self.nodes[idx].signature = entries[0].1;
            entries = &entries[1..];
        }
        if entries.is_empty() {
            return Some(());
        }
        let children = entries.chunk_by(|a, b| a.0[depth] == b.0[depth]);
        let cursor = &mut cursors[children.clone().count().ilog2() as usize];
        let mut offset = *cursor;
        // Each degree band only scans forward, including on sparse vocabularies.
        loop {
            // Reserve the all-ones link for empty slots, even for edge 255.
            if offset >= Node::BASE as usize {
                return None;
            }
            if !used.get(offset).copied().unwrap_or(false)
                && !children.clone().any(|g| {
                    self.nodes
                        .get(offset + g[0].0[depth] as usize)
                        .is_some_and(|n| n.link != u32::MAX)
                })
            {
                break;
            }
            offset += 1;
        }
        *cursor = offset + 1;
        if used.len() <= offset {
            used.resize(offset + 1, false);
        }
        used[offset] = true;
        let last = offset + entries.last()?.0[depth] as usize;
        if self.nodes.len() <= last {
            self.nodes.resize(last + 1, Node::EMPTY);
        }
        self.nodes[idx].link = (self.nodes[idx].link & !Node::BASE) | offset as u32;
        for group in children.clone() {
            let edge = group[0].0[depth];
            self.nodes[offset + edge as usize].link = (edge as u32) << 24;
        }
        for group in children {
            self.insert(
                group,
                depth + 1,
                offset + group[0].0[depth] as usize,
                cursors,
                used,
            )?;
        }
        Some(())
    }

    #[inline(always)]
    fn longest(&self, bytes: &[u8]) -> (usize, u32) {
        let mut best = (1, bytes[0] as u32);
        if bytes.len() < 2 {
            return best;
        }
        let idx = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        let mut node = self.nodes[idx];
        if node.signature != NO_SYMBOL {
            best = (2, node.signature);
        }
        for (i, &b) in bytes[2..].iter().enumerate() {
            let base = node.link & Node::BASE;
            if base == 0 {
                break;
            }
            let next = base as usize + b as usize;
            let Some(child) = self.nodes.get(next) else {
                break;
            };
            if (child.link >> 24) as u8 != b || child.link == u32::MAX {
                break;
            }
            node = *child;
            if node.signature != NO_SYMBOL {
                best = (i + 3, node.signature);
            }
        }
        best
    }

    #[cfg(test)]
    fn propose(&self, bytes: &[u8], out: &mut Vec<(usize, u32)>) {
        out.clear();
        let mut pos = 0;
        while pos < bytes.len() {
            let (len, symbol) = self.longest(&bytes[pos..]);
            pos += len;
            out.push((pos, symbol));
        }
    }

    // Emit directly to the existing symbol scratch. Both convert_queue and
    // convert_multipass clear it, so a rejected prefix never reaches the caller.
    pub(super) fn try_merge(
        &self,
        tables: &BpeTables,
        bytes: &[u8],
        result: &mut Vec<u32>,
    ) -> bool {
        result.clear();
        if bytes.len() < 2 || self.dense[bytes[0] as usize] || (bytes[0] | bytes[1]).is_ascii() {
            return false;
        }
        let (mut prev_len, mut prev) = self.longest(bytes);
        result.push(self.bounds.symbol(prev));
        // Keep the signature immediately before prev, even if it came
        // from a previous repair. Only prev can still be shortened.
        let mut before = NO_SYMBOL;
        let mut pos = prev_len;
        while pos < bytes.len() {
            // No multi-byte proposal contains a dense lead or two
            // adjacent ASCII bytes. A dense lead must start its own
            // proposal, and an ASCII pair must straddle two proposals.
            // Reject before applying the longest-match proof.
            if self.dense[bytes[pos] as usize] || (bytes[pos - 1] | bytes[pos]).is_ascii() {
                return false;
            }
            let (mut len, mut id) = self.longest(&bytes[pos..]);
            if !self
                .bounds
                .compatible(tables, prev, id, prev_len + len, bytes[pos])
            {
                // Try one shorter left token and restart greedy matching at
                // its end. Both incident boundaries change. In particular,
                // a previously certified neighbor can now steal a prefix.
                if prev_len == 1 {
                    return false;
                }
                let start = pos - prev_len;
                let (short_len, short) = self.longest(&bytes[start..pos - 1]);
                pos = start + short_len;
                (len, id) = self.longest(&bytes[pos..]);
                if !self.bounds.replay(tables, short, id, false)
                    || (before != NO_SYMBOL && !self.bounds.replay(tables, before, short, false))
                {
                    return false;
                }
                // Shortening is bounded: the next iteration starts at
                // least one byte beyond start with a fresh longest match.
                *result.last_mut().unwrap() = self.bounds.symbol(short);
                prev = short;
            }
            before = prev;
            result.push(self.bounds.symbol(id));
            prev = id;
            prev_len = len;
            pos += len;
        }
        true
    }
}

#[cfg(test)]
mod tests;
