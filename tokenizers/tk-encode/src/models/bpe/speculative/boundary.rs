//! Precompute the two exposed edges of each standalone token.
//! Until a cross-boundary merge wins, the two isolated schedules are
//! unchanged. Internal merges cannot change the competing boundary pair.
use super::{BPE, BpeTables, MAX_TOKEN, NO_SYMBOL};
use crate::models::bpe::tables::ID_MASK;

#[derive(Clone, Copy)]
struct Step {
    symbol: u32,
    // Largest rank up to and including the next change of this edge.
    // MAX means the edge has reached the final token.
    barrier: u32,
}

#[derive(Clone, Copy)]
struct Signature {
    // Right operands that could steal a proper suffix from this token.
    threats: u64,
    symbol: u32,
    // The schedules share a terminal. In a token of at most 128
    // bytes their starting points are at most 254 steps apart.
    edges: u32,
}

// Any exposed prefix starts with the same byte. Preserve separate
// buckets for UTF-8 leads and continuations. Collisions can only force
// an exact check, never skip one.
#[inline(always)]
fn bit(byte: u8) -> u64 {
    // Distinguish adjacent leads while keeping continuations separate.
    1u64 << ((byte & 31) | ((byte >> 1) & 32))
}

pub(super) struct Boundaries {
    signatures: Vec<Signature>,
    steps: Vec<Step>,
}

pub(super) struct Builder {
    data: Boundaries,
    // Sorted by rank per left symbol. Each mask includes all earlier rules.
    outgoing: Vec<Vec<(u32, u64)>>,
    symbols: Vec<u32>,
    suffix: Vec<Step>,
    prefix: Vec<Step>,
}

impl Builder {
    pub(super) fn new(model: &BPE) -> Option<Self> {
        let t = &model.tables;
        let vocab = t
            .unmap
            .iter()
            .map(|&id| model.id_to_token_bytes(id))
            .collect::<Option<Vec<_>>>()?;
        let bytes = |i: u32| vocab[i as usize];
        let n = t.unmap.len();
        let mut outgoing = vec![Vec::<(u32, u64)>::new(); n];
        let mut merges = Vec::new();
        for (a, b, value) in t.packed_merges() {
            // Greedy coverage requires each reachable product to spell its operands.
            let product = (value & ID_MASK) as u32;
            if bytes(product).strip_prefix(bytes(a))? != bytes(b) {
                return None;
            }
            if super::indexed(bytes(product))
                && let Some(&first) = bytes(b).first()
            {
                merges.push(((value >> 32) as u32, a, first));
            }
        }
        merges.sort_unstable();
        for (rank, a, b) in merges {
            let rules = &mut outgoing[a as usize];
            let prev = rules.last().map_or(0, |x| x.1);
            if prev & bit(b) == 0 {
                rules.push((rank, prev | bit(b)));
            }
        }
        Some(Self {
            data: Boundaries {
                signatures: Vec::new(),
                steps: Vec::new(),
            },
            outgoing,
            symbols: Vec::new(),
            suffix: Vec::new(),
            prefix: Vec::new(),
        })
    }

    // Replay lowest rank, leftmost on ties. This also proves that a vocabulary
    // entry can actually form inside another word, even with ignore_merges.
    // Return a dense signature index, NO_SYMBOL for an unreachable entry,
    // or None if the representation cannot address this model.
    pub(super) fn add(&mut self, t: &BpeTables, bytes: &[u8], id: u32) -> Option<u32> {
        let v = &mut self.symbols;
        v.clear();
        v.extend(bytes.iter().map(|&b| t.byte_internal[b as usize]));
        self.prefix.clear();
        self.suffix.clear();
        let (mut p, mut s) = (0, 0);
        while v.len() > 1 {
            let mut best = u64::MAX;
            let mut at = 0;
            for (i, pair) in v.windows(2).enumerate() {
                let val = t.get_value(&pair[0], &pair[1]);
                if val < best {
                    best = val;
                    at = i;
                }
            }
            if best == u64::MAX {
                return Some(NO_SYMBOL);
            }
            let rank = (best >> 32) as u32;
            p = p.max(rank);
            s = s.max(rank);
            if at == 0 {
                self.prefix.push(Step {
                    symbol: v[0],
                    barrier: p,
                });
                p = 0;
            }
            if at + 2 == v.len() {
                self.suffix.push(Step {
                    symbol: v[at + 1],
                    barrier: s,
                });
                s = 0;
            }
            v[at] = (best & ID_MASK) as u32;
            v.remove(at + 1);
        }
        if v != &[id] {
            return Some(NO_SYMBOL);
        }
        let mut threats = 0;
        for step in &self.suffix {
            let rules = &self.outgoing[step.symbol as usize];
            // An internal left merge wins a tie with the crossing pair.
            let end = rules.partition_point(|&(rank, _)| rank < step.barrier);
            if end > 0 {
                threats |= rules[end - 1].1;
            }
        }
        let terminal = Step {
            symbol: id,
            barrier: u32::MAX,
        };
        let steps = &mut self.data.steps;
        let suffix_start = u32::try_from(steps.len()).ok()?;
        // Both walks end on the same symbol. Store the prefix in reverse
        // so they converge at a single terminal.
        steps.extend_from_slice(&self.suffix);
        steps.push(terminal);
        steps.extend(self.prefix.iter().rev().copied());
        let prefix_start = u32::try_from(steps.len() - 1).ok()?;
        if suffix_start > 0x00ff_ffff {
            return None;
        }
        let distance = u8::try_from(prefix_start - suffix_start).ok()?;

        let index = u32::try_from(self.data.signatures.len()).ok()?;
        self.data.signatures.push(Signature {
            symbol: id,
            threats,
            edges: (suffix_start << 8) | u32::from(distance),
        });
        Some(index)
    }

    pub(super) fn finish(mut self) -> Boundaries {
        self.data.signatures.shrink_to_fit();
        self.data.steps.shrink_to_fit();
        self.data
    }
}

impl Boundaries {
    #[inline(always)]
    pub(super) fn symbol(&self, index: u32) -> u32 {
        self.signatures[index as usize].symbol
    }

    // Only valid when a is a longest match. A shortened left token
    // must use replay without the longest-match shortcut.
    #[inline(always)]
    pub(super) fn compatible(&self, t: &BpeTables, a: u32, b: u32, span: usize, lead: u8) -> bool {
        let x = self.signatures[a as usize];

        // The first crossing must take a proper suffix of a. If it took all
        // of a, it would form a longer standalone token at the same start,
        // contradicting longest match. Only use this when the trie includes
        // every formable prefix up to the end of this pair.
        if span <= MAX_TOKEN && x.threats & bit(lead) == 0 {
            return true;
        }
        self.replay(t, a, b, span <= MAX_TOKEN)
    }

    // A repaired token may be a shorter prefix. In that case a crossing
    // involving its entire left edge is possible, even for a short span.
    #[inline(always)]
    pub(super) fn replay(&self, t: &BpeTables, a: u32, b: u32, longest: bool) -> bool {
        let x = self.signatures[a as usize];
        let y = self.signatures[b as usize];
        let mut i = (x.edges >> 8) as usize;
        let mut j = ((y.edges >> 8) + (y.edges & 255)) as usize;
        loop {
            let l = self.steps[i];
            if l.barrier == u32::MAX && longest {
                return true;
            }
            let r = self.steps[j];
            let cross = (t.get_value(&l.symbol, &r.symbol) >> 32) as u32;
            // Three competitors in position order: left, crossing, right.
            // While both exposed symbols stay fixed, a side can finish its
            // next edge change iff all intervening ranks beat the competitors.
            // Consuming a prefix on the losing side leaves its maximum intact.
            if l.barrier <= r.barrier && l.barrier <= cross {
                if l.barrier == u32::MAX {
                    return true;
                }
                i += 1;
            } else if cross <= r.barrier {
                return false;
            } else {
                j -= 1;
            }
        }
    }
}
