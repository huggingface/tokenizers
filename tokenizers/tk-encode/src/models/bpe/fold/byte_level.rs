//! Which characters a byte-level vocab can emit as one token instead of as their individual bytes.
//!
//! A byte-level model's atoms are the 256 bytes, so the character え reaches the merge loop as
//! three symbols that then merge back together.
//! If the assembly is *predetermined* we can skip it: seed the merge loop with the character's
//! token directly.
//!
//! 1. The bytes must collapse to exactly one symbol, replayed the way BPE picks --
//!    lowest rank, leftmost on a tie.
//! 2. No step may be pre-emptable by a token *outside* the character. Bytes do not know where
//!    the character ends: if a left neighbour can merge with our first symbol at a lower rank,
//!    it fires first and the assembly never happens.
//!
//! Characters that pass (1) and whose finished product has `min_op > highest_rank`, but fail (2)
//! globally due to fragment tokens in the vocab, still enter [`SparseFold`] with a per-occurrence
//! [`AtomRule`] guard (inspired by `crusoecloud/fastokens#74` and `#98`).

use ahash::AHashMap;
use std::cmp;

use crate::models::bpe::tables::NO_SYMBOL;
use crate::models::bpe::{MergeMap, Vocab};
use crate::utils::byte_level::{BYTES_CHAR_LOOKUP, char_to_byte};

const FRAG_MAX: usize = 8;

/// Per-character boundary fragment guard: `heads` are byte strings that, immediately before the
/// char, complete a vocab token ending inside it; `tails` are byte strings that, immediately after
/// it, complete a vocab token starting inside it.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub(crate) struct AtomRule {
    pub(crate) before: [u64; 4],
    pub(crate) after: [u64; 4],
    pub(crate) head_km: Vec<(u64, u64)>,
    pub(crate) tail_km: Vec<(u64, u64)>,
    pub(crate) long_heads: Vec<Box<[u8]>>,
    pub(crate) long_tails: Vec<Box<[u8]>>,
}

/// What one vocab token is worth to the fold table.
pub(super) enum Fold {
    /// A single character whose bytes assemble to exactly this token, un-stealably.
    Folds(char, u32),
    /// Formable with `min_op > highest_rank`, safe whenever `AtomRule` does not fire on neighbors.
    Guarded(char, u32, u16),
    /// Formable, but cannot safely fold (product merges too early or rule table overflow).
    Unsafe,
    /// Not a single character, or its bytes never assemble at all. Nothing to record.
    Skip,
}

pub(super) struct ByteLevelFold<'a> {
    /// byte -> internal id of that byte's own one-character token. A byte's VALUE is not its
    /// external id (gpt2: 0x41 -> 32, 0x20 -> 220), which is why this indirection exists.
    byte_internal: [u32; 256],
    /// Lowest rank at which the symbol can be taken from the left / right, counting only
    /// neighbours reachable at a character boundary.
    merge_rank_left: Vec<u32>,
    merge_rank_right: Vec<u32>,
    /// Lowest rank of *any* merge using each internal symbol as either operand.
    min_op: Vec<u32>,
    heads: AHashMap<Vec<u8>, Vec<Box<[u8]>>>,
    tails: AHashMap<Vec<u8>, Vec<Box<[u8]>>>,
    rules: Vec<AtomRule>,
    rule_head_counts: Vec<usize>,
    rule_ix: AHashMap<AtomRule, u16>,
    bigrams: Box<[u64]>,
    merges: &'a MergeMap,
    internal_id_map: &'a [u32],
    unmap: &'a [u32],
}

impl<'a> ByteLevelFold<'a> {
    /// byte -> internal id of that byte's own token. Needed by the encoder for the fallback path:
    /// a character that does not fold is emitted as its bytes.
    pub(super) fn byte_internal(&self) -> [u32; 256] {
        self.byte_internal
    }

    pub(super) fn into_guards(self) -> (Vec<AtomRule>, Vec<usize>, Box<[u64]>) {
        (self.rules, self.rule_head_counts, self.bigrams)
    }

    pub(super) fn new(
        vocab: &Vocab,
        merges: &'a MergeMap,
        internal_id_map: &'a [u32],
        unmap: &'a [u32],
    ) -> Self {
        let iid = |external: u32| {
            internal_id_map
                .get(external as usize)
                .copied()
                .unwrap_or(NO_SYMBOL)
        };

        let mut byte_internal = [NO_SYMBOL; 256];
        let mut buf = [0u8; 4];
        for b in 0..256usize {
            if let Some(&external) = vocab.get(&*BYTES_CHAR_LOOKUP[b].encode_utf8(&mut buf)) {
                byte_internal[b] = iid(external);
            }
        }

        let (merge_rank_left, merge_rank_right, min_op, heads, tails, bigrams) =
            boundary_merge_ranks(vocab, merges, internal_id_map, unmap.len());

        Self {
            byte_internal,
            merge_rank_left,
            merge_rank_right,
            min_op,
            heads,
            tails,
            rules: vec![AtomRule::default()],
            rule_head_counts: vec![0],
            rule_ix: AHashMap::new(),
            bigrams,
            merges,
            internal_id_map,
            unmap,
        }
    }

    fn iid(&self, external: u32) -> u32 {
        self.internal_id_map
            .get(external as usize)
            .copied()
            .unwrap_or(NO_SYMBOL)
    }

    fn intern_rule(&mut self, bytes: &[u8]) -> Option<u16> {
        let mut raw_heads: Vec<Box<[u8]>> = Vec::new();
        let mut raw_tails: Vec<Box<[u8]>> = Vec::new();
        let mut before = [0u64; 4];
        let mut after = [0u64; 4];
        for k in 1..bytes.len() {
            if let Some(hs) = self.heads.get(&bytes[..k]) {
                for h in hs {
                    let last = h[h.len() - 1];
                    before[(last >> 6) as usize] |= 1u64 << (last & 63);
                    raw_heads.push(h.clone());
                }
            }
            if let Some(ts) = self.tails.get(&bytes[k..]) {
                for tl in ts {
                    let first = tl[0];
                    after[(first >> 6) as usize] |= 1u64 << (first & 63);
                    raw_tails.push(tl.clone());
                }
            }
        }
        raw_heads.sort();
        raw_heads.dedup();
        raw_tails.sort();
        raw_tails.dedup();
        if raw_heads.is_empty() && raw_tails.is_empty() {
            return Some(0);
        }
        let head_count = raw_heads.len();
        let pack8 = |f: &[u8]| {
            let mut x = [0u8; 8];
            x[..f.len()].copy_from_slice(f);
            u64::from_le_bytes(x)
        };
        let low_mask = |l: usize| {
            if l == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * l)) - 1
            }
        };
        let head_km: Vec<(u64, u64)> = raw_heads
            .iter()
            .filter(|h| h.len() <= FRAG_MAX)
            .map(|h| {
                let sh = 64 - 8 * h.len() as u32;
                (pack8(h) << sh, low_mask(h.len()) << sh)
            })
            .collect();
        let tail_km: Vec<(u64, u64)> = raw_tails
            .iter()
            .filter(|t| t.len() <= FRAG_MAX)
            .map(|t| (pack8(t), low_mask(t.len())))
            .collect();
        let long_heads: Vec<Box<[u8]>> = raw_heads
            .into_iter()
            .filter(|h| h.len() > FRAG_MAX)
            .collect();
        let long_tails: Vec<Box<[u8]>> = raw_tails
            .into_iter()
            .filter(|t| t.len() > FRAG_MAX)
            .collect();
        let rule = AtomRule {
            before,
            after,
            head_km,
            tail_km,
            long_heads,
            long_tails,
        };
        if let Some(&ix) = self.rule_ix.get(&rule) {
            return Some(ix);
        }
        let ix = u16::try_from(self.rules.len()).ok()?;
        self.rules.push(rule.clone());
        self.rule_head_counts.push(head_count);
        self.rule_ix.insert(rule, ix);
        Some(ix)
    }

    /// Verdict for `token`, whose external id is `external`. When `allow_guarded` is true, a
    /// multi-byte character that fails only the global boundary steal check (not `min_op`) is
    /// returned as `Fold::Guarded` with its deduplicated [`AtomRule`] index.
    pub(super) fn fold_with_guards(
        &mut self,
        token: &str,
        external: u32,
        allow_guarded: bool,
    ) -> Fold {
        let Some(bytes) = token.chars().map(char_to_byte).collect::<Option<Vec<u8>>>() else {
            return Fold::Skip;
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return Fold::Skip;
        };
        let mut it = text.chars();
        let (Some(ch), None) = (it.next(), it.next()) else {
            return Fold::Skip;
        };

        let mut running: Vec<u32> = bytes
            .iter()
            .map(|&b| self.byte_internal[b as usize])
            .collect();
        if running.contains(&NO_SYMBOL) {
            return Fold::Skip;
        }
        let mut highest_rank = 0;
        let mut boundary_stealable = false;
        while running.len() > 1 {
            let mut best: Option<(usize, u32, u32)> = None;
            for i in 0..running.len() - 1 {
                let pair = (
                    self.unmap[running[i] as usize],
                    self.unmap[running[i + 1] as usize],
                );
                if let Some((rank, product)) = self.merges.get(&pair)
                    && best.is_none_or(|(_, best_rank, _)| *rank < best_rank)
                {
                    best = Some((i, *rank, self.iid(*product)));
                }
            }
            let Some((i, rank, product)) = best else {
                return Fold::Skip;
            };
            if rank >= self.merge_rank_right[running[0] as usize]
                || rank >= self.merge_rank_left[*running.last().unwrap() as usize]
            {
                if !allow_guarded {
                    return Fold::Unsafe;
                }
                boundary_stealable = true;
            }
            running[i] = product;
            running.remove(i + 1);
            highest_rank = highest_rank.max(rank);
        }
        let target = running[0];
        if target != self.iid(external) {
            return Fold::Skip;
        }
        if bytes.len() > 1 {
            if highest_rank >= self.merge_rank_right[target as usize]
                || highest_rank >= self.merge_rank_left[target as usize]
            {
                return Fold::Unsafe;
            }
            if boundary_stealable {
                if self.min_op[target as usize] <= highest_rank {
                    return Fold::Unsafe;
                }
                return match self.intern_rule(&bytes) {
                    Some(0) => Fold::Folds(ch, target),
                    Some(ix) => Fold::Guarded(ch, target, ix),
                    None => Fold::Unsafe,
                };
            }
        }
        Fold::Folds(ch, target)
    }

    #[cfg(test)]
    pub(super) fn fold(&mut self, token: &str, external: u32) -> Fold {
        self.fold_with_guards(token, external, false)
    }
}

/// A folded character's edges are character boundaries by construction, and UTF-8
/// pins down what may be there:
///
/// - right neighbour = the next character's FIRST byte -> ASCII or a lead byte, never 0x80..=0xBF
/// - left  neighbour = the previous character's LAST byte -> never a lead byte, so always < 0xC0
#[allow(clippy::type_complexity)]
fn boundary_merge_ranks(
    vocab: &Vocab,
    merges: &MergeMap,
    internal_id_map: &[u32],
    n_internal: usize,
) -> (
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
    AHashMap<Vec<u8>, Vec<Box<[u8]>>>,
    AHashMap<Vec<u8>, Vec<Box<[u8]>>>,
    Box<[u64]>,
) {
    const BIGRAM_BITS: usize = 1 << 19; // 64 KB
    let mut bigrams = vec![0u64; BIGRAM_BITS / 64].into_boxed_slice();
    let mut heads: AHashMap<Vec<u8>, Vec<Box<[u8]>>> = AHashMap::new();
    let mut tails: AHashMap<Vec<u8>, Vec<Box<[u8]>>> = AHashMap::new();

    // First and last real byte of every token, plus fragment heads/tails and char bigrams in one pass.
    let (mut first, mut last) = (vec![0xFFu8; n_internal], vec![0xFFu8; n_internal]);
    for (token, external) in vocab {
        let Some(bytes) = token.chars().map(char_to_byte).collect::<Option<Vec<u8>>>() else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        if let Some(i) = internal_id_map
            .get(*external as usize)
            .copied()
            .filter(|i| (*i as usize) < n_internal)
        {
            first[i as usize] = bytes[0];
            last[i as usize] = bytes[bytes.len() - 1];
        }
        let lead_cont = bytes
            .iter()
            .take_while(|&&x| x & 0xC0 == 0x80)
            .count()
            .min(3);
        if lead_cont > 0 && lead_cont < bytes.len() {
            tails
                .entry(bytes[..lead_cont].to_vec())
                .or_default()
                .push(bytes[lead_cont..].into());
        }
        if let Some(p) = bytes.iter().rposition(|&x| x & 0xC0 != 0x80) {
            let need = match bytes[p] {
                0xC0..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF7 => 4,
                _ => 1,
            };
            if bytes.len() - p < need && p > 0 {
                heads
                    .entry(bytes[p..].to_vec())
                    .or_default()
                    .push(bytes[..p].into());
            }
        }
        // Record complete adjacent UTF-8 character bigrams inside `bytes`.
        let mut pos = lead_cont;
        let mut prev_cp = u32::MAX;
        while pos < bytes.len() {
            let b0 = bytes[pos];
            let clen = match b0 {
                0x00..=0x7F => 1,
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => {
                    prev_cp = u32::MAX;
                    pos += 1;
                    continue;
                }
            };
            if pos + clen > bytes.len() {
                break;
            }
            if let Ok(s) = std::str::from_utf8(&bytes[pos..pos + clen]) {
                let cp = s.chars().next().unwrap() as u32;
                if prev_cp != u32::MAX {
                    let bit =
                        super::bigram_bit(((prev_cp as u64) << 21) | (cp as u64), BIGRAM_BITS);
                    bigrams[bit >> 6] |= 1u64 << (bit & 63);
                }
                prev_cp = cp;
                pos += clen;
            } else {
                prev_cp = u32::MAX;
                pos += 1;
            }
        }
    }
    // 0xC0/0xC1 are overlong lead bytes and cannot occur on either side.
    let starts_at_boundary = |i: u32| first[i as usize] < 0x80 || first[i as usize] >= 0xC2;
    let ends_at_boundary = |i: u32| last[i as usize] < 0xC0;

    let iid = |external: u32| {
        internal_id_map
            .get(external as usize)
            .copied()
            .unwrap_or(NO_SYMBOL)
    };
    let mut left = vec![u32::MAX; internal_id_map.len()];
    let mut right = vec![u32::MAX; internal_id_map.len()];
    let mut min_op = vec![u32::MAX; n_internal];
    for ((a, b), (rank, _)) in merges.iter() {
        let (ia, ib) = (iid(*a), iid(*b));
        if ia == NO_SYMBOL
            || ib == NO_SYMBOL
            || ia as usize >= n_internal
            || ib as usize >= n_internal
        {
            continue;
        }
        min_op[ia as usize] = cmp::min(min_op[ia as usize], *rank);
        min_op[ib as usize] = cmp::min(min_op[ib as usize], *rank);
        if starts_at_boundary(ib) {
            left[ia as usize] = cmp::min(left[ia as usize], *rank);
        }
        if ends_at_boundary(ia) {
            right[ib as usize] = cmp::min(right[ib as usize], *rank);
        }
    }
    (left, right, min_op, heads, tails, bigrams)
}

#[cfg(test)]
mod test {
    use super::{ByteLevelFold, Fold};
    use crate::models::bpe::{MergeMap, Vocab};
    use crate::utils::byte_level::BYTES_CHAR_LOOKUP;

    /// 'é' is U+00E9 = bytes C3 A9; both are printable latin-1, so the byte-level names are the
    /// identity chars 'Ã' and '©' and the vocab spells the character "Ã©".
    fn setup(extra_merge: bool) -> (Vocab, MergeMap) {
        let vocab = Vocab::from_iter(vec![
            ("Ã".to_string(), 0),  // byte 0xC3
            ("©".to_string(), 1),  // byte 0xA9
            ("Ã©".to_string(), 2), // the character é
            ("x".to_string(), 3),
            ("xÃ".to_string(), 4),
        ]);
        let mut merges = MergeMap::new();
        merges.insert((0, 1), (1, 2)); // Ã + © -> é at rank 1
        if extra_merge {
            // x + Ã at rank 0: a left neighbour "x" grabs our first byte first, so the
            // assembly of é never happens and folding it would be wrong.
            merges.insert((3, 0), (0, 4));
        }
        (vocab, merges)
    }

    #[test]
    fn folds_when_nothing_can_steal_an_edge() {
        let (vocab, merges) = setup(false);
        let ids = [0, 1, 2, 3, 4];
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("Ã©", 2), Fold::Folds('é', 2)));
    }

    #[test]
    fn rejects_a_boundary_steal() {
        let (vocab, merges) = setup(true);
        let ids = [0, 1, 2, 3, 4];
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("Ã©", 2), Fold::Unsafe));
    }

    #[test]
    fn rejects_a_merge_that_takes_the_finished_character_too_early() {
        let vocab = Vocab::from_iter(vec![
            ("a".to_string(), 0),
            ("Ã".to_string(), 1),
            ("©".to_string(), 2),
            ("Ã©".to_string(), 3),
            ("aÃ©".to_string(), 4),
            ("aa".to_string(), 5),
        ]);
        let mut merges = MergeMap::new();
        merges.insert((0, 3), (0, 4)); // a + Ã© -> aÃ©
        merges.insert((0, 0), (1, 5)); // a + a -> aa
        merges.insert((1, 2), (2, 3)); // Ã + © -> Ã©
        let ids = [0, 1, 2, 3, 4, 5];
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        // é assembles at rank 2, but `a + é -> aÃ©` has priority(rank 0): a merge that consumes the
        // *assembled* é would "steal" it, would change the order. Folding é makes it available from the start,
        // so for "aaé" the rank-0 merge "a + é" outranks `a + a` @ rank 1:
        //
        //   folded     [a, a, é]     a+é  → [a, aÃ©]  = [0, 4]   ✗
        //   unseeded   [a, a, Ã, ©]  a+a  → [aa, é] = [5, 3]   ✓
        //
        // Unseeded, é only exists after `Ã + ©` @ rank 2, so `a + a` forms first and the lone
        // `a` that `a + é` needed is already gone. That's why we added highest rank check
        assert!(matches!(f.fold("Ã©", 3), Fold::Unsafe));
    }

    #[test]
    fn skips_what_is_not_one_character() {
        let (vocab, merges) = setup(false);
        let ids = [0, 1, 2, 3, 4];
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("xÃ", 4), Fold::Skip)); // two characters once decoded
        assert!(matches!(f.fold("<|endoftext|>", 9), Fold::Skip)); // '<' is fine, '|' is not remapped
        assert!(matches!(f.fold("Ã", 0), Fold::Skip)); // lone 0xC3 is not valid UTF-8
        assert!(matches!(f.fold("x", 3), Fold::Folds('x', 3))); // ASCII needs no assembly
    }

    // Byte-level merges in a gpt2-like encoding. Byte level rewrites the vocab so every byte is a
    // printable char; bytes 0x80..=0xA0 become U+0122.. and 0xAE..=0xFF stay themselves.
    // U+671D 朝 → E6 9C 9D -> 'æ','ľ','Ŀ'
    // U+65E5 日 → E6 97 A5 -> 'æ','Ĺ','¥'
    //
    // 朝 assembles with ('æ','ľ') and ('æľ','Ŀ'), so it may only merge if no merge pair can take
    // an edge symbol first. We add such a pair:('Ŀ','æ') 9D E6, which appear in 朝朝 and 朝日
    // at the boundary `.. 9D | E6 ..`. It has to be a LEAD byte (E6) doing the stealing: the symbol
    // after a complete character is always the next character's first byte.
    enum Thief {
        None,
        Lead,
        Continuation,
    }

    fn cjk_vocab(thief: Thief) -> (Vocab, MergeMap, Vec<u32>) {
        assert_eq!(
            [0xE6u8, 0x9C, 0x9D].map(|b| BYTES_CHAR_LOOKUP[b as usize]),
            ['æ', 'ľ', 'Ŀ']
        );
        let mut vocab = Vocab::from_iter(vec![
            ("æ".to_string(), 0),   // E6
            ("ľ".to_string(), 1),   // 9C
            ("Ŀ".to_string(), 2),   // 9D
            ("æľ".to_string(), 3),  // E6 9C
            ("æľĿ".to_string(), 4), // E6 9C 9D = 朝
        ]);
        let mut merges = MergeMap::new();
        // (left, right) -> (rank, product). Ranks leave room below for the thief.
        merges.insert((0, 1), (1, 3)); // 'æ' + 'ľ'  -> "æľ"
        merges.insert((3, 2), (2, 4)); // "æľ" + 'Ŀ' -> 朝
        match thief {
            Thief::None => {}
            Thief::Lead => {
                vocab.insert("Ŀæ".to_string(), 5); // 9D E6, straddles a character boundary
                merges.insert((2, 0), (0, 5)); // rank 0, below every step of 朝's assembly
            }
            Thief::Continuation => {
                vocab.insert("Ģ".to_string(), 5); // 80
                vocab.insert("ĿĢ".to_string(), 6); // 9D 80, never at a boundary
                merges.insert((2, 5), (0, 6));
            }
        }
        let ids = (0..vocab.len() as u32).collect();
        (vocab, merges, ids)
    }

    #[test]
    fn folds_a_cjk_char_when_no_neighbour_can_steal() {
        let (vocab, merges, ids) = cjk_vocab(Thief::None);
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Folds('朝', 4)));
    }

    #[test]
    fn refuses_the_same_char_once_a_lead_byte_can_steal() {
        let (vocab, merges, ids) = cjk_vocab(Thief::Lead);
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Unsafe));
    }

    #[test]
    fn a_continuation_byte_cannot_steal_so_it_still_folds() {
        let (vocab, merges, ids) = cjk_vocab(Thief::Continuation);
        let mut f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Folds('朝', 4)));
    }
}
