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
//! Fail either test and the character gets no entry: the encoder emits its bytes and the
//! merge loop assembles them, which is always exact. The fold is a shortcut, never a
//! requirement; a missing entry only costs speed.

use std::cmp;

use crate::models::bpe::tables::NO_SYMBOL;
use crate::models::bpe::{MergeMap, Vocab};
use crate::utils::byte_level::{BYTES_CHAR_LOOKUP, char_to_byte};

/// What one vocab token is worth to the fold table.
pub(super) enum Fold {
    /// A single character whose bytes assemble to exactly this token, un-stealably.
    Folds(char, u32),
    /// Only valid with the indicated neighbours inside this pre-token.
    Context(char, u32, u16),
    /// Formable, but some step could be pre-empted by a neighbour. Worth counting: a high count
    /// means the vocab has lots of near-misses, not that the fold is broken.
    Unsafe,
    /// Not a single character, or its bytes never assemble at all. Nothing to record.
    Skip,
}

// Build-time minima over *all* possible neighbours, including merged tokens.
// Only symbols with a possible right competitor need a row for E0..EF.
#[derive(Clone)]
struct ContextRanks {
    left: u32,
    right: Option<Box<[u32; 8]>>,
}

pub(super) struct ByteLevelFold<'a> {
    /// byte -> internal id of that byte's own one-character token. A byte's VALUE is not its
    /// external id (gpt2: 0x41 -> 32, 0x20 -> 220), which is why this indirection exists.
    byte_internal: [u32; 256],
    /// Lowest rank at which the symbol can be taken from the left / right, counting only
    /// neighbours reachable at a character boundary.
    merge_rank_left: Vec<u32>,
    merge_rank_right: Vec<u32>,
    context: Vec<ContextRanks>,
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

        let (merge_rank_left, merge_rank_right, context) =
            boundary_merge_ranks(vocab, merges, internal_id_map, unmap.len());

        Self {
            byte_internal,
            merge_rank_left,
            merge_rank_right,
            context,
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

    /// Verdict for `token`, whose external id is `external`.
    pub(super) fn fold(&self, token: &str, external: u32) -> Fold {
        let Some(bytes) = token.chars().map(char_to_byte).collect::<Option<Vec<u8>>>() else {
            // if any of the byte was not in the lookup return
            return Fold::Skip;
        };
        // The table is keyed by codepoint, so only single-character tokens can go in it. Note
        // this also drops lone bytes >= 0x80, which are not characters on their own.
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
            return Fold::Skip; // a byte with no token of its own: never assemblable
        }
        // Now we loop over the bytes of the char and apply bpe: loop on global merge, merge then
        // loop on global merge, merge, etc
        let mut highest_rank = 0;
        let mut mask = 0x1ffu16;
        let mut conditional = false;
        let mut guard = |left: u32, right: u32, rank: u32| {
            if rank < self.merge_rank_right[left as usize]
                && rank < self.merge_rank_left[right as usize]
            {
                return true;
            }
            if bytes.len() != 3 {
                return false;
            }
            conditional = true;
            // Keep only entries usable inside a span. Bit 8 allows span end.
            if rank >= self.context[left as usize].left {
                return false;
            }
            let Some(ranks) = &self.context[right as usize].right else {
                return true;
            };
            for (i, &other) in ranks.iter().enumerate() {
                if other <= rank {
                    mask &= !(1 << i);
                }
            }
            true
        };
        while running.len() > 1 {
            let mut best: Option<(usize, u32, u32)> = None;
            // we loop on the ranks of the different global merges and comput the best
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
                return Fold::Skip; // stuck above one symbol: reference BPE stops here too
            };
            if !guard(running[0], *running.last().unwrap(), rank) {
                return Fold::Unsafe;
            }
            running[i] = product;
            running.remove(i + 1);
            highest_rank = highest_rank.max(rank);
        }
        // A multi-byte character only exists after its highest-ranked step.
        // No neighbour may merge with it at a lower rank.
        if bytes.len() > 1 && !guard(running[0], running[0], highest_rank) {
            return Fold::Unsafe;
        }

        debug_assert_eq!(running[0], self.iid(external));
        if conditional {
            return Fold::Context(ch, running[0], mask);
        }
        Fold::Folds(ch, running[0])
    }
}

/// A folded character's edges are character boundaries by construction, and UTF-8
/// pins down what may be there:
///
/// - right neighbour = the next character's FIRST byte -> ASCII or a lead byte, never 0x80..=0xBF
/// - left  neighbour = the previous character's LAST byte -> never a lead byte, so always < 0xC0
fn boundary_merge_ranks(
    vocab: &Vocab,
    merges: &MergeMap,
    internal_id_map: &[u32],
    n_internal: usize,
) -> (Vec<u32>, Vec<u32>, Vec<ContextRanks>) {
    // First and last real byte of every token.
    let (mut first, mut last) = (vec![0xFFu8; n_internal], vec![0xFFu8; n_internal]);
    for (token, external) in vocab {
        let Some(i) = internal_id_map
            .get(*external as usize)
            .copied()
            .filter(|i| (*i as usize) < n_internal)
        else {
            continue;
        };
        let Some(bytes) = token.chars().map(char_to_byte).collect::<Option<Vec<u8>>>() else {
            continue;
        };
        if let (Some(f), Some(l)) = (bytes.first(), bytes.last()) {
            first[i as usize] = *f;
            last[i as usize] = *l;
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
    let mut context = vec![
        ContextRanks {
            left: u32::MAX,
            right: None
        };
        n_internal
    ];
    let mut right = vec![u32::MAX; internal_id_map.len()];
    for ((a, b), (rank, _)) in merges.iter() {
        let (ia, ib) = (iid(*a), iid(*b));
        if ia == NO_SYMBOL
            || ib == NO_SYMBOL
            || ia as usize >= n_internal
            || ib as usize >= n_internal
        {
            continue;
        }
        if starts_at_boundary(ib) {
            left[ia as usize] = cmp::min(left[ia as usize], *rank);
            let lead = first[ib as usize];
            if (0xe0..=0xef).contains(&lead) || lead == 0xff {
                let row = context[ia as usize]
                    .right
                    .get_or_insert_with(|| Box::new([u32::MAX; 8]));
                if lead == 0xff {
                    for slot in row.iter_mut() {
                        *slot = (*slot).min(*rank);
                    }
                } else {
                    // A conflict for either lead conservatively disables both.
                    let slot = &mut row[(lead & 7) as usize];
                    *slot = (*slot).min(*rank);
                }
            }
        }
        if (0x80..=0xbf).contains(&last[ia as usize]) || last[ia as usize] == 0xff {
            let slot = &mut context[ib as usize].left;
            *slot = (*slot).min(*rank);
        }
        if ends_at_boundary(ia) {
            right[ib as usize] = cmp::min(right[ib as usize], *rank);
        }
    }
    (left, right, context)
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
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("Ã©", 2), Fold::Folds('é', 2)));
    }

    #[test]
    fn rejects_a_boundary_steal() {
        let (vocab, merges) = setup(true);
        let ids = [0, 1, 2, 3, 4];
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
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
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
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
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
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
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Folds('朝', 4)));
    }

    // The encoder only uses conditional entries for a complete byte alphabet.
    fn complete_table(mut vocab: Vocab, merges: MergeMap) -> super::super::SparseFold {
        for c in BYTES_CHAR_LOOKUP.iter() {
            let next = vocab.len() as u32;
            vocab.entry(c.to_string()).or_insert(next);
        }
        let ids: Vec<_> = (0..vocab.len() as u32).collect();
        super::super::build(&vocab, &merges, &ids, &ids, true).0
    }

    #[test]
    fn conditional_three_byte_folds_check_the_local_lead_range() {
        for ch in ["ก", "あ", "한", "Ａ"] {
            let (mut vocab, mut merges, _) = cjk_vocab(Thief::None);
            let bytes = ch.as_bytes();
            let [a, b, c] = [0, 1, 2].map(|i| BYTES_CHAR_LOOKUP[bytes[i] as usize]);
            vocab.clear();
            for (id, word) in [
                a.to_string(),
                b.to_string(),
                c.to_string(),
                format!("{a}{b}"),
                format!("{a}{b}{c}"),
                format!("{a}{c}"),
                format!("{c}{a}{c}"),
            ]
            .into_iter()
            .enumerate()
            {
                vocab.insert(word, id as u32);
            }
            merges.insert((0, 2), (3, 5));
            merges.insert((2, 5), (0, 6));
            let table = complete_table(vocab, merges);
            let get = |s: &str| table.get_bytes(s.as_bytes(), 0, bytes[0], 3);
            assert_eq!(get(ch), 4);
            assert_eq!(get(&ch.repeat(2)), crate::models::bpe::tables::NO_SYMBOL);
            assert_eq!(
                get(&format!("{ch}a")),
                crate::models::bpe::tables::NO_SYMBOL
            );
        }
    }

    #[test]
    fn refuses_the_same_char_once_a_lead_byte_can_steal() {
        let (vocab, merges, ids) = cjk_vocab(Thief::Lead);
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Unsafe));
        let table = complete_table(vocab, merges);
        let get = |s: &str, pos| table.get_bytes(s.as_bytes(), pos, 0xe6, 3);
        let none = crate::models::bpe::tables::NO_SYMBOL;
        assert_eq!(get("朝朝", 0), none);
        assert_eq!(get("朝朝", 3), none);
        assert_eq!(get("朝一", 0), none);
        assert_eq!(get("a朝", 1), none);
        assert_eq!(get("朝a", 0), none);
    }

    #[test]
    fn a_merged_right_neighbour_can_take_the_finished_han_symbol() {
        let (mut vocab, mut merges, _) = cjk_vocab(Thief::None);
        // The right operand is itself a merge product. Even a tie with
        // the last assembly step must keep the E6 context on the byte path.
        vocab.insert("æĿ".to_string(), 5);
        vocab.insert("æľĿæĿ".to_string(), 6);
        merges.insert((0, 2), (0, 5));
        merges.insert((4, 5), (2, 6));
        let table = complete_table(vocab, merges);
        assert_eq!(
            table.get_bytes("朝\u{e000}".as_bytes(), 0, 0xe6, 3),
            crate::models::bpe::tables::NO_SYMBOL
        );
        for (i, next) in ["一", "好", "朝", "爱", "藏", "高"].iter().enumerate() {
            let text = format!("朝{next}");
            let got = table.get_bytes(text.as_bytes(), 0, 0xe6, 3);
            let none = crate::models::bpe::tables::NO_SYMBOL;
            assert_eq!(got, if i == 2 { none } else { 4 }, "{text}");
        }
    }

    #[test]
    fn a_left_thief_of_the_finished_symbol_prevents_folding() {
        let (mut vocab, mut merges, _) = cjk_vocab(Thief::None);
        vocab.insert("ĿæľĿ".to_string(), 5);
        merges.insert((2, 4), (2, 5));
        let table = complete_table(vocab, merges);
        let bytes = "朝朝".as_bytes();
        assert_eq!(
            table.get_bytes("朝一".as_bytes(), 0, 0xe6, 3),
            crate::models::bpe::tables::NO_SYMBOL
        );
        assert_eq!(
            table.get_bytes(bytes, 3, 0xe6, 3),
            crate::models::bpe::tables::NO_SYMBOL
        );
    }

    #[test]
    fn a_continuation_byte_cannot_steal_so_it_still_folds() {
        let (vocab, merges, ids) = cjk_vocab(Thief::Continuation);
        let f = ByteLevelFold::new(&vocab, &merges, &ids, &ids);
        assert!(matches!(f.fold("æľĿ", 4), Fold::Folds('朝', 4)));
    }
}
