//! A table that remembers which token ids a word encodes to, so the tokenization
//! model (the expensive step) only encodes each word once.
//!
//! Short words (1..=15 bytes) pack directly into a nonzero `u128` inline key
//! inside a 32-byte cache-line-aligned slot ([`WordCacheSlot`]), with up to
//! [`MAX_INLINE_IDS`] (3) ids stored inline and longer id sequences in a spill
//! pool. Longer words (>15 bytes) live in a separate exact [`LongCache`] backed
//! by a byte arena and verified with a byte comparison, so cache hits are
//! 100% exact for every word length.
//!
//! The short table uses single-array linear probing (no separate tag array),
//! grows up to `max_cap` at 50% load factor, and promotes displaced hits back
//! to their home slot so repeat hits take the one-load fast path.

use std::iter::Iterator;

pub const MAX_INLINE_IDS: usize = 3;
pub const MAX_INLINE_KEY_BYTES: usize = 15;

/// Sentinel key in [`Pending`] for spans longer than [`MAX_INLINE_KEY_BYTES`].
/// Never equals a real inline key (whose top byte is `1..=15`) or empty (`0`).
pub const LONG_KEY: u128 = u128::MAX;

const MAX_GROW_SLOTS: usize = 1 << 20; // 1M slots * 32B = 32 MiB cap
const LONG_MIN_SLOTS: usize = 1 << 10; // 1024 slots
const LONG_MAX_SLOTS: usize = 1 << 18; // 256k slots
const LONG_MAX_BYTES: usize = 32 << 20; // 32 MiB byte arena cap

/// Masks for the low and high `u64` halves of a `u128` inline key, indexed by length `0..=15`.
const KEEP_LOW_HALVES: ([u64; 16], [u64; 16]) = {
    let mut lo = [0u64; 16];
    let mut hi = [0u64; 16];
    let mut n = 0usize;
    while n < 16 {
        lo[n] = if n >= 8 {
            u64::MAX
        } else {
            (1u64 << (n * 8)) - 1
        };
        hi[n] = if n <= 8 {
            0
        } else {
            (1u64 << ((n - 8) * 8)) - 1
        };
        n += 1;
    }
    (lo, hi)
};

#[inline(always)]
pub fn prefetch_l1(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

#[inline(always)]
pub fn prefetch_l2(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T1);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Pack `1..=15` bytes + length tag into a nonzero `u128`. Returns `None` if empty or `> 15` bytes.
#[inline(always)]
pub fn pack_key(bytes: &[u8]) -> Option<u128> {
    let n = bytes.len();
    if n == 0 || n > MAX_INLINE_KEY_BYTES {
        return None;
    }
    let mut buf = [0u8; 16];
    buf[..n].copy_from_slice(bytes);
    buf[15] = n as u8;
    Some(u128::from_le_bytes(buf))
}

/// Fast branch-free packer for `buf[start..start + len]` when `1 <= len <= 15`.
#[inline(always)]
pub fn pack_key_at(buf: &[u8], start: usize, len: usize) -> u128 {
    debug_assert!((1..=MAX_INLINE_KEY_BYTES).contains(&len));
    if start + 16 <= buf.len() {
        // SAFETY: `start + 16 <= buf.len()`, so two unaligned `u64` reads are in bounds.
        let (lo, hi) = unsafe {
            let p = buf.as_ptr().add(start);
            (
                u64::from_le_bytes(p.cast::<[u8; 8]>().read_unaligned()),
                u64::from_le_bytes(p.add(8).cast::<[u8; 8]>().read_unaligned()),
            )
        };
        let lo = lo & KEEP_LOW_HALVES.0[len & 15];
        let hi = (hi & KEEP_LOW_HALVES.1[len & 15]) | ((len as u64) << 56);
        (lo as u128) | ((hi as u128) << 64)
    } else {
        let mut b = [0u8; 16];
        b[..len].copy_from_slice(&buf[start..start + len]);
        b[15] = len as u8;
        u128::from_le_bytes(b)
    }
}

/// Single-multiply mixer for a packed `u128` key.
#[inline(always)]
pub fn hash_key(key: u128) -> u64 {
    let lo = key as u64;
    let hi = (key >> 64) as u64;
    let mut h = (lo ^ hi.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 29;
    h
}

/// Fast non-zero 64-bit hash for spans longer than 15 bytes.
#[inline]
pub fn hash_long(b: &[u8]) -> u64 {
    const K0: u64 = 0xA076_1D64_78BD_642F;
    const K1: u64 = 0xE703_7ED1_A0B4_28DB;
    const K2: u64 = 0x8EBC_6AF0_9C88_C6E3;
    const K3: u64 = 0x5899_65CC_7537_4CC3;
    #[inline(always)]
    fn fold(a: u64, b: u64) -> u64 {
        let p = (a as u128).wrapping_mul(b as u128);
        (p as u64) ^ ((p >> 64) as u64)
    }
    let n = b.len();
    let rd = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let mut acc = (n as u64).wrapping_mul(K2);
    if n >= 16 {
        let mut i = 0usize;
        let mut seed = K3;
        while i + 16 <= n {
            acc = acc.wrapping_add(fold(rd(i) ^ seed, rd(i + 8) ^ K1));
            seed = seed.wrapping_add(K0);
            i += 16;
        }
        acc ^= fold(rd(n - 16) ^ K1, rd(n - 8) ^ K0);
    } else if n >= 8 {
        acc ^= fold(rd(0) ^ K0, rd(n - 8) ^ K1);
    } else {
        for &x in b {
            acc = acc.wrapping_mul(K0).wrapping_add(x as u64);
        }
    }
    let h = fold(acc ^ K3, K1);
    if h == 0 { 1 } else { h }
}

/// A 32-byte cache slot: 16-byte exact inline key (0 = empty), 4-byte length, 3 inline `u32` ids.
/// When `len > MAX_INLINE_IDS`, `v[0]` is the starting offset in `spill`.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordCacheSlot {
    pub(crate) key: u128,
    pub(crate) len: u32,
    pub(crate) v: [u32; MAX_INLINE_IDS],
}

const _: () = assert!(size_of::<WordCacheSlot>() == 32);
const _: () = assert!(align_of::<WordCacheSlot>() == 32);

impl WordCacheSlot {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            key: 0,
            len: 0,
            v: [0; MAX_INLINE_IDS],
        }
    }
}

/// Exact open-addressed cache for words longer than 15 bytes.
#[derive(Clone)]
pub struct LongCache {
    mask: usize,
    len: usize,
    slots: Box<[LongSlot]>,
    bytes: Vec<u8>,
    ids: Vec<u32>,
    max_slots: usize,
    max_bytes: usize,
}

#[derive(Clone, Copy)]
struct LongSlot {
    hash: u64,
    boff: u32,
    blen: u32,
    ioff: u32,
    ilen: u32,
}

impl LongSlot {
    const EMPTY: Self = Self {
        hash: 0,
        boff: 0,
        blen: 0,
        ioff: 0,
        ilen: 0,
    };
}

impl LongCache {
    pub fn new() -> Self {
        Self::with_limits(LONG_MAX_SLOTS, LONG_MAX_BYTES)
    }

    pub fn with_limits(max_slots: usize, max_bytes: usize) -> Self {
        let cap = LONG_MIN_SLOTS.min(max_slots).max(16).next_power_of_two();
        Self {
            mask: cap - 1,
            len: 0,
            slots: vec![LongSlot::EMPTY; cap].into_boxed_slice(),
            bytes: Vec::new(),
            ids: Vec::new(),
            max_slots: max_slots.max(cap),
            max_bytes,
        }
    }

    pub fn clear(&mut self) {
        self.slots.fill(LongSlot::EMPTY);
        self.bytes.clear();
        self.ids.clear();
        self.len = 0;
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        let idx = (hash as usize) & self.mask;
        // SAFETY: `idx < self.slots.len()`.
        prefetch_l2(unsafe { self.slots.as_ptr().add(idx) } as *const u8);
    }

    #[inline]
    pub fn get(&self, text: &[u8], hash: u64) -> Option<&[u32]> {
        let mut idx = (hash as usize) & self.mask;
        let blen = text.len() as u32;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`.
            let s = unsafe { *self.slots.get_unchecked(idx) };
            if s.hash == 0 {
                return None;
            }
            if s.hash == hash && s.blen == blen {
                let bo = s.boff as usize;
                // SAFETY: `bo..bo + text.len()` was inserted from `self.bytes`.
                if unsafe { self.bytes.get_unchecked(bo..bo + text.len()) } == text {
                    let io = s.ioff as usize;
                    return Some(unsafe { self.ids.get_unchecked(io..io + s.ilen as usize) });
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    pub fn insert(&mut self, text: &[u8], hash: u64, ids: &[u32]) {
        if text.len() > self.max_bytes / 4 {
            return;
        }
        if (self.len + 1) * 2 > self.slots.len() || self.bytes.len() + text.len() > self.max_bytes {
            self.grow_or_clear();
        }
        let boff = self.bytes.len() as u32;
        let ioff = self.ids.len() as u32;
        self.bytes.extend_from_slice(text);
        self.ids.extend_from_slice(ids);
        let slot = LongSlot {
            hash,
            boff,
            blen: text.len() as u32,
            ioff,
            ilen: ids.len() as u32,
        };
        let mut idx = (hash as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`.
            let cur = unsafe { self.slots.get_unchecked_mut(idx) };
            if cur.hash == 0 {
                *cur = slot;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow_or_clear(&mut self) {
        let cap = self.slots.len();
        if self.bytes.len() > self.max_bytes / 2 || cap >= self.max_slots {
            self.clear();
            return;
        }
        let new_cap = (cap * 2).min(self.max_slots);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![LongSlot::EMPTY; new_cap].into_boxed_slice();
        for &s in self.slots.iter() {
            if s.hash != 0 {
                let mut idx = (s.hash as usize) & new_mask;
                while new_slots[idx].hash != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = s;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }
}

/// Pre-built immutable seed for [`WordCache`], populated once per model from
/// `prove_fold()` so first-seen short vocab words hit the home slot immediately.
pub struct WordCacheSeed {
    pub(crate) slots: Box<[WordCacheSlot]>,
    pub(crate) len: usize,
}

impl WordCacheSeed {
    /// Build a seed table at <= 1/3 load factor from `(word_bytes, token_id)` pairs.
    /// Every supplied 1..=15-byte entry is guaranteed to be inserted (or `None` is returned).
    pub fn build<'a>(entries: impl Iterator<Item = (&'a [u8], u32)>, count: usize) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let cap = (count * 3).next_power_of_two().max(1 << 16);
        if cap > MAX_GROW_SLOTS {
            return None;
        }
        let mask = cap - 1;
        let mut slots = vec![WordCacheSlot::empty(); cap].into_boxed_slice();
        let mut len = 0usize;
        for (bytes, id) in entries {
            let Some(key) = pack_key(bytes) else {
                continue;
            };
            let hash = hash_key(key);
            let mut idx = (hash as usize) & mask;
            loop {
                let e = &mut slots[idx];
                if e.key == key {
                    break;
                }
                if e.key == 0 {
                    *e = WordCacheSlot {
                        key,
                        len: 1,
                        v: [id, 0, 0],
                    };
                    len += 1;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        if len == 0 {
            return None;
        }
        Some(Self { slots, len })
    }
}

/// Tiny 4 KB (32K-bit) first-sighting filter for long CJK spans (>15 bytes).
/// Fresh running CJK text produces unique multi-char runs that never repeat; skipping
/// `LongCache` probe/insert until the second sighting avoids DRAM misses and arena churn
/// on fresh text while keeping full caching on repeated/warm text.
#[derive(Clone)]
struct SeenLong {
    bits: Box<[u64; 512]>, // 4 KB = 32,768 bits, L1-resident
}

impl SeenLong {
    fn new() -> Self {
        Self {
            bits: Box::new([0u64; 512]),
        }
    }

    #[inline(always)]
    fn saw(&mut self, hash: u64) -> bool {
        let bit = (hash as usize) & 32_767;
        let w = &mut self.bits[bit >> 6];
        let mask = 1u64 << (bit & 63);
        let seen = (*w & mask) != 0;
        *w |= mask;
        seen
    }
}

/// True when a >15-byte span starts with a CJK/Kana/Hangul lead byte (`0xE3..=0xED`):
/// in fresh text these long runs are almost always unique, so we gate `LongCache` on 2nd sighting.
#[inline(always)]
pub fn is_long_cjk_lead(b0: u8) -> bool {
    (0xE3..=0xED).contains(&b0)
}

/// Per-scratch word cache mapping pretoken bytes to token ids.
pub struct WordCache {
    slots: Box<[WordCacheSlot]>,
    mask: usize,
    len: usize,
    max_cap: usize,
    spill: Vec<u32>,
    long: LongCache,
    seen_long: SeenLong,
    seeded: bool,
}

impl WordCache {
    pub fn new(num_slots: usize) -> Self {
        let cap = num_slots.max(16).next_power_of_two();
        if cap != num_slots && num_slots > 0 {
            warn!(
                "WordCache: rounding cache_capacity up from {num_slots} to {cap} slots \
                 (a power of two is required for slot masking); \
                 behavior is unchanged, the table just uses slightly more memory"
            );
        }
        let max_cap = cap.max(MAX_GROW_SLOTS);
        Self {
            slots: vec![WordCacheSlot::empty(); cap].into_boxed_slice(),
            mask: cap - 1,
            len: 0,
            max_cap,
            spill: Vec::new(),
            long: LongCache::new(),
            seen_long: SeenLong::new(),
            seeded: false,
        }
    }

    pub fn from_seed(seed: &WordCacheSeed) -> Self {
        let cap = seed.slots.len();
        let max_cap = cap.max(MAX_GROW_SLOTS);
        Self {
            slots: seed.slots.clone(),
            mask: cap - 1,
            len: seed.len,
            max_cap,
            spill: Vec::new(),
            long: LongCache::new(),
            seen_long: SeenLong::new(),
            seeded: true,
        }
    }

    #[inline(always)]
    pub fn saw_long(&mut self, hash: u64) -> bool {
        self.seen_long.saw(hash)
    }

    #[inline(always)]
    pub fn is_seeded(&self) -> bool {
        self.seeded
    }

    #[inline(always)]
    pub fn slots_ptr_and_mask(&self) -> (*const WordCacheSlot, usize) {
        (self.slots.as_ptr(), self.mask)
    }

    #[inline(always)]
    pub fn prefetch_short_l2(&self, hash: u64) {
        let idx = (hash as usize) & self.mask;
        // SAFETY: `idx <= self.mask < self.slots.len()`.
        prefetch_l2(unsafe { self.slots.as_ptr().add(idx) } as *const u8);
    }

    #[inline(always)]
    pub fn prefetch_long(&self, hash: u64) {
        self.long.prefetch(hash);
    }

    #[inline(always)]
    pub fn get_long(&self, text: &[u8], hash: u64) -> Option<&[u32]> {
        self.long.get(text, hash)
    }

    #[inline]
    pub fn insert_long(&mut self, text: &[u8], hash: u64, ids: &[u32]) {
        self.long.insert(text, hash, ids);
    }

    /// Linear-probe lookup for a short key (`1..=15` bytes). On a displaced hit
    /// (`idx != home`), promotes the entry into its home slot so repeat hits take
    /// the one-load fast path in `probe_emit`. Returns `Ok(slice)` on hit or
    /// `Err(vacancy_index)` on miss.
    #[inline(always)]
    pub fn get_or_vacancy_promote(&mut self, key: u128, hash: u64) -> Result<&[u32], usize> {
        let home = (hash as usize) & self.mask;
        let mut idx = home;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`.
            let e = unsafe { *self.slots.get_unchecked(idx) };
            if e.key == key {
                if idx != home {
                    // Linear probing keeps every key findable across a swap along
                    // the contiguous occupied run from `home` to `idx`.
                    let prev_home = unsafe { *self.slots.get_unchecked(home) };
                    unsafe {
                        *self.slots.get_unchecked_mut(home) = e;
                        *self.slots.get_unchecked_mut(idx) = prev_home;
                    }
                    idx = home;
                }
                let slot = unsafe { self.slots.get_unchecked(idx) };
                let len = slot.len as usize;
                return Ok(if len <= MAX_INLINE_IDS {
                    unsafe { slot.v.get_unchecked(..len) }
                } else {
                    let o = slot.v[0] as usize;
                    unsafe { self.spill.get_unchecked(o..o + len) }
                });
            }
            if e.key == 0 {
                return Err(idx);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Insert a short key (`1..=15` bytes) at the vacancy returned by
    /// [`Self::get_or_vacancy_promote`], growing (or clearing at `max_cap`) when
    /// load factor exceeds 50%.
    #[inline]
    pub fn insert_short_at(&mut self, key: u128, hash: u64, vacancy: usize, ids: &[u32]) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow_or_clear();
            self.insert_short_fresh(key, hash, ids);
            return;
        }
        let entry = self.build_slot(key, ids);
        // SAFETY: `vacancy < self.slots.len()`.
        unsafe { *self.slots.get_unchecked_mut(vacancy) = entry };
        self.len += 1;
    }

    fn insert_short_fresh(&mut self, key: u128, hash: u64, ids: &[u32]) {
        let entry = self.build_slot(key, ids);
        let mut idx = (hash as usize) & self.mask;
        loop {
            let e = &mut self.slots[idx];
            if e.key == 0 {
                *e = entry;
                self.len += 1;
                return;
            }
            if e.key == key {
                *e = entry;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn build_slot(&mut self, key: u128, ids: &[u32]) -> WordCacheSlot {
        let len = ids.len();
        if len <= MAX_INLINE_IDS {
            let mut v = [0u32; MAX_INLINE_IDS];
            for (dst, &id) in v.iter_mut().zip(ids.iter()) {
                *dst = id;
            }
            WordCacheSlot {
                key,
                len: len as u32,
                v,
            }
        } else {
            let offset = self.spill.len() as u32;
            self.spill.extend_from_slice(ids);
            WordCacheSlot {
                key,
                len: len as u32,
                v: [offset, 0, 0],
            }
        }
    }

    fn grow_or_clear(&mut self) {
        let cap = self.slots.len();
        if cap >= self.max_cap {
            self.slots.fill(WordCacheSlot::empty());
            self.spill.clear();
            self.len = 0;
            self.seeded = false;
            return;
        }
        let new_cap = (cap * 2).min(self.max_cap);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![WordCacheSlot::empty(); new_cap].into_boxed_slice();
        for &e in self.slots.iter() {
            if e.key != 0 {
                let mut idx = (hash_key(e.key) as usize) & new_mask;
                while new_slots[idx].key != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = e;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    /// General lookup for `unigram` / `wordpiece` callers (and `BPE::tokenize`).
    #[inline]
    pub fn lookup(&self, word: &[u8]) -> Lookup<'_> {
        if let Some(key) = pack_key(word) {
            let hash = hash_key(key);
            let mut idx = (hash as usize) & self.mask;
            loop {
                // SAFETY: `idx <= self.mask < self.slots.len()`.
                let e = unsafe { self.slots.get_unchecked(idx) };
                if e.key == key {
                    let len = e.len as usize;
                    let ids = if len <= MAX_INLINE_IDS {
                        &e.v[..len]
                    } else {
                        let o = e.v[0] as usize;
                        &self.spill[o..o + len]
                    };
                    return Lookup::Hit(ids);
                }
                if e.key == 0 {
                    return Lookup::Miss(InsertPlacement::Short {
                        index: idx,
                        key,
                        hash,
                    });
                }
                idx = (idx + 1) & self.mask;
            }
        } else if !word.is_empty() {
            let hash = hash_long(word);
            if let Some(ids) = self.long.get(word, hash) {
                return Lookup::Hit(ids);
            }
            Lookup::Miss(InsertPlacement::Long {
                bytes: word.into(),
                hash,
            })
        } else {
            Lookup::Miss(InsertPlacement::Empty)
        }
    }

    /// Insert a `(word, ids)` pair from a [`Lookup::Miss`].
    pub fn insert(&mut self, placement: InsertPlacement, ids: impl ExactSizeIterator<Item = u32>) {
        match placement {
            InsertPlacement::Short { index, key, hash } => {
                let len = ids.len();
                if len <= MAX_INLINE_IDS {
                    let mut buf = [0u32; MAX_INLINE_IDS];
                    for (dst, id) in buf.iter_mut().zip(ids) {
                        *dst = id;
                    }
                    self.insert_short_at(key, hash, index, &buf[..len]);
                } else {
                    let buf: Vec<u32> = ids.collect();
                    self.insert_short_at(key, hash, index, &buf);
                }
            }
            InsertPlacement::Long { bytes, hash } => {
                let buf: Vec<u32> = ids.collect();
                self.long.insert(&bytes, hash, &buf);
            }
            InsertPlacement::Empty => {}
        }
    }
}

pub enum InsertPlacement {
    Short { index: usize, key: u128, hash: u64 },
    Long { bytes: Box<[u8]>, hash: u64 },
    Empty,
}

pub enum Lookup<'a> {
    Hit(&'a [u32]),
    Miss(InsertPlacement),
}

#[cfg(test)]
impl<'a> Lookup<'a> {
    pub fn hit(self) -> Option<&'a [u32]> {
        match self {
            Lookup::Hit(ids) => Some(ids),
            Lookup::Miss(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(cache: &mut WordCache, word: &[u8], ids: &[u32]) {
        if let Lookup::Miss(at) = cache.lookup(word) {
            cache.insert(at, ids.iter().copied());
        }
    }

    #[test]
    fn every_key_and_slot_shape_round_trips() {
        let mut cache = WordCache::new(1 << 8);
        let cases: [(&[u8], Vec<u32>); 5] = [
            (b"short", vec![1, 2]),
            (b"exact-15-bytes!", vec![7, 8, 9]),
            (b"short-spilled", (0..10).collect()),
            (b"a-word-past-fifteen-bytes", vec![3]),
            (b"another-word-past-fifteen-bytes", (10..30).collect()),
        ];
        for (word, ids) in &cases {
            store(&mut cache, word, ids);
        }
        for (word, ids) in &cases {
            match cache.lookup(word) {
                Lookup::Hit(got) => assert_eq!(got, &ids[..], "{word:?}"),
                Lookup::Miss(_) => panic!("missing {word:?}"),
            }
        }
    }

    #[test]
    fn pack_key_at_matches_pack_key() {
        let buf = b"hello world tokenization 1234567890!";
        for start in 0..buf.len() {
            for len in 1..=MAX_INLINE_KEY_BYTES {
                if start + len <= buf.len() {
                    assert_eq!(
                        pack_key_at(buf, start, len),
                        pack_key(&buf[start..start + len]).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn a_very_long_word_round_trips() {
        let mut cache = WordCache::new(1 << 8);
        let word = vec![b'q'; 8192];
        let ids: Vec<u32> = (0..2000).collect();
        store(&mut cache, &word, &ids);
        match cache.lookup(&word) {
            Lookup::Hit(got) => assert_eq!(got, &ids[..]),
            Lookup::Miss(_) => panic!("missing long word"),
        }
    }

    #[test]
    fn cache_grows_beyond_initial_capacity() {
        let mut cache = WordCache::new(16);
        for i in 0..500u32 {
            let w = format!("w{i}");
            store(&mut cache, w.as_bytes(), &[i]);
        }
        for i in 0..500u32 {
            let w = format!("w{i}");
            match cache.lookup(w.as_bytes()) {
                Lookup::Hit(got) => assert_eq!(got, &[i]),
                Lookup::Miss(_) => panic!("missing w{i}"),
            }
        }
    }

    #[test]
    fn promote_on_hit_moves_displaced_entry_to_home() {
        let mut cache = WordCache::new(16);
        // Find two distinct keys with the same home slot
        let mut first = None;
        let mut second = None;
        let mut target_home = 0;
        for i in 0..1000u32 {
            let w = format!("k{i}");
            let k = pack_key(w.as_bytes()).unwrap();
            let h = hash_key(k);
            let home = (h as usize) & cache.mask;
            if first.is_none() {
                first = Some((k, h));
                target_home = home;
            } else if home == target_home {
                second = Some((k, h));
                break;
            }
        }
        let (k1, h1) = first.unwrap();
        let (k2, h2) = second.unwrap();
        let v1 = cache.get_or_vacancy_promote(k1, h1).unwrap_err();
        cache.insert_short_at(k1, h1, v1, &[11]);
        let v2 = cache.get_or_vacancy_promote(k2, h2).unwrap_err();
        assert_ne!(v2, target_home);
        cache.insert_short_at(k2, h2, v2, &[22]);
        // Querying k2 promotes it to home slot, while k1 remains findable
        assert_eq!(cache.get_or_vacancy_promote(k2, h2).unwrap(), &[22]);
        assert_eq!(cache.slots[target_home].key, k2);
        assert_eq!(cache.get_or_vacancy_promote(k1, h1).unwrap(), &[11]);
    }
}
