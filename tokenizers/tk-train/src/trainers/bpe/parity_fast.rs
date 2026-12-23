//! The merge loop of [`ParityBpeTrainer`](super::ParityBpeTrainer) on a fixed-coordinate corpus, the layout of
//! the compact trainer (`fast.rs`), with counts per column: one column per language and one for their sum.
//!
//! The distinct words of all languages form one flat slot array, each word with its count per language. Slots never
//! move: a live token keeps its ID in its first and last slot and its length (in symbols) in `ln`. Each pair keeps
//! the slots where it was born and an occurrence is checked against the corpus when used, so only the pairs next to
//! a merge change. Pairs are spread over shards by hash: a merge's count changes go to their shard as (pair, word,
//! sign), and each shard turns them into column counts, all shards in parallel for large merges. Each shard keeps
//! one queue per column holding upper bounds, repaired on pop. Ties go to the pair with the larger names, as in the
//! reference (`max(stats, key=lambda x: (stats[x][col], x))`).
use super::Pair;
use ahash::AHashMap;
use compact_str::CompactString;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use tk_encode::Result;

/// A fast hasher for the pair keys and words (FxHash).
#[derive(Default)]
struct Fx(u64);
const K: u64 = 0x517c_c1b7_2722_0a95;
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        let mut c = b.chunks_exact(8);
        for x in &mut c {
            self.write_u64(u64::from_le_bytes(x.try_into().unwrap()));
        }
        let r = c.remainder();
        if !r.is_empty() {
            let mut t = [0u8; 8];
            t[..r.len()].copy_from_slice(r);
            self.write_u64(u64::from_le_bytes(t) ^ ((r.len() as u64) << 59));
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64)
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(K);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64)
    }
}
type FxMap<A, B> = HashMap<A, B, BuildHasherDefault<Fx>>;

const SEP: u32 = u32::MAX; // between words
const DEAD: u32 = u32::MAX - 1; // inner slot of a merged token
const HI: u32 = 1 << 31; // in `ln`: marks a token's last slot (when it is not also its first)
const NEG: u32 = 1 << 31; // in a count change: the word offset of a removed pair
/// Shards of pairs, and of words while building the corpus.
const NSH: usize = 64;
/// Merges with at least this many occurrences run over the corpus in parallel.
const PAR_MERGE: usize = 20_000;
/// Merges with at least this many count changes have them applied by all shards in parallel.
const PAR_APPLY: usize = 2048;
/// Word records are read this many count changes ahead.
const PREFETCH: usize = 16;

#[inline]
fn key(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}
#[inline]
fn unkey(k: u64) -> Pair {
    ((k >> 32) as u32, k as u32)
}
#[inline]
fn sh(k: u64) -> usize {
    (k.wrapping_mul(K) >> 58) as usize
}

/// A word's record in `wd`: (total count, [language << 48 | count]).
#[inline]
fn rec(wd: &[u64], o: usize) -> (i64, &[u64]) {
    let h = wd[o];
    ((h & ((1 << 56) - 1)) as i64, &wd[o + 1..o + 1 + (h >> 56) as usize])
}
#[inline]
fn lang(x: u64) -> (usize, i64) {
    ((x >> 48) as usize, (x & ((1 << 48) - 1)) as i64)
}

/// A queue entry: an upper bound on the pair's count.
#[derive(Clone, Copy)]
struct E {
    c: u64,
    p: u64,
}

/// `x` before `y`: higher count, then larger names (UTF-8 byte order is `str` order).
#[inline]
fn before(x: &E, y: &E, names: &[CompactString]) -> bool {
    x.c.cmp(&y.c)
        .then_with(|| {
            if x.p == y.p {
                return Ordering::Equal;
            }
            let ((a, b), (c, d)) = (unkey(x.p), unkey(y.p));
            names[a as usize]
                .as_bytes()
                .cmp(names[c as usize].as_bytes())
                .then_with(|| names[b as usize].as_bytes().cmp(names[d as usize].as_bytes()))
        })
        .is_gt()
}

/// A binary max-heap ordered by [`before`] (the names are passed in, they grow between merges).
#[derive(Default)]
struct Heap(Vec<E>);
impl Heap {
    fn push(&mut self, e: E, names: &[CompactString]) {
        let h = &mut self.0;
        h.push(e);
        let mut i = h.len() - 1;
        while i > 0 {
            let p = (i - 1) / 2;
            if !before(&h[i], &h[p], names) {
                break;
            }
            h.swap(i, p);
            i = p;
        }
    }
    fn sift_down(&mut self, mut i: usize, names: &[CompactString]) {
        let h = &mut self.0;
        loop {
            let (l, r) = (2 * i + 1, 2 * i + 2);
            let mut m = i;
            if l < h.len() && before(&h[l], &h[m], names) {
                m = l;
            }
            if r < h.len() && before(&h[r], &h[m], names) {
                m = r;
            }
            if m == i {
                return;
            }
            h.swap(i, m);
            i = m;
        }
    }
    fn pop(&mut self, names: &[CompactString]) -> Option<E> {
        let n = self.0.len();
        if n == 0 {
            return None;
        }
        self.0.swap(0, n - 1);
        let e = self.0.pop();
        self.sift_down(0, names);
        e
    }
    fn from_vec(v: Vec<E>, names: &[CompactString]) -> Self {
        let mut h = Heap(v);
        for i in (0..h.0.len() / 2).rev() {
            h.sift_down(i, names);
        }
        h
    }
}

/// Per shard and pair: count changes (pair, word offset | NEG) and births (pair, slot).
type Out = Vec<(Vec<(u64, u32)>, Vec<(u64, u32)>)>;
fn new_out() -> Out {
    (0..NSH).map(|_| (Vec::new(), Vec::new())).collect()
}

/// A shard's pairs: one slot per pair, with its counts for all columns side by side and its occurrences, and per
/// column a queue of upper bounds and the number of pairs with a positive count.
struct Shard {
    idx: FxMap<u64, u32>,
    cnt: Vec<i64>,
    occ: Vec<Vec<u32>>,
    free: Vec<u32>,
    ncol: usize,
    /// keep a pair's occurrences when its count drops to zero (with `max_token_length`)
    keep: bool,
    h: Vec<Heap>,
    ok: Vec<bool>,
    live: Vec<usize>,
    b: Vec<(u64, u32)>,
    d: Vec<i64>,
    t: Vec<usize>,
}

impl Shard {
    fn new(ncol: usize, keep: bool) -> Self {
        Shard {
            idx: FxMap::default(),
            cnt: Vec::new(),
            occ: Vec::new(),
            free: Vec::new(),
            ncol,
            keep,
            h: (0..ncol).map(|_| Heap::default()).collect(),
            ok: vec![false; ncol],
            live: vec![0; ncol],
            b: Vec::new(),
            d: vec![0; ncol],
            t: Vec::new(),
        }
    }
    #[inline]
    fn slot(&mut self, k: u64) -> usize {
        let (cnt, occ, free, ncol) = (&mut self.cnt, &mut self.occ, &mut self.free, self.ncol);
        *self.idx.entry(k).or_insert_with(|| match free.pop() {
            Some(s) => s,
            None => {
                occ.push(Vec::new());
                cnt.resize(cnt.len() + ncol, 0);
                (occ.len() - 1) as u32
            }
        }) as usize
    }
    #[inline]
    fn count(&self, k: u64, c: usize) -> i64 {
        self.idx.get(&k).map_or(0, |&s| self.cnt[s as usize * self.ncol + c])
    }
    fn release(&mut self, k: u64) {
        if let Some(s) = self.idx.remove(&k) {
            let s = s as usize;
            for c in 0..self.ncol {
                let v = &mut self.cnt[s * self.ncol + c];
                if *v > 0 {
                    self.live[c] -= 1;
                    self.ok[c] = false;
                    *v = 0;
                }
            }
            self.occ[s] = Vec::new();
            self.free.push(s as u32);
        }
    }
    fn take_occ(&mut self, k: u64) -> Vec<u32> {
        match self.idx.get(&k) {
            Some(&s) => std::mem::take(&mut self.occ[s as usize]),
            None => Vec::new(),
        }
    }
    /// Count change `d != 0` for column `c` of the pair at slot `s`; pairs that grew are queued.
    #[inline]
    fn upd(&mut self, s: usize, k: u64, c: usize, d: i64, names: &[CompactString]) {
        self.ok[c] = false;
        let v = &mut self.cnt[s * self.ncol + c];
        let ov = *v;
        let nv = ov + d;
        *v = nv;
        if ov <= 0 && nv > 0 {
            self.live[c] += 1;
        } else if ov > 0 && nv <= 0 {
            self.live[c] -= 1;
        }
        if nv > 0 && d > 0 {
            self.h[c].push(E { c: nv as u64, p: k }, names);
        }
    }
    /// Rebuild the queues that hold far more stale entries than live pairs.
    fn compact(&mut self, names: &[CompactString]) {
        for c in 0..self.ncol {
            if self.h[c].0.len() > 4 * self.live[c] + 4096 {
                let (cnt, ncol) = (&self.cnt, self.ncol);
                let v = self
                    .idx
                    .iter()
                    .filter_map(|(&k, &s)| {
                        let v = cnt[s as usize * ncol + c];
                        (v > 0).then_some(E { c: v as u64, p: k })
                    })
                    .collect();
                self.h[c] = Heap::from_vec(v, names);
            }
        }
    }
    /// Repair stale entries of column `c` until the top holds its exact count; false when empty.
    fn top(&mut self, c: usize, names: &[CompactString]) -> bool {
        if self.ok[c] {
            return !self.h[c].0.is_empty();
        }
        self.ok[c] = true;
        while let Some(&e) = self.h[c].0.first() {
            let cur = self.count(e.p, c);
            if cur == e.c as i64 {
                return true;
            }
            self.h[c].pop(names);
            if cur > 0 {
                self.h[c].push(E { c: cur as u64, p: e.p }, names);
            }
        }
        false
    }
    /// Take in this shard's part of the merge outputs.
    fn apply(&mut self, s: usize, outs: &[Out], wd: &[u64], names: &[CompactString]) {
        let mut b = std::mem::take(&mut self.b);
        for o in outs {
            b.extend_from_slice(&o[s].0);
            for &(k, at) in &o[s].1 {
                let x = self.slot(k);
                self.occ[x].push(at);
            }
        }
        self.take(&mut b, wd, names);
        // keep the buffer for the next merge, unless a big merge left it far larger than merges need
        if b.capacity() > 1 << 16 {
            b = Vec::new();
        }
        self.b = b;
    }
    /// Count changes (pair, word offset | NEG), in any order, turned into column counts.
    fn take(&mut self, b: &mut Vec<(u64, u32)>, wd: &[u64], names: &[CompactString]) {
        if b.is_empty() {
            return;
        }
        let gcol = self.ncol - 1;
        b.sort_unstable_by_key(|x| x.0);
        let mut i = 0;
        while i < b.len() {
            let k = b[i].0;
            while i < b.len() && b[i].0 == k {
                let x = b[i].1;
                let sg = if x & NEG != 0 { -1 } else { 1 };
                let (tot, ls) = rec(wd, (x & !NEG) as usize);
                if self.d[gcol] == 0 {
                    self.t.push(gcol);
                }
                self.d[gcol] += sg * tot;
                for &x in ls {
                    let (c, n) = lang(x);
                    if self.d[c] == 0 {
                        self.t.push(c);
                    }
                    self.d[c] += sg * n;
                }
                i += 1;
                // the word records are read in random order: ask for one a few changes ahead
                if i + PREFETCH < b.len() {
                    prefetch(&wd[(b[i + PREFETCH].1 & !NEG) as usize]);
                }
            }
            let s = self.slot(k);
            let mut gone = false;
            for j in 0..self.t.len() {
                let c = self.t[j];
                let d = std::mem::replace(&mut self.d[c], 0);
                if d != 0 {
                    self.upd(s, k, c, d, names);
                    // no live occurrence left: free the pair (births come before counts, so none is lost)
                    if d < 0 && c == gcol && !self.keep && self.cnt[s * self.ncol + c] <= 0 {
                        gone = true;
                    }
                }
            }
            self.t.clear();
            if gone {
                self.release(k);
            }
        }
        b.clear();
        self.compact(names);
    }
}

/// Start loading the cache line of `x` (no effect on results).
#[inline(always)]
fn prefetch<T>(x: &T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(x as *const T as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x;
}

/// The distinct words of all languages, with at least 2 symbols, as a flat slot array: per slot the token, its
/// length and the offset of its word's record in `wd`. `cuts` splits it at word ends, a few chunks per thread.
struct Corpus {
    tok: Vec<u32>,
    ln: Vec<u32>,
    wo: Vec<u32>,
    wd: Vec<u64>,
    cuts: Vec<usize>,
}

type Word = (Vec<u32>, Vec<(u16, u64)>, u64);

/// Character -> symbol ID tables (`u32::MAX`: none). `bare` holds the alphabet; with a `continuing_subword_prefix`
/// or `end_of_word_suffix`, `mid`, `last` and `solo` hold the symbols of a character inside a word, at its end
/// after the first character, and as a whole one-character word (a first, non-last character is `bare`).
pub(super) struct Sym {
    pub(super) bare: Vec<u32>,
    pub(super) mid: Vec<u32>,
    pub(super) last: Vec<u32>,
    pub(super) solo: Vec<u32>,
}

#[inline]
fn look(t: &[u32], c: char) -> Option<u32> {
    t.get(c as usize).copied().filter(|&i| i != u32::MAX)
}

/// A word as symbols, as the reference loop splits it: in training, characters outside the alphabet are left
/// out; in dev words, any character without a symbol drops the whole word (`None`).
fn symbols(w: &str, sym: &Sym, dev: bool) -> Option<Vec<u32>> {
    if sym.mid.is_empty() {
        return if dev {
            w.chars().map(|c| look(&sym.bare, c)).collect()
        } else {
            Some(w.chars().filter_map(|c| look(&sym.bare, c)).collect())
        };
    }
    let mut v = Vec::with_capacity(w.len());
    let mut it = w.chars().peekable();
    let mut first = true;
    while let Some(c) = it.next() {
        let last = it.peek().is_none();
        let t = match (first, last) {
            (true, false) => &sym.bare,
            (true, true) => &sym.solo,
            (false, true) => &sym.last,
            (false, false) => &sym.mid,
        };
        first = false;
        match look(t, c) {
            Some(i) => v.push(i),
            None if dev || look(&sym.bare, c).is_some() => return None,
            None => {}
        }
    }
    Some(v)
}

/// Builds the corpus of `langs` (word counts per language), split into symbols by `sym` (`dev`: as dev words).
/// Also returns each language's length in symbols, over all its words.
fn build(langs: &[AHashMap<CompactString, u64>], sym: &Sym, dev: bool) -> Result<(Corpus, Vec<i64>)> {
    let nl = langs.len();
    // words spread over shards by hash, per piece of a language's words
    let lists: Vec<Vec<(&str, u64)>> = langs
        .iter()
        .map(|m| m.iter().map(|(w, &n)| (w.as_str(), n)).collect())
        .collect();
    let pieces: Vec<(u16, &[(&str, u64)])> = lists
        .iter()
        .enumerate()
        .flat_map(|(l, v)| v.chunks(1 << 16).map(move |c| (l as u16, c)))
        .collect();
    let parsed: Vec<Vec<Vec<(&str, u64)>>> = pieces
        .par_iter()
        .map(|&(_, ws)| {
            let mut v: Vec<Vec<(&str, u64)>> = vec![Vec::new(); NSH];
            for &(w, n) in ws {
                let mut h = Fx::default();
                h.write(w.as_bytes());
                v[sh(h.finish())].push((w, n));
            }
            v
        })
        .collect();
    // each shard: its distinct words as symbols, with counts per language (languages ascending)
    let res: Vec<Result<(Vec<Word>, Vec<i64>)>> = (0..NSH)
        .into_par_iter()
        .map(|s| {
            let mut idx: FxMap<&str, u32> = FxMap::default();
            let mut ws: Vec<(&str, Vec<(u16, u64)>, u64)> = Vec::new();
            for (pi, v) in parsed.iter().enumerate() {
                let l = pieces[pi].0;
                for &(w, n) in &v[s] {
                    let i = *idx.entry(w).or_insert_with(|| {
                        ws.push((w, vec![], 0));
                        ws.len() as u32 - 1
                    }) as usize;
                    let e = &mut ws[i];
                    match e.1.last_mut() {
                        Some(x) if x.0 == l => x.1 += n,
                        _ => e.1.push((l, n)),
                    }
                    e.2 += n;
                }
            }
            let mut len = vec![0i64; nl];
            let mut out = Vec::new();
            for (w, ls, t) in ws {
                let Some(v) = symbols(w, sym, dev) else {
                    if dev {
                        continue;
                    }
                    return Err("parity-aware BPE: a character is missing from the alphabet".into());
                };
                if t >= 1 << 48 {
                    return Err("parity-aware BPE: a word count is above 2^48".into());
                }
                for &(l, n) in &ls {
                    len[l as usize] += v.len() as i64 * n as i64;
                }
                if v.len() >= 2 {
                    out.push((v, ls, t));
                }
            }
            Ok((out, len))
        })
        .collect();
    drop(parsed);
    let mut lengths = vec![0i64; nl];
    let mut words: Vec<Word> = Vec::new();
    for r in res {
        let (w, l) = r?;
        for i in 0..nl {
            lengths[i] += l[i];
        }
        words.extend(w);
    }
    drop(lists);
    words.par_sort_by_key(|w| std::cmp::Reverse(w.2));
    // layout, in parallel by groups of words, each writing its own part
    let g = (words.len() / 256).max(1);
    let sizes: Vec<(usize, usize)> = words
        .par_chunks(g)
        .map(|ws| ws.iter().fold((0, 0), |a, w| (a.0 + w.0.len() + 1, a.1 + 1 + w.1.len())))
        .collect();
    let slots = 1 + sizes.iter().map(|x| x.0).sum::<usize>();
    let nwd = sizes.iter().map(|x| x.1).sum::<usize>();
    if slots >= DEAD as usize || nwd >= NEG as usize {
        return Err("parity-aware BPE: the corpus is too large for 32-bit positions".into());
    }
    let mut c = Corpus {
        tok: vec![0; slots],
        ln: vec![0; slots],
        wo: vec![0; slots],
        wd: vec![0; nwd],
        cuts: vec![],
    };
    c.tok[0] = SEP;
    c.wo[0] = u32::MAX;
    {
        let mut jobs = Vec::new();
        let (mut t, mut l, mut o, mut d) = (&mut c.tok[1..], &mut c.ln[1..], &mut c.wo[1..], &mut c.wd[..]);
        let mut base = 0usize;
        for (k, ws) in words.chunks(g).enumerate() {
            let (n, m) = sizes[k];
            let (t1, t2) = std::mem::take(&mut t).split_at_mut(n);
            let (l1, l2) = std::mem::take(&mut l).split_at_mut(n);
            let (o1, o2) = std::mem::take(&mut o).split_at_mut(n);
            let (d1, d2) = std::mem::take(&mut d).split_at_mut(m);
            jobs.push((ws, t1, l1, o1, d1, base));
            t = t2;
            l = l2;
            o = o2;
            d = d2;
            base += m;
        }
        jobs.into_par_iter().for_each(|(ws, tok, ln, wo, wd, base)| {
            let (mut p, mut q) = (0, 0);
            for (s, ls, t) in ws {
                let off = (base + q) as u32;
                for &x in s {
                    tok[p] = x;
                    ln[p] = 1;
                    wo[p] = off;
                    p += 1;
                }
                tok[p] = SEP;
                ln[p] = 0;
                wo[p] = u32::MAX;
                p += 1;
                wd[q] = ((ls.len() as u64) << 56) | *t;
                q += 1;
                for &(l, n) in ls {
                    wd[q] = ((l as u64) << 48) | n;
                    q += 1;
                }
            }
        });
    }
    drop(words);
    // chunks cut at separators, a few per thread
    let parts = rayon::current_num_threads().max(1) * 4;
    let n = c.tok.len();
    c.cuts.push(0);
    for k in 1..parts {
        let mut x = (n * k / parts).max(c.cuts[c.cuts.len() - 1] + 1);
        while x < n && c.tok[x] != SEP {
            x += 1;
        }
        if x < n {
            c.cuts.push(x);
        }
    }
    c.cuts.push(n);
    Ok((c, lengths))
}

/// Merges `(a, b) -> id` at the slots `occ` (first slots of the left token) where it is still there. `tok` / `ln`
/// are the slots from `base` on. `out(pair, sign, slot)` gets the pair count changes, `hit(slot)` each merge made.
/// A new pair is only born when its two tokens are shorter than `maxl` symbols together (`max_token_length`).
#[inline]
fn merge(
    tok: &mut [u32],
    ln: &mut [u32],
    base: usize,
    occ: &[u32],
    (a, b, id): (u32, u32, u32),
    maxl: u32,
    out: &mut impl FnMut(u64, i64, u32),
    hit: &mut impl FnMut(u32),
) {
    let n = tok.len();
    for &p0 in occ {
        let p = p0 as usize - base;
        if tok[p] != a || ln[p] & HI != 0 {
            continue;
        }
        let q = p + ln[p] as usize;
        if q >= n || tok[q] != b || ln[q] & HI != 0 {
            continue;
        }
        let e = q + ln[q] as usize - 1;
        let at = |x: usize| (base + x) as u32;
        hit(at(p));
        out(key(a, b), -1, at(p));
        let len = ln[p] + ln[q];
        let l = tok[p - 1];
        if l != SEP {
            let ll = ln[p - 1] & !HI;
            let pl = p - ll as usize;
            out(key(l, a), -1, at(pl));
            if ll + len < maxl {
                out(key(l, id), 1, at(pl));
            }
        }
        let r = if e + 1 < n { tok[e + 1] } else { SEP };
        if r != SEP {
            out(key(b, r), -1, at(q));
            if len + ln[e + 1] < maxl {
                out(key(id, r), 1, at(p));
            }
        }
        tok[q - 1] = DEAD;
        tok[q] = DEAD;
        tok[p] = id;
        tok[e] = id;
        ln[p] = len;
        ln[e] = len | HI;
    }
}

type Chunk<'a> = (usize, &'a mut [u32], &'a mut [u32]);
fn chunks<'a>(tok: &'a mut [u32], ln: &'a mut [u32], cuts: &[usize]) -> Vec<Chunk<'a>> {
    let mut v = Vec::with_capacity(cuts.len());
    let (mut rt, mut rl) = (tok, ln);
    for k in 0..cuts.len() - 1 {
        let (ht, tt) = std::mem::take(&mut rt).split_at_mut(cuts[k + 1] - cuts[k]);
        let (hl, tl) = std::mem::take(&mut rl).split_at_mut(cuts[k + 1] - cuts[k]);
        v.push((cuts[k], ht, hl));
        rt = tt;
        rl = tl;
    }
    v
}

/// Runs `run(tok, ln, base, occ)` over the corpus: on its own for a small merge (or `a == b`, whose overlapping
/// occurrences must go left to right), else over the chunks in parallel. Returns the results in corpus order.
fn over<R: Send>(
    tok: &mut [u32],
    ln: &mut [u32],
    cuts: &[usize],
    occ: &mut [u32],
    same: bool,
    run: impl Fn(&mut [u32], &mut [u32], usize, &[u32]) -> R + Sync,
) -> Vec<R> {
    if same || occ.len() < PAR_MERGE {
        if same {
            occ.sort_unstable();
        }
        return vec![run(tok, ln, 0, occ)];
    }
    occ.par_sort_unstable();
    let occ = &*occ;
    chunks(tok, ln, cuts)
        .into_par_iter()
        .map(|(base, t, l)| {
            let end = base + t.len();
            let from = occ.partition_point(|&p| (p as usize) < base);
            let to = occ.partition_point(|&p| (p as usize) < end);
            run(t, l, base, &occ[from..to])
        })
        .collect()
}

/// Per language, the sum of the counts of the words at `hits` (the length each language lost).
fn reduction(c: &Corpus, hits: &[u32], nl: usize) -> Vec<i64> {
    let mut r = vec![0i64; nl];
    for &at in hits {
        for &x in rec(&c.wd, c.wo[at as usize] as usize).1 {
            let (l, n) = lang(x);
            r[l] += n;
        }
    }
    r
}

/// The parity-aware merge state: the training corpus with its pairs, and the dev corpus when the dev lengths
/// drive the language choice.
pub(super) struct Engine {
    tr: Corpus,
    shards: Vec<Shard>,
    dev: Option<(Corpus, FxMap<u64, Vec<u32>>)>,
    nl: usize,
    /// `max_token_length` (`u32::MAX`: none)
    maxl: u32,
}

impl Engine {
    /// Builds the training corpus from `train` and, if `dev` is not empty, the dev corpus. `sym` maps characters
    /// to symbol IDs, `names` holds the symbol names, `maxl` is `max_token_length` (`u32::MAX`: none). Returns
    /// the engine and the training and dev lengths per language.
    pub(super) fn new(
        train: &[AHashMap<CompactString, u64>],
        dev: &[AHashMap<CompactString, u64>],
        sym: &Sym,
        names: &[CompactString],
        maxl: u32,
    ) -> Result<(Self, Vec<i64>, Vec<i64>)> {
        let nl = train.len();
        if nl >= 1 << 8 {
            return Err("parity-aware BPE supports at most 255 languages".into());
        }
        let gcol = nl;
        let ncol = nl + 1;
        let (tr, train_len) = build(train, sym, false)?;
        // the initial pairs: births and counts per chunk and shard, then each shard takes its own
        type Births = (Vec<FxMap<u64, Vec<u32>>>, Vec<FxMap<(u64, u32), i64>>);
        let births: Vec<Births> = tr
            .cuts
            .par_windows(2)
            .map(|w| {
                let mut v: Vec<FxMap<u64, Vec<u32>>> = vec![FxMap::default(); NSH];
                let mut m: Vec<FxMap<(u64, u32), i64>> = vec![FxMap::default(); NSH];
                for p in w[0].max(1)..w[1].min(tr.tok.len() - 1) {
                    if tr.tok[p] != SEP && tr.tok[p + 1] != SEP {
                        let k = key(tr.tok[p], tr.tok[p + 1]);
                        let s = sh(k);
                        v[s].entry(k).or_default().push(p as u32);
                        let (t, ls) = rec(&tr.wd, tr.wo[p] as usize);
                        *m[s].entry((k, gcol as u32)).or_insert(0) += t;
                        for &x in ls {
                            let (l, n) = lang(x);
                            *m[s].entry((k, l as u32)).or_insert(0) += n;
                        }
                    }
                }
                (v, m)
            })
            .collect();
        let shards: Vec<Shard> = (0..NSH)
            .into_par_iter()
            .map(|s| {
                let mut sd = Shard::new(ncol, maxl != u32::MAX);
                let mut m: FxMap<(u64, u32), i64> = FxMap::default();
                for (v, cm) in &births {
                    for (&k, ps) in &v[s] {
                        let x = sd.slot(k);
                        sd.occ[x].extend_from_slice(ps);
                    }
                    for (&k, &c) in &cm[s] {
                        *m.entry(k).or_insert(0) += c;
                    }
                }
                for ((k, c), d) in m {
                    let x = sd.slot(k);
                    sd.upd(x, k, c as usize, d, names);
                }
                sd
            })
            .collect();
        drop(births);
        let (dev, dev_len) = if dev.is_empty() {
            (None, vec![0; nl])
        } else {
            let (dv, dev_len) = build(dev, sym, true)?;
            let mut docc: FxMap<u64, Vec<u32>> = FxMap::default();
            for p in 1..dv.tok.len().saturating_sub(1) {
                if dv.tok[p] != SEP && dv.tok[p + 1] != SEP {
                    docc.entry(key(dv.tok[p], dv.tok[p + 1])).or_default().push(p as u32);
                }
            }
            (Some((dv, docc)), dev_len)
        };
        Ok((Engine { tr, shards, dev, nl, maxl }, train_len, dev_len))
    }

    /// With `max_token_length`, the reference loop merges a pair everywhere in each word where it was ever counted,
    /// including occurrences too long to be counted: every occurrence, left to right, in the words of `occ`.
    fn whole_words(&self, occ: &[u32], x: u32, y: u32) -> Vec<u32> {
        let (tok, ln) = (&self.tr.tok, &self.tr.ln);
        let mut starts: Vec<usize> = occ
            .iter()
            .map(|&p| {
                let mut s = p as usize;
                while tok[s - 1] != SEP {
                    s -= 1;
                }
                s
            })
            .collect();
        starts.sort_unstable();
        starts.dedup();
        let mut v = Vec::new();
        for s in starts {
            let mut p = s;
            while tok[p] != SEP {
                let q = p + ln[p] as usize;
                if tok[p] == x && tok[q] == y {
                    v.push(p as u32);
                    p = q + ln[q] as usize;
                } else {
                    p = q;
                }
            }
        }
        v
    }

    /// The best pair and its count for language `lang`, or over all languages for `None`.
    pub(super) fn best(&mut self, lang: Option<usize>, names: &[CompactString]) -> Option<(Pair, u64)> {
        let c = lang.unwrap_or(self.nl);
        let mut bi: Option<usize> = None;
        for i in 0..NSH {
            if !self.shards[i].top(c, names) {
                continue;
            }
            if bi.is_none_or(|j| before(&self.shards[i].h[c].0[0], &self.shards[j].h[c].0[0], names)) {
                bi = Some(i);
            }
        }
        bi.map(|i| {
            let e = self.shards[i].h[c].0[0];
            (unkey(e.p), e.c)
        })
    }

    /// Merges `pair -> id` (whose name is already in `names`) in the training corpus and, if there is one, the dev
    /// corpus. Returns the length each language lost in the training corpus (only if `train_lengths`, else
    /// empty) and in the dev corpus (empty without one).
    pub(super) fn merge(
        &mut self,
        pair: Pair,
        id: u32,
        names: &[CompactString],
        train_lengths: bool,
    ) -> (Vec<i64>, Vec<i64>) {
        let (x, y) = pair;
        let k = key(x, y);
        let rule = (x, y, id);
        // training words: count changes go straight to their shard; for a != b every (a, b) goes, its counts are
        // dropped as a whole afterwards
        let mut occ = self.shards[sh(k)].take_occ(k);
        let maxl = self.maxl;
        if maxl != u32::MAX {
            occ = self.whole_words(&occ, x, y);
        }
        let gone = if x != y { k } else { u64::MAX };
        let wo = &self.tr.wo;
        let res = over(&mut self.tr.tok, &mut self.tr.ln, &self.tr.cuts, &mut occ, x == y, |t, l, base, o| {
            let mut out = new_out();
            let mut hits = Vec::new();
            merge(
                t,
                l,
                base,
                o,
                rule,
                maxl,
                &mut |k, sg, at| {
                    if k == gone {
                        return;
                    }
                    let w = wo[at as usize];
                    let v = &mut out[sh(k)];
                    v.0.push((k, if sg < 0 { w | NEG } else { w }));
                    if sg > 0 {
                        v.1.push((k, at));
                    }
                },
                &mut |at| {
                    if train_lengths {
                        hits.push(at)
                    }
                },
            );
            (out, hits)
        });
        drop(occ);
        let mut hits = Vec::new();
        let mut outs = Vec::with_capacity(res.len());
        for (o, h) in res {
            outs.push(o);
            hits.extend(h);
        }
        let train_red = if train_lengths { reduction(&self.tr, &hits, self.nl) } else { Vec::new() };
        if x != y || maxl != u32::MAX {
            self.shards[sh(k)].release(k);
        }
        let nev: usize = outs.iter().map(|o| o.iter().map(|x| x.0.len()).sum::<usize>()).sum();
        let wd = &self.tr.wd[..];
        if nev >= PAR_APPLY {
            self.shards
                .par_iter_mut()
                .enumerate()
                .for_each(|(s, sd)| sd.apply(s, &outs, wd, names));
        } else {
            for (s, sd) in self.shards.iter_mut().enumerate() {
                sd.apply(s, &outs, wd, names);
            }
        }
        drop(outs);
        // dev words: only the lengths matter
        let dev_red = match &mut self.dev {
            None => Vec::new(),
            Some((dv, docc)) => {
                let mut o = docc.remove(&k).unwrap_or_default();
                let res = over(&mut dv.tok, &mut dv.ln, &dv.cuts, &mut o, x == y, |t, l, base, o| {
                    let (mut ev, mut hits) = (Vec::new(), Vec::new());
                    merge(
                        t,
                        l,
                        base,
                        o,
                        rule,
                        u32::MAX,
                        &mut |k, sg, at| {
                            if sg > 0 {
                                ev.push((k, at))
                            }
                        },
                        &mut |at| hits.push(at),
                    );
                    (ev, hits)
                });
                let mut hits = Vec::new();
                for (ev, h) in res {
                    for (k, at) in ev {
                        docc.entry(k).or_default().push(at);
                    }
                    hits.extend(h);
                }
                reduction(dv, &hits, self.nl)
            }
        };
        (train_red, dev_red)
    }
}
