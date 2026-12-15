// BBT milestone 9 — qwen4 pretokenization as Metal compute kernels.
//
// A faithful port of the CPU bitcannon qwen4 path (bitcannon/src/lib.rs driver
// + models/cl100k.rs `cl100k_step` + models/family_gpt.rs decode/contractions
// + multi.rs safe-split segmentation), producing BIT-IDENTICAL spans.
//
// Decomposition (BBT-REDESIGN.md §2a):
//   - one thread per SEGMENT (a safe-split segment: the cross-block carry state
//     at the boundary is exactly reconstructible — bitcannon/src/multi.rs
//     module docs, parity-proven on CPU). Each thread builds the halo block
//     (E-128's streams + the halo E-64 ruled with seeded carries, its starts
//     word never written — skip_head), then runs the body blocks in order.
//   - patches (steal_patch, OR-ed into the previous word by the driver) go to
//     a per-block `patch` array and are OR-ed in by a second kernel after all
//     segments finish — race-free, and the same final bitmap the single-cursor
//     CPU run produces (single-cursor ORs block bi's patch into starts[bi-1]).
//   - anl retractions never cross a segment (the safe-split condition makes the
//     incoming carry None at the first body block), so they stay in-thread.
//   - emit = chunked `emit_plain`: count + last-position pass, single-thread
//     prefix (open-token carry + span base), span-write pass. Span count =
//     popcount of the starts bitmap; the bitmap's first set bit (bit 0, forced)
//     only opens — emit_plain's peel.
//
// Port notes (deltas from the Rust source, all semantics-preserving):
//   - u128 `scanthru`/`to_lead`: emulated as u64 pairs. `fill_to_last`/`adv`
//     collapse to pure u64 (their u128 high words are cast away at every call
//     site in the Rust source); the newline algebra keeps the add carry inline.
//   - bit reversal is SWAR (MSL's native reverse_bits type semantics are not
//     verified on this toolchain; SWAR is guaranteed). Same for ctz/clz/popcount.
//   - digit_cap is a parameter; the benchmarked grammar (Qwen4) uses 1.
//   - the GPU builds each block's `nx` directly with the true seed: the CPU's
//     speculative lookahead + straddle repair produces exactly that stream.

#include <metal_stdlib>
using namespace metal;

// ── u64 helpers (SWAR — guaranteed semantics on any toolchain) ──────────────

inline uint bbt_ctz64(uint64_t x) { // x != 0
    uint n = 0;
    if ((x & 0xFFFFFFFFull) == 0) { n += 32; x >>= 32; }
    if ((x & 0xFFFFull) == 0)     { n += 16; x >>= 16; }
    if ((x & 0xFFull) == 0)       { n += 8;  x >>= 8; }
    if ((x & 0xFull) == 0)        { n += 4;  x >>= 4; }
    if ((x & 0x3ull) == 0)        { n += 2;  x >>= 2; }
    if ((x & 0x1ull) == 0)        { n += 1; }
    return n;
}

inline uint bbt_clz64(uint64_t x) { // x != 0
    uint msb = 0;
    if (x >> 32) { msb += 32; x >>= 32; }
    if (x >> 16) { msb += 16; x >>= 16; }
    if (x >> 8)  { msb += 8;  x >>= 8; }
    if (x >> 4)  { msb += 4;  x >>= 4; }
    if (x >> 2)  { msb += 2;  x >>= 2; }
    if (x >> 1)  { msb += 1; }
    return 63u - msb;
}

inline uint bbt_popcount64(uint64_t x) {
    x = (x & 0x5555555555555555ull) + ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x & 0x0F0F0F0F0F0F0F0Full) + ((x >> 4) & 0x0F0F0F0F0F0F0F0Full);
    x = (x * 0x0101010101010101ull) >> 56;
    return (uint)x;
}

inline uint64_t bbt_reverse_bits64(uint64_t x) {
    x = ((x & 0x5555555555555555ull) << 1) | ((x >> 1) & 0x5555555555555555ull);
    x = ((x & 0x3333333333333333ull) << 2) | ((x >> 2) & 0x3333333333333333ull);
    x = ((x & 0x0F0F0F0F0F0F0F0Full) << 4) | ((x >> 4) & 0x0F0F0F0F0F0F0F0Full);
    x = ((x & 0x00FF00FF00FF00FFull) << 8) | ((x >> 8) & 0x00FF00FF00FF00FFull);
    x = ((x & 0x0000FFFF0000FFFFull) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFull);
    x = (x << 32) | (x >> 32);
    return x;
}

// scanthru in u64: every marker moves forward past the run of `c` it sits in
// (one add). The Rust original is u128 so a run reaching bit 63 lands at 64;
// that carry-out is kept inline in the newline algebra below.
inline uint64_t bbt_scanthru64(uint64_t m, uint64_t c) {
    return (m + c) & ~c; // wrapping u64 add
}

// fill_to_last: the span from each marker of `m` forward to the END of its run
// of `c`, landing excluded. Pure u64 (the Rust u128 high word is cast away at
// every call site).
inline uint64_t bbt_fill_to_last(uint64_t m, uint64_t c) {
    if (m == 0) return 0;
    uint64_t landed = bbt_scanthru64(m, c);
    return (landed - m) | m;
}

// adv: one char forward — shift one byte, scan through continuation bytes.
inline uint64_t bbt_adv(uint64_t m, uint64_t cont) {
    return bbt_scanthru64(m << 1, cont);
}

// later_in_run (backward): is there a marker of `m` at or after this position,
// inside the same run of `c`? fill_to_last over reversed streams, result
// reversed back (lib.rs `later_in_run`).
inline uint64_t bbt_later_in_run(uint64_t m, uint64_t c) {
    return bbt_reverse_bits64(bbt_fill_to_last(bbt_reverse_bits64(m), bbt_reverse_bits64(c)));
}

// to_lead: advance markers one char to their char's lead byte (≤3 steps; UTF-8
// chars are ≤4 bytes). The u128 window (x << 64 | prev_cont) is emulated as a
// (hi, lo) u64 pair. `patch` = the low word: markers that land before the block
// (a char straddling the head edge) ride there into the previous word.
inline void bbt_to_lead(uint64_t x, uint64_t cont, uint64_t prev_cont,
                        thread uint64_t& out_in, thread uint64_t& out_patch) {
    uint64_t c_hi = cont, c_lo = prev_cont;
    uint64_t y_hi = x, y_lo = 0;
    for (int it = 0; it < 3; it++) {
        uint64_t m_hi = y_hi & c_hi;
        uint64_t m_lo = y_lo & c_lo;
        if ((m_hi | m_lo) == 0) break;
        uint64_t n_hi = (y_hi & ~c_hi) | (m_hi >> 1);
        uint64_t n_lo = (y_lo & ~c_lo) | ((m_hi & 1) << 63) | (m_lo >> 1);
        y_hi = n_hi;
        y_lo = n_lo;
    }
    out_in = y_hi;
    out_patch = y_lo;
}

// ── the block's class streams (models/family_gpt.rs `cls_with` decode) ─────

struct Cls {
    uint64_t lead, cont, l, n, other, nl, sp, ws, apo;
};

inline Cls bbt_zero_cls() {
    Cls c;
    c.lead = 0; c.cont = 0; c.l = 0; c.n = 0; c.other = 0;
    c.nl = 0; c.sp = 0; c.ws = 0; c.apo = 0;
    return c;
}

// One block's build: tags -> filled 3-bit-code planes (scalar port of
// `build_block_scalar` + the `cls_with` decode). `seed` is the fill seed (the
// dense code of the char the block opens in); the returned seed is the code of
// the block's last lead byte, for the next block. LUT = LUT_QWEN4 (64 entries).
inline Cls bbt_build(device const uchar* tags, uint base, uint len,
                     device const uint* lut, uint seed, thread uint& out_seed) {
    uint64_t cont = 0, p0 = 0, p1 = 0, p2 = 0;
    uint cur_code = seed;
    for (uint i = 0; i < len; i++) {
        uint tag = tags[base + i];
        uint64_t bit = 1ull << i;
        if (tag == 15u) { // Atom::Cont
            cont |= bit;
        } else {
            cur_code = lut[tag];
        }
        // The code planes are set on EVERY byte with the carried code — the
        // fill: a multi-byte char sets its bits on all of its bytes, so
        // "previous char's class" is a plain << 1 (lib.rs build_block_scalar).
        p0 |= bit * (cur_code & 1);
        p1 |= bit * ((cur_code >> 1) & 1);
        p2 |= bit * ((cur_code >> 2) & 1);
    }
    out_seed = cur_code;
    uint64_t valid = (len == 64) ? ~0ull : ((1ull << len) - 1);
    uint64_t a = ~p2 & ~p1;
    Cls c;
    c.lead  = valid & ~cont;
    c.cont  = cont;
    c.l     = a & ~p0 & valid;
    c.n     = a & p0;
    c.other = p1 & ~p0 & valid;
    c.nl    = ~p2 & p1 & p0;
    c.sp    = p2 & ~p1 & ~p0;
    c.ws    = (p2 & ~p1) | (~p2 & p1 & p0);
    c.apo   = p2 & p1 & ~p0;
    return c;
}

// ── the cl100k-family rule (models/cl100k.rs `cl100k_step`) ────────────────

struct Carries {
    bool nl_run;      // previous block's newline-run carry-out
    bool dig_open;    // a digit run is open at the edge
    uint dig_since;   // chars into the current digit group
    bool prev_osf;    // previous block's last byte opened a token
    int64_t anl;      // the retractable start (-1 = None)
    uint64_t contr0;  // contraction carry: opens past the edge
    uint64_t contr1;  // contraction carry: inner past the edge
};

inline Carries bbt_default_carries() {
    Carries c;
    c.nl_run = false; c.dig_open = false; c.dig_since = 0; c.prev_osf = false;
    c.anl = -1; c.contr0 = 0; c.contr1 = 0;
    return c;
}

// Contraction literal length at byte i (2 or 3), or 0 (lib.rs `contr_len`).
inline uint bbt_contr_len(device const uchar* text, uint i, uint ntext, bool ci) {
    // Unicode case folding maps long s (U+017F) to s: "'ſ" is a 3-byte literal.
    if (i + 2 < ntext && text[i] == 0x27 && text[i + 1] == 0xC5 && text[i + 2] == 0xBF) {
        return 3;
    }
    if (i + 1 >= ntext || text[i] != 0x27 || text[i + 1] >= 0x80) return 0;
    uint c1 = ci ? (text[i + 1] | 0x20) : text[i + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (c1 == 'r' || c1 == 'v' || c1 == 'l') {
        if (i + 2 < ntext && text[i + 2] < 0x80) {
            uint c2 = ci ? (text[i + 2] | 0x20) : text[i + 2];
            bool ok = ((c1 == 'r' || c1 == 'v') && c2 == 'e') || (c1 == 'l' && c2 == 'l');
            return ok ? 3 : 0;
        }
    }
    return 0;
}

// lead_run / trail_run (lib.rs).
inline uint64_t bbt_lead_run(uint64_t x, uint64_t valid) {
    uint64_t z = ~x & valid;
    if (z == 0) return valid;
    return (z & (0ull - z)) - 1;
}

inline uint64_t bbt_trail_run(uint64_t x, uint64_t valid, uint len) {
    if ((x & (1ull << (len - 1))) == 0) return 0;
    uint64_t z = ~x & valid;
    if (z == 0) return valid;
    return valid & ~((1ull << (64 - bbt_clz64(z))) - 1);
}

// `\p{N}{1,cap}` group starts (lib.rs `digit_groups`).
inline uint64_t bbt_digit_groups(uint cap, uint64_t n, uint64_t lead, uint64_t cont,
                                 bool prev_is_digit, bool dig_run, uint dig_since) {
    uint64_t m = n & lead & ~((n << 1) | (prev_is_digit ? 1ull : 0ull));
    if (cap == 0 || cap >= 64) return m; // unbounded `\p{N}+`
    uint capu = cap;
    if (dig_run && prev_is_digit) {
        uint64_t s = lead & (0ull - lead) & n; // first lead of the block
        uint steps = (capu - dig_since % capu) % capu;
        for (uint t = 0; t < steps; t++) {
            s = bbt_adv(s, cont) & n & lead;
        }
        m |= s;
    }
    uint64_t groups = m;
    if ((n & cont) == 0) {
        // Fast path: every digit here is single-byte.
        uint64_t nk = n;
        for (uint k = 1; k < cap; k++) nk &= n << k;
        while (m != 0) {
            m = (m << cap) & nk;
            groups |= m;
        }
    } else {
        while (m != 0) {
            uint64_t e = m;
            for (uint t = 0; t < cap; t++) {
                e = bbt_adv(e, cont) & n & lead;
            }
            if (e == 0) break;
            groups |= e;
            m = e;
        }
    }
    return groups;
}

struct RuleOut {
    uint64_t st;
    uint64_t patch; // steal_patch — the driver ORs it into the previous word
};

// One rule step over one block: the full `cl100k_step` algebra, cap-generic.
// `starts` may be null (the halo block's word is never written — skip_head);
// anl retraction then has no target to hit (its incoming carry is None).
inline RuleOut bbt_rule(thread Carries& carries, device const uchar* text, uint ntext,
                        uint cap, Cls pv, Cls cur, Cls nx, uint bi, uint base, uint len,
                        uint64_t valid, bool last_blk, device uint64_t* starts) {
    uint64_t lead = cur.lead;
    uint64_t eof = last_blk ? (1ull << (len - 1)) : 0;
    uint64_t fw_lead = (cur.lead >> 1) | (nx.lead << 63);
    uint64_t lb = (fw_lead & valid) | eof; // this position is the char's last byte

    // The carried shifts this rule reads (lazy-carry form, M8): one shift pair
    // each off pv/cur/nx.
    uint64_t bk_other = (cur.other << 1) | (pv.other >> 63);
    uint64_t bk_sp    = (cur.sp << 1) | (pv.sp >> 63);
    uint64_t bk_ws    = (cur.ws << 1) | (pv.ws >> 63);
    uint64_t bk_nl    = (cur.nl << 1) | (pv.nl >> 63);
    uint64_t bk_l     = (cur.l << 1) | (pv.l >> 63);
    uint64_t fw_ws    = (cur.ws >> 1) | (nx.ws << 63);

    // ── run starts ──
    uint64_t o_start  = cur.other & lead & ~bk_other & ~bk_sp; // ` ?[^\s\p{L}\p{N}]+`
    uint64_t ws_start = cur.ws & lead & ~bk_ws;

    uint64_t steal, steal_patch;
    bbt_to_lead(cur.ws & ~cur.nl & lb & ~eof & ~fw_ws, cur.cont, pv.cont, steal, steal_patch);

    uint64_t after_nl = bk_nl & cur.ws & lead & ~bbt_later_in_run(cur.nl, cur.ws);

    // ── `[^\r\n\p{L}\p{N}]?\p{L}+`: the osf smear ──
    uint64_t osf = bbt_fill_to_last(((o_start << 1) | (carries.prev_osf ? 1ull : 0ull)) & cur.cont,
                                    cur.cont) | o_start;
    uint64_t l_start = cur.l & lead & ~bk_l & ~(bk_ws & ~bk_nl) &
                       ~((osf << 1) | (carries.prev_osf ? 1ull : 0ull));

    // ── rule 3 `\p{N}{1,cap}` ──
    uint64_t groups = bbt_digit_groups(cap, cur.n, lead, cur.cont,
                                       (pv.n >> 63) != 0, carries.dig_open, carries.dig_since);

    // ── the other-run's `[\r\n]*` tail: the u128 newline algebra ──
    uint64_t nl_m_lo = (bk_other & cur.nl & lead) | (carries.nl_run ? 1ull : 0ull);
    uint64_t sum_lo = nl_m_lo + cur.nl;                  // wrapping add
    uint64_t carry = (sum_lo < nl_m_lo) ? 1ull : 0ull;   // carry out of bit 63
    uint64_t nl_e_lo = sum_lo & ~cur.nl;
    uint64_t nl_e_hi = carry;                            // nl_m's high word is 0
    uint64_t nl_span = nl_e_lo - nl_m_lo;                // low 64 of the u128 sub

    if (starts != nullptr) {
        // Anl::retract — a later newline retracts the committed start.
        if (carries.anl >= 0 && (pv.ws >> 63) != 0 && (cur.ws & 1) &&
            (cur.nl & bbt_lead_run(cur.ws, valid)) != 0) {
            uint64_t p = (uint64_t)carries.anl;
            starts[p / 64] &= ~(1ull << (p % 64));
            carries.anl = -1;
        }
    }

    uint64_t st = groups | l_start | o_start | ws_start | after_nl | steal;
    st &= ~nl_span;
    st |= nl_e_lo;

    // ── carries ──
    carries.nl_run = (nl_e_hi != 0);
    {
        // Digits::commit
        uint64_t tn = bbt_trail_run(cur.n, valid, len);
        bool next_is_digit = (nx.n << 63) != 0;
        carries.dig_open = (tn != 0) && next_is_digit;
        if (carries.dig_open) {
            uint64_t g = groups & tn;
            uint counted;
            if (g == 0) {
                counted = carries.dig_since + bbt_popcount64(cur.n & lead & tn);
            } else {
                uint64_t mask = ~((1ull << (63 - bbt_clz64(g))) - 1);
                counted = bbt_popcount64(cur.n & lead & tn & mask);
            }
            carries.dig_since = (cap == 0 || cap >= 64) ? counted : counted % cap;
        } else {
            carries.dig_since = 0;
        }
    }
    {
        // Anl::commit
        uint64_t tws = bbt_trail_run(cur.ws, valid, len);
        bool ws_next = (nx.ws << 63) != 0;
        bool prev_ws = (pv.ws >> 63) != 0;
        if (tws != 0 && ws_next) {
            uint64_t a = after_nl & tws & ~nl_e_lo;
            if (a != 0) {
                carries.anl = (int64_t)base + (int64_t)(63 - bbt_clz64(a)); // last_pos
            } else if (!((tws & 1) && prev_ws)) {
                carries.anl = -1;
            }
        } else {
            carries.anl = -1;
        }
    }
    carries.prev_osf = ((osf >> (len - 1)) & 1) != 0;

    st &= lead;
    if (bi == 0) st |= 1; // position 0 always opens a token

    // ── the contraction alternative (family_gpt.rs `contractions`) ──
    uint64_t opens = carries.contr0;
    uint64_t inner = carries.contr1;
    carries.contr0 = 0;
    carries.contr1 = 0;
    uint64_t a = st & cur.apo;
    while (a != 0) {
        uint j = bbt_ctz64(a);
        a &= a - 1;
        uint p = base + j;
        uint k = bbt_contr_len(text, p, ntext, true);
        if (k == 0) continue;
        uint hi = j + k; // one past the literal
        if (j + 1 < 64) {
            uint64_t up = (hi >= 64) ? ~0ull : ((1ull << hi) - 1);
            inner |= up & ~((1ull << (j + 1)) - 1);
        }
        if (hi > 64) carries.contr1 |= (1ull << (hi - 64)) - 1;
        if (p + k < ntext) {
            if (hi < 64) opens |= 1ull << hi;
            else         carries.contr0 |= 1ull << (hi - 64);
        }
    }
    st = (st & ~inner) | opens;

    RuleOut o;
    o.st = st;
    o.patch = steal_patch;
    return o;
}

// reconstruct_seed (multi.rs): the fill seed for the block starting at x —
// the dense code of the last lead byte before x (≤3 continuation steps back).
inline uint bbt_reconstruct_seed(device const uchar* tags, device const uint* lut, uint x) {
    uint j = x;
    uint steps = 0;
    while (j > 0 && tags[j - 1] == 15 && steps < 4) { j--; steps++; }
    if (j == 0 || tags[j - 1] == 15) return 7; // CODE_CONT
    return lut[tags[j - 1]];
}

// ── kernel 1: segmented split (one thread per segment) ──────────────────────

kernel void bbt_qwen4_split(
    device const uchar* text   [[buffer(0)]],
    device const uchar* tags   [[buffer(1)]],
    device const uint*  seg_lo [[buffer(2)]],
    device const uint*  seg_hi [[buffer(3)]],
    device uint64_t*    starts [[buffer(4)]],
    device uint64_t*    patch  [[buffer(5)]],
    device const uint*  lut    [[buffer(6)]],
    constant uint&      ntext  [[buffer(7)]],
    constant uint&      cap    [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {

    uint lo = seg_lo[gid]; // first BODY block
    uint hi = seg_hi[gid]; // one past the last body block
    Carries carries = bbt_default_carries();
    Cls pv = bbt_zero_cls();
    Cls cur, nx;
    uint seed;
    uint bi0;

    if (lo == 0) {
        // Segment 0: no halo — pv default, seed CODE_CONT (the CPU's seg 0).
        seed = 7; // CODE_CONT
        cur = bbt_build(tags, 0, min(64u, ntext), lut, seed, seed);
        bi0 = 0;
    } else {
        uint e0 = lo * 64; // the split edge (byte offset; e0 >= 256 by construction)
        // pv0 = block E-128 built exactly (the CPU segmented path does the same
        // full build from its reconstructed seed).
        uint pv_seed = bbt_reconstruct_seed(tags, lut, e0 - 128);
        pv = bbt_build(tags, e0 - 128, 64, lut, pv_seed, pv_seed);
        // The halo block H = [E-64, E), built from its reconstructed seed.
        seed = bbt_reconstruct_seed(tags, lut, e0 - 64);
        cur = bbt_build(tags, e0 - 64, 64, lut, seed, seed);
        // The halo's nx is the first body block, built with the halo's seed.
        nx = bbt_build(tags, e0, min(64u, ntext - e0), lut, seed, seed);
        // Rule the halo with seeded carries. Its starts word is never written
        // (skip_head); its patch rides the deferred-patch kernel. The carries
        // leaving the halo at E are exact: the safe-split condition makes
        // nl_run/dig/anl seed-exact, and the bounded-error zone (prev_osf /
        // contraction seeding) stays in the halo's discarded low bits.
        RuleOut h = bbt_rule(carries, text, ntext, cap, pv, cur, nx, lo - 1,
                             e0 - 64, 64, ~0ull, false, nullptr);
        patch[lo - 1] = h.patch;
        pv = cur;
        cur = nx;
        bi0 = lo;
    }

    // Body loop: block bi's streams are `cur`; build bi+1 into `nx`.
    for (uint bi = bi0; bi < hi; bi++) {
        uint base = bi * 64;
        uint len = min(64u, ntext - base);
        bool last_blk = (base + len == ntext);
        uint64_t valid = (len == 64) ? ~0ull : ((1ull << len) - 1);

        if (last_blk) {
            nx = bbt_zero_cls();
        } else {
            nx = bbt_build(tags, base + 64, min(64u, ntext - (base + 64)), lut, seed, seed);
        }

        RuleOut o = bbt_rule(carries, text, ntext, cap, pv, cur, nx, bi, base, len,
                             valid, last_blk, starts);
        starts[bi] = o.st;
        patch[bi] = o.patch;

        pv = cur;
        cur = nx;
    }
}

// ── kernel 1b: deferred patch OR ────────────────────────────────────────────
// patch[bi] ORs into starts[bi-1] (the driver's `starts[bi-1] |= o.patch`);
// word w therefore receives block w+1's patch. Runs after kernel 1 completes:
// race-free, and the order (retracts first, patches after) matches the CPU's.

kernel void bbt_qwen4_patch(
    device uint64_t* starts          [[buffer(0)]],
    device const uint64_t* patch     [[buffer(1)]],
    constant uint& nblk              [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid + 1 < nblk) {
        starts[gid] |= patch[gid + 1];
    }
}

// ── kernels 2/3: emit (chunked emit_plain) ──────────────────────────────────

struct span2_t {
    uint start;
    uint end;
};

// Count set bits per chunk + the chunk's last set-bit position (the open-token
// carry into the next chunk).
kernel void bbt_emit_count(
    device const uint64_t* starts     [[buffer(0)]],
    device const uint64_t* patch      [[buffer(1)]],
    device uint*           chunk_cnt  [[buffer(2)]],
    device uint*           chunk_last [[buffer(3)]],
    constant uint&         nblk       [[buffer(4)]],
    constant uint&         chunk      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint w0 = gid * chunk;
    uint w1 = min(w0 + chunk, nblk);
    uint cnt = 0;
    uint lastpos = 0; // meaningful only when cnt > 0
    for (uint w = w0; w < w1; w++) {
        // The deferred patch OR rides here: word w receives block w+1's patch
        // (the driver's `starts[bi-1] |= o.patch`), idempotently, and only
        // after the split kernel — with all its retractions — has completed.
        uint64_t m = starts[w];
        if (w + 1 < nblk) m |= patch[w + 1];
        if (m != 0) {
            cnt += bbt_popcount64(m);
            lastpos = w * 64 + (63 - bbt_clz64(m));
        }
    }
    chunk_cnt[gid] = cnt;
    chunk_last[gid] = lastpos;
}

// Prefix pass (single thread): the open-token position into each chunk and
// each chunk's span base (exclusive prefix of the counts — span count ==
// popcount). Chunk 0's open is 0: bit 0 of word 0 is forced, and it only
// opens (emit_plain's peel).
kernel void bbt_emit_prefix(
    device const uint* chunk_cnt  [[buffer(0)]],
    device const uint* chunk_last [[buffer(1)]],
    device uint*       chunk_open [[buffer(2)]],
    device uint*       chunk_base [[buffer(3)]],
    constant uint&     nchunk     [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    uint open = 0;
    uint acc = 0;
    for (uint i = 0; i < nchunk; i++) {
        chunk_open[i] = open;
        chunk_base[i] = acc;
        if (chunk_cnt[i] > 0) open = chunk_last[i];
        acc += chunk_cnt[i];
        // emit_plain's peel: chunk 0's first set bit only opens (writes nothing),
        // so chunk 0 contributes count[0] - 1 spans to the stream.
        if (i == 0) acc -= 1;
    }
}

// Write the spans. Mirrors emit_plain: the bitmap's first set bit only opens;
// every later set bit writes (open, pos); the last chunk writes the closing
// span (open, ntext).
kernel void bbt_emit_write(
    device const uint64_t* starts     [[buffer(0)]],
    device const uint64_t* patch      [[buffer(1)]],
    device const uint*     chunk_open [[buffer(2)]],
    device const uint*     chunk_base [[buffer(3)]],
    device span2_t*        out        [[buffer(4)]],
    constant uint&         ntext      [[buffer(5)]],
    constant uint&         nblk       [[buffer(6)]],
    constant uint&         chunk      [[buffer(7)]],
    constant uint&         nchunk     [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint w0 = gid * chunk;
    uint w1 = min(w0 + chunk, nblk);
    uint open = chunk_open[gid];
    uint w = chunk_base[gid];
    bool peel = (gid == 0); // the first set bit overall only opens

    for (uint wi = w0; wi < w1; wi++) {
        uint64_t m = starts[wi];
        if (wi + 1 < nblk) m |= patch[wi + 1]; // the deferred patch OR (see emit_count)
        while (m != 0) {
            uint pos = wi * 64 + bbt_ctz64(m);
            if (peel) {
                peel = false;
                open = pos;
            } else {
                span2_t s;
                s.start = open;
                s.end = pos;
                out[w] = s;
                w++;
                open = pos;
            }
            m &= m - 1;
        }
    }
    if (gid == nchunk - 1) {
        span2_t s;
        s.start = open;
        s.end = ntext;
        out[w] = s;
    }
}

// ── self-test: verify the SWAR helpers + the u128 emulation against known
// values (hand-computed; the Rust side checks each against the bitcannon
// op_tests expectations). ────────────────────────────────────────────────────

kernel void bbt_selftest(device uint64_t* out [[buffer(0)]]) {
    out[0] = bbt_ctz64(1ull << 40);                  // expect 40
    out[1] = bbt_clz64(0x8000000000000000ull);       // expect 0
    out[2] = bbt_clz64(1ull << 40);                  // expect 23
    out[3] = bbt_popcount64(0xFF00FF00FF00FF00ull);  // expect 24
    out[4] = bbt_reverse_bits64(1ull);               // expect 1 << 63
    // fill_to_last(0b0010, 0b1110): landed = (0b0010+0b1110) & ~0b1110 = 0b10000;
    // (0b10000 - 0b0010) | 0b0010 = 0b1110. (bitcannon op_tests case.)
    out[5] = bbt_fill_to_last(0b0010ull, 0b1110ull); // expect 0b1110
    uint64_t ti, tp;
    bbt_to_lead(1ull, 1ull, 0ull, ti, tp);           // char straddling the head:
    out[6] = tp;                                     // expect 1 << 63 (patch)
    out[7] = ti;                                     // expect 0 (in-block)
    bbt_to_lead(1ull << 63, 0ull, 0ull, ti, tp);     // marker at the last byte:
    out[8] = ti;                                     // expect 1 << 63 (stays)
    out[9] = tp;                                     // expect 0
}
// ── debug: per-block carry dump (single sequential pass over the text) ──────
// Dumps, per block: [flags (nl_run|dig_open<<1|prev_osf<<2), dig_since, anl,
// contr0, contr1, st]. Scratch tool for parity debugging, not part of the path.

kernel void bbt_debug_carries(
    device const uchar* text   [[buffer(0)]],
    device const uchar* tags   [[buffer(1)]],
    device const uint*  lut    [[buffer(2)]],
    device uint64_t*    dump   [[buffer(3)]],
    constant uint&      ntext  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    Carries carries = bbt_default_carries();
    Cls pv = bbt_zero_cls();
    Cls cur, nx;
    uint seed = 7;
    uint nblk = (ntext + 63) / 64;
    cur = bbt_build(tags, 0, min(64u, ntext), lut, seed, seed);
    for (uint bi = 0; bi < nblk; bi++) {
        uint base = bi * 64;
        uint len = min(64u, ntext - base);
        bool last_blk = (base + len == ntext);
        uint64_t valid = (len == 64) ? ~0ull : ((1ull << len) - 1);
        if (last_blk) {
            nx = bbt_zero_cls();
        } else {
            nx = bbt_build(tags, base + 64, min(64u, ntext - (base + 64)), lut, seed, seed);
        }
        RuleOut o = bbt_rule(carries, text, ntext, 1, pv, cur, nx, bi, base, len,
                             valid, last_blk, nullptr);
        uint64_t flags = (carries.nl_run ? 1 : 0) | (carries.dig_open ? 2 : 0) |
                         (carries.prev_osf ? 4 : 0);
        dump[bi * 6 + 0] = flags;
        dump[bi * 6 + 1] = carries.dig_since;
        dump[bi * 6 + 2] = (uint64_t)carries.anl;
        dump[bi * 6 + 3] = carries.contr0;
        dump[bi * 6 + 4] = carries.contr1;
        dump[bi * 6 + 5] = o.st;
        pv = cur;
        cur = nx;
    }
}

