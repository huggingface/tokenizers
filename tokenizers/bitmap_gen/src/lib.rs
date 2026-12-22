//! Dev-time only (depends on `onig`); nothing here is linked into the runtime crate.
//! `cargo run -p bitmap_gen` calls [`generate_atom_tables`] and writes the committed
//! `bitcannon/src/classify/atom_tables.rs`. It bakes the dense `Tables` layout (ascii / 2-byte group / 3-byte
//! fast3 / bmp_rle / astral)
use std::collections::HashMap;
use std::fmt::Write as _;

/// Onig, the regex engine of tokenizers 0.23, with one compiled [`onig::Regex`] per Unicode property.
///
/// The tables read every property from onig, so they keep its Unicode version (16).
#[derive(Default)]
struct Onig(HashMap<&'static str, onig::Regex>);

impl Onig {
    fn matches(&mut self, prop: &'static str, c: char) -> bool {
        self.0
            .entry(prop)
            .or_insert_with(|| onig::Regex::new(&format!(r"\A{prop}\z")).expect("onig property"))
            .is_match(c.encode_utf8(&mut [0; 4]))
    }
}

// Produce the atom tag from the character.
//
// Lossless 8-bit bit-field encoding (`0 | HAN | WORD | NUMERIC | lo4`):
//   bit 6 (0x40): HAN     — Script=Han
//   bit 5 (0x20): WORD    — `\w`
//   bit 4 (0x10): NUMERIC — `char::is_numeric()`
//   bits 0..3 (`lo4 ∈ 0..=12`, `CONT = 0x0F`):
//     0=UpperLetter, 1=LowerLetter, 2=CaselessLetter, 3=Mark,
//     4=Num(\p{N}), 5=Newline, 6=Space, 7=WsOther,
//     8=Apostrophe, 9=Punct(+Pc), 10=SymOther(+AlphaSymMark), 11=Control(+Zwj,+NumericOther),
//     12=Slash ('/').
fn atom(c: char, onig: &mut Onig) -> u8 {
    const NUMERIC: u8 = 0x10;
    const WORD: u8 = 0x20;
    const HAN: u8 = 0x40;

    let cp = c as u32;
    let mut char_matches = |prop| onig.matches(prop, c);
    let han = if char_matches(r"\p{Han}") { HAN } else { 0 };

    // \p{L}: lo = 0 (Lu∪Lt), 1 (Ll), 2 (Lm∪Lo); all have WORD.
    if char_matches(r"[\p{Lu}\p{Lt}]") {
        return WORD | 0;
    }
    if char_matches(r"\p{Ll}") {
        return WORD | 1;
    }
    if char_matches(r"[\p{Lm}\p{Lo}]") {
        return han | WORD | 2;
    }
    // \p{N}: lo = 4, NUMERIC; Nd∪Nl also have WORD (and Nl may have HAN).
    if char_matches(r"\p{Nd}") {
        return WORD | NUMERIC | 4;
    }
    if char_matches(r"\p{Nl}") {
        return han | WORD | NUMERIC | 4;
    }
    if char_matches(r"\p{No}") {
        return NUMERIC | 4;
    }
    if cp == 0x0A || cp == 0x0D {
        return 5; // Newline
    }
    if cp == 0x20 {
        return 6; // Space
    }
    if char_matches(r"\s") {
        return 7; // WsOther: \s ∖ {\r\n, 0x20}
    }
    if cp == 0x200C || cp == 0x200D {
        // ZWJ/ZWNJ (`\p{Cf}`): ∈ `\w` (WORD) but gap in deepseek/o200k (lo = 11).
        return WORD | 11;
    }
    if char_matches(r"\p{M}") {
        return han | WORD | 3; // \p{M}: real marks — ∈ `[\p{L}\p{M}]` and ∈ `\w`
    }
    if char_matches(r"\p{Alphabetic}") {
        // Other_Alphabetic non-mark (circled letters Ⓘ …, category So): ∈ `\w` (WORD), `\p{S}` (lo = 10).
        return WORD | 10;
    }
    if char_matches(r"\p{Pc}") {
        return WORD | 9; // \p{Pc}: Connector — ∈ `\w` and ∈ PUNCT
    }
    if cp == 0x27 {
        return 8; // Apostrophe
    }
    if cp == 0x2F {
        return 12; // Slash ('/')
    }
    if char_matches(r"\p{P}") {
        return han | 9; // \p{P} ∖ Pc
    }
    if cp < 0x80 && c.is_ascii_punctuation() {
        return 9; // ASCII symbols ($ + < = > ^ ` | ~) that `[^\s\p{L}\p{N}]` / is_punc treats as punct
    }
    if c.is_numeric() {
        // NumericOther: digits newer than onig's Unicode (U+11DE0)
        return NUMERIC | 11;
    }
    if char_matches(r"\p{S}") {
        return han | 10; // non-ASCII \p{S}
    }
    11 // Control ∪ unassigned
}

// extracts the codepoint encoded by `bytes`. It removes the UTF-8 headers
fn cp_of(bytes: &[u8]) -> u32 {
    match bytes.len() {
        1 => bytes[0] as u32,
        // extract the utf8 headers to reconstruct the u32
        2 => ((bytes[0] as u32 & 0x1F) << 6) | (bytes[1] as u32 & 0x3F),
        _ => {
            ((bytes[0] as u32 & 0x0F) << 12)
                | ((bytes[1] as u32 & 0x3F) << 6)
                | (bytes[2] as u32 & 0x3F)
        }
    }
}

// For more details, you should read the tables.rs file. This is just creating the sctructure. We
// fill up the different tables for single byte (ASCII) 2-bytes, 3-bytes.
#[allow(clippy::needless_range_loop)]
fn generate_tables(struct_name: &str, kind: &str, classify: &dyn Fn(u32) -> u8) -> String {
    let tag = |bytes: &[u8]| classify(cp_of(bytes));

    // ASCII 128-entry table (two halves for the subtract-trick lookup)
    let mut ascii_lo = [0u8; 64];
    let mut ascii_hi = [0u8; 64];
    for b in 0..64u8 {
        ascii_lo[b as usize] = tag(&[b]);
        ascii_hi[b as usize] = tag(&[64 + b]);
    }

    // 2-byte: 8 groups × 4 leads × 64 conts
    let mut group = [[[0u8; 64]; 4]; 8];
    for g in 0..8usize {
        // 0xC0 is 110..... the utf8 header
        // g is the group: 110xxx.. *4 shifts it by 2
        let base = 0xC0u8 + (g as u8) * 4;
        for k in 0..4usize {
            for c in 0..64u8 {
                // 0x80 is 10yyyyyy, its constructing the 2nd byte.
                // We add `k` as its the sub group (0,1,2,3)
                group[g][k][c as usize] = tag(&[base + k as u8, 0x80 | c]);
            }
        }
    }
    // Finally 3-byte.
    // Single 512-byte index: bit 7 = 0 -> uniform tag (< 0x80); bit 7 = 1 -> mixed slot (0..127).
    // Blocks 0..16 (E0 80..9F xx = U+0000..U+07FF) are illegal overlong 3-byte UTF-8 and never
    // appear in valid UTF-8, so mark them uniform Control (11) to drop 16 dead mixed blocks.
    let mut fast3_idx = [0u8; 512];
    let mut fast3_mixed: Vec<([u8; 64], [u8; 64])> = Vec::new();
    for lead in 0xE0u8..=0xEF {
        for p in 0..32u8 {
            let idx = (lead - 0xE0) as usize * 32 + p as usize;
            if lead == 0xE0 && p < 16 {
                fast3_idx[idx] = 11; // overlong 3-byte UTF-8 — unreachable in valid UTF-8
                continue;
            }
            let (b2e, b2o) = (0x80 + 2 * p, 0x80 + 2 * p + 1);
            let (mut lo, mut hi) = ([0u8; 64], [0u8; 64]);
            for c in 0..64u8 {
                lo[c as usize] = tag(&[lead, b2e, 0x80 | c]);
                hi[c as usize] = tag(&[lead, b2o, 0x80 | c]);
            }
            if lo.iter().chain(hi.iter()).all(|&x| x == lo[0]) {
                assert!(lo[0] < 0x80, "uniform tag must have bit 7 clear");
                fast3_idx[idx] = lo[0];
            } else {
                let slot = fast3_mixed.len();
                assert!(slot < 128, "fast3_mixed exceeds 128-slot limit: {slot}");
                fast3_idx[idx] = 0x80 | (slot as u8);
                fast3_mixed.push((lo, hi));
            }
        }
    }

    // astral (cp >= 0x10000), run-length encoded and packed as `(start_cp << 8) | tag`.
    let mut astral: Vec<u32> = Vec::new();
    for cp in 0x10000u32..=0x10FFFF {
        let a = classify(cp);
        if astral.last().is_none_or(|&last| (last & 0xFF) as u8 != a) {
            astral.push((cp << 8) | (a as u32));
        }
    }

    // self-validation func: the scalar reader (as `Tables::classify_char` indexes these) == classify(cp) ──
    let read = |cp: u32| -> u8 {
        if cp < 0x80 {
            return if cp < 64 {
                ascii_lo[cp as usize]
            } else {
                ascii_hi[(cp - 64) as usize]
            };
        }
        if cp < 0x800 {
            let b0 = 0xC0 | (cp >> 6) as u8;
            return group[((b0 >> 2) & 7) as usize][(b0 & 3) as usize][(cp & 0x3F) as usize];
        }
        if cp < 0x10000 {
            let b0 = 0xE0 | (cp >> 12) as u8;
            let b1 = ((cp >> 6) & 0x3F) as u8;
            let block = (b0 - 0xE0) as usize * 32 + ((b1 >> 1) & 0x1F) as usize;
            let entry = fast3_idx[block];
            if entry < 0x80 {
                return entry;
            }
            let (lo, hi) = &fast3_mixed[(entry & 0x7F) as usize];
            return if b1 & 1 == 0 {
                lo[(cp & 0x3F) as usize]
            } else {
                hi[(cp & 0x3F) as usize]
            };
        }
        let key = (cp << 8) | 0xFF;
        (astral[astral.partition_point(|&e| e <= key) - 1] & 0xFF) as u8
    };
    for cp in 0..=0x10FFFFu32 {
        if (0xD800..=0xDFFF).contains(&cp) {
            continue;
        }
        assert_eq!(
            read(cp),
            classify(cp),
            "bitmap_gen: table mismatch at cp={cp:#06x}"
        );
    }

    // ── emit the Rust source ──
    let mut o = String::new();
    o.push_str(
        "//! GENERATED by `bitmap_gen` — do NOT edit. Regenerate with `cargo run -p bitmap_gen`.\n",
    );
    writeln!(
        o,
        "//! Dense {kind} classify tables shared by the SIMD kernel (`vqtbl`) and the scalar reader"
    )
    .unwrap();
    o.push_str("//! `Tables::classify_char`. `bitmap_gen` self-validates all 1.1M codepoints. Spec §1/§7.\n");
    o.push_str("use super::tables::Tables;\n\n");

    let emit_u8 = |o: &mut String, name: &str, t: &[u8]| {
        write!(o, "#[rustfmt::skip]\nstatic {name}: [u8; {}] = [", t.len()).unwrap();
        for (i, v) in t.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            write!(o, "{v}").unwrap();
        }
        o.push_str("];\n");
    };

    o.push_str("#[rustfmt::skip]\nstatic GROUP: [[[u8; 64]; 4]; 8] = [");
    for g in 0..8 {
        o.push('[');
        for k in 0..4 {
            o.push('[');
            for c in 0..64 {
                if c > 0 {
                    o.push(',');
                }
                write!(o, "{}", group[g][k][c]).unwrap();
            }
            o.push(']');
            if k < 3 {
                o.push(',');
            }
        }
        o.push(']');
        if g < 7 {
            o.push(',');
        }
    }
    o.push_str("];\n");

    emit_u8(&mut o, "ASCII_LO", &ascii_lo);
    emit_u8(&mut o, "ASCII_HI", &ascii_hi);
    emit_u8(&mut o, "FAST3_IDX", &fast3_idx);

    write!(
        o,
        "#[rustfmt::skip]\nstatic FAST3_MIXED: [([u8; 64], [u8; 64]); {}] = [",
        fast3_mixed.len()
    )
    .unwrap();
    for (i, (lo, hi)) in fast3_mixed.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push('(');
        for (half, arr) in [lo, hi].iter().enumerate() {
            o.push('[');
            for (j, v) in arr.iter().enumerate() {
                if j > 0 {
                    o.push(',');
                }
                write!(o, "{v}").unwrap();
            }
            o.push(']');
            if half == 0 {
                o.push(',');
            }
        }
        o.push(')');
    }
    o.push_str("];\n");

    write!(
        o,
        "#[rustfmt::skip]\nstatic ASTRAL: [u32; {}] = [",
        astral.len()
    )
    .unwrap();
    for (i, &e) in astral.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        write!(o, "0x{e:X}").unwrap();
    }
    o.push_str("];\n\n");

    writeln!(o, "pub static {struct_name}: Tables = Tables {{").unwrap();
    o.push_str("    ascii_lo: ASCII_LO,\n    ascii_hi: ASCII_HI,\n    group_tables: GROUP,\n");
    o.push_str("    fast3_idx: FAST3_IDX,\n");
    o.push_str("    fast3_mixed: &FAST3_MIXED,\n    astral: &ASTRAL,\n};\n");
    o
}

/// Atom tables — the lossless bit-field tag alphabet (`ATOM_TABLES`, see [`atom`]).
pub fn generate_atom_tables() -> String {
    // Classify the code space once: `generate_tables` asks about every code point several times.
    let mut onig = Onig::default();
    let tags: Vec<u8> = (0..=0x10FFFFu32)
        .map(|cp| char::from_u32(cp).map_or(11, |c| atom(c, &mut onig)))
        .collect();
    generate_tables("ATOM_TABLES", "atom", &|cp| tags[cp as usize])
}
