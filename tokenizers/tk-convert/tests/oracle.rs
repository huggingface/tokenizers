//! The pipeline must encode and decode exactly like the latest *released* `tokenizers`.
//!
//! Each model's `tokenizer.json` is a fixture pinned in `hf-internal-testing/tokenizers-test-data`
//! (`make oracle` fetches them), converted by this crate, and read back by the canonical reader --
//! the pairing tk-convert exists to make work. The release is the oracle, so nothing in this tree
//! grades its own homework.
//!
//! One test per model, covering the three shapes the conversion has to handle: byte-level BPE
//! (gpt2, llama-3.2-1b), WordPiece (bert-base-uncased), and SentencePiece Unigram (t5-base,
//! albert-base-v1). `meta-llama/Llama-3.2-1B` is gated, so its fixture is a mirrored copy
//! (hf-internal-testing/tokenizers-test-data#10) rather than the Hub repo itself.
//!
//! all-MiniLM-L6-v2 and all-mpnet-base-v2 are WordPiece again, but their configs ship `truncation`
//! and `padding` settings, so they are where inheriting the file's settings, and switching them off
//! for one call, is compared. Every model runs the per-call truncation and padding cells.
//!
//! siglip-base-patch16-224 is a lone `Metaspace`, where t5-base and albert-base-v1 pair it with a
//! `WhitespaceSplit`, and the two shapes convert differently. mistral-7b-v0.1 sets
//! `prepend_scheme: first` with `split: false`.
//!
//! inclusively-reformulation-it5 follows its `Metaspace` with `Digits` and `Punctuation`.
//! falcon-h1-0.5b-base puts a `Split` on `[0-9]` after its `ByteLevel`, falcon-7b and
//! falcon3-1b-base a `Digits`.
//!
//! smollm2-135m and bloomz-560m are byte-level BPE with no token for some bytes that valid UTF-8
//! can contain.
//!
//! siglip2-base-patch16-224 and parakeet-tdt-0.6b-v3 set `byte_fallback` but lack some `<0xNN>` tokens.
//! SigLIP 2 has a `"\t"` token in place of `<0x09>`. Parakeet has no `<0xNN>` token at all.
//!
//! glm-5.2 has merges that take a whole multi-byte character as an operand at a lower rank than
//! the merges that assemble the character from its bytes.
//!
//! hyperclovax-seed-text-instruct-0.5b is byte-level BPE with single-character multi-byte vocab
//! entries (`무`, `초`, `중`) that no merge sequence can reach (`ignore_merges = false`).
//!
//! ernie-5.5-flash-base, wemm-embedding-2b, tiny-cohere2, laguna-xs-2 and llm-jp-3-150m ship
//! regexes written for Oniguruma: a stacked quantifier, `$`, `\b`, and lookarounds that hit
//! fancy-regex's backtrack limit on long documents.
//!
//! Decode is fed the release's *own* ids, so it is judged on decode alone even where encode
//! legitimately diverges.
//!
//!   make oracle

#![cfg(feature = "bench-baseline")]

use tk_convert::ConvertError;
use tk_encode::pipeline::{DecodeOptions, EncodeOptions, Override, Tokenizer};
use tk_encode::{
    PaddingDirection, PaddingParams, PaddingStrategy, TruncationDirection, TruncationParams,
    TruncationStrategy,
};
use tokenizers_release as release;
use tokenizers_release::Tokenizer as Released;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../data");

/// One line per script the old fixture corpora covered, plus the two modalities that stress the
/// byte and delimiter paths hardest. Short on purpose -- these exercise the encoders' branches, not
/// their throughput.
const TEXTS: &[&str] = &[
    "The quick brown fox jumps 123.",
    " héllo wörld ",                     // accents, leading and trailing space
    "你好世界",                          // Han
    "こんにちは世界",                    // Japanese, mixed scripts
    "Привет мир",                        // Cyrillic
    "مرحبا بالعالم",                     // Arabic, RTL
    "नमस्ते दुनिया",                        // Devanagari, combining marks
    "வணக்கம் உலகம்",                        // Tamil
    "สวัสดีชาวโลก",                        // Thai, no word spaces
    "ሰላም ዓለም",                           // Ethiopic
    "fn main() { let x = vec![1, 2]; }", // code
    r"\frac{1}{2} \sum_{i=0}^{n}",       // math
    // Only U+0020 becomes a delimiter. Tabs, newlines and the other space characters survive.
    "",
    " ",
    "   ",
    "\t",
    "\n",
    " \t\n ",
    "a  b   c",
    "\tleading tab",
    "trailing space ",
    "a\u{a0}b",
    "a\u{3000}b",
    "a\nb\tc\r\nd",
    // A delimiter already in the input. `prepend` must not add a second one.
    "▁",
    "▁▁",
    "▁leading",
    "a▁b",
    "a▁ b▁c",
    // Added tokens cut the sequence into segments. `first` writes the delimiter only on the
    // segment at offset zero, so the token's position decides the ids.
    "hello</s>world",
    "</s>tail",
    "head</s>",
    "</s>",
    "</s></s>",
    "</s></s>x",
    "a </s> b",
    "a</s> b",
    "a </s>b",
    "<unk>x",
    "</s> ▁mixed </s>",
    "a</s>'s b", // GPT-2's regex cuts a contraction differently after a space
    // Added tokens that bge-reranker-base, robertuito and maira-2 match after normalization.
    "a <mask>b",
    "<mask> a",
    "@usuariohola",
    "hola@usuariohola",
    "<obj>a",
    // Codepoints that normalization moves.
    "café",
    "cafe\u{301}",
    "👨\u{200d}👩\u{200d}👧\u{200d}👦 café",
    "\u{feff}bom",
    "\u{301}",
    "i\u{307}\u{323}",
    // Some byte-level vocabularies have no token for 0x04, 0x0B, or the 0xF1 that starts U+40000.
    "a\u{4}b\u{b}c",
    "\u{4}\u{b}",
    "a\u{40000}b",
    // Numeric characters outside ASCII. `Digits` cuts them, `[0-9]` does not.
    "x² ½ ١٢٣ 4,5",
    // The last byte of `β`, `в` and `²` is one that `Digits` matches after the byte map.
    "β12345 в1 1²3 αβγ",
    // A digit and a symbol new in Unicode 17.
    " \u{11DE0}",
    " \u{1FAEA}",
    // pplx-embed-v1-0.6b lists the model token for this character again as an added token.
    "\u{2f57}",
    // glm-5.2 merges a character here with a neighbour before its own bytes are merged.
    "小组件",
    // Regexes that 0.23 read in Oniguruma's dialect. ERNIE groups digits from the right.
    "Population: 1234567",
    // WeMM replaces a newline at the end of a line.
    "a\n\nb",
    // Oniguruma's `\w` takes `²` and not the zero-width joiner, which moves Cohere's `\b`.
    "1234² 5678",
    "x1234\u{200d}5",
    "的件",
    // hyperclovax-seed-text-instruct-0.5b has unreachable single-character 3-byte Korean vocab entries.
    "△고추 △무 △배추",
    "초",
    "중",
];

/// [`TEXTS`] plus inputs long enough for the parallel encoder and the hot/cold queue to take over.
///
/// Both halves clear `PARALLEL_MIN_BYTES`, so the planner splits the sequence at the added token
/// and encodes each chunk on its own.
fn cases() -> Vec<String> {
    let mut out: Vec<String> = TEXTS.iter().map(|s| (*s).to_string()).collect();
    let side = |word: &str| {
        let repeats = 2 * tk_encode::pipeline::PARALLEL_MIN_BYTES / (word.len() + 1);
        word.to_string() + &format!(" {word}").repeat(repeats)
    };
    out.push(format!("{}</s>{}", side("alpha"), side("beta")));
    out.push("-\u{4}".repeat(20));
    out.push("\u{b}".repeat(30));
    out
}

/// The encode settings each text is compared under. Truncating to 6 and then padding to 12 gives
/// 12 ids, so a pass that padded first would show up as 6.
fn cells() -> Vec<(&'static str, EncodeOptions)> {
    fn truncate(direction: TruncationDirection) -> Override<TruncationParams> {
        let mut truncation = TruncationParams::default();
        truncation.max_length = 6;
        truncation.direction = direction;
        Override::With(truncation)
    }
    let mut pad = PaddingParams::default();
    pad.strategy = PaddingStrategy::Fixed(12);
    pad.pad_id = 7;
    pad.pad_type_id = 1;
    let pad = Override::With(pad);

    let mut encode_specials = EncodeOptions::no_specials();
    encode_specials.encode_special_tokens = true;
    let mut truncate_right = EncodeOptions::default();
    truncate_right.truncation = truncate(TruncationDirection::Right);
    let mut truncate_left = EncodeOptions::default();
    truncate_left.truncation = truncate(TruncationDirection::Left);
    let mut padded = EncodeOptions::default();
    padded.padding = pad.clone();
    let mut truncate_and_pad = EncodeOptions::default();
    truncate_and_pad.padding = pad.clone();
    truncate_and_pad.truncation = truncate(TruncationDirection::Right);
    let mut truncate_and_pad_no_specials = EncodeOptions::no_specials();
    truncate_and_pad_no_specials.padding = pad;
    truncate_and_pad_no_specials.truncation = truncate(TruncationDirection::Right);
    let mut both_off = EncodeOptions::default();
    both_off.padding = Override::Off;
    both_off.truncation = Override::Off;

    vec![
        ("no specials", EncodeOptions::no_specials()),
        ("specials", EncodeOptions::default()),
        ("encode specials", encode_specials),
        ("truncate right", truncate_right),
        ("truncate left", truncate_left),
        ("pad", padded),
        ("truncate & pad", truncate_and_pad),
        ("truncate & pad, no specials", truncate_and_pad_no_specials),
        ("padding and truncation off", both_off),
    ]
}

/// `base` with `options` applied: `encode_special_tokens` as given, and the padding and truncation
/// each resolved to the file's own settings when inherited, none when off, and `options`' own
/// when given.
fn released_with(base: &Released, options: &EncodeOptions) -> Released {
    let mut released = base.clone();
    released.set_encode_special_tokens(options.encode_special_tokens);
    match &options.padding {
        Override::InheritConfig => {}
        Override::Off => {
            released.with_padding(None);
        }
        Override::With(params) => {
            released.with_padding(Some(released_padding(params)));
        }
    }
    match &options.truncation {
        Override::InheritConfig => {}
        Override::Off => {
            released.with_truncation(None).unwrap();
        }
        Override::With(params) => {
            released
                .with_truncation(Some(released_truncation(params)))
                .unwrap();
        }
    }
    released
}

fn released_padding(params: &PaddingParams) -> release::PaddingParams {
    release::PaddingParams {
        strategy: match &params.strategy {
            PaddingStrategy::BatchLongest => release::PaddingStrategy::BatchLongest,
            PaddingStrategy::Fixed(length) => release::PaddingStrategy::Fixed(*length),
            other => panic!("0.23 has no padding strategy {other:?}"),
        },
        direction: match params.direction {
            PaddingDirection::Left => release::PaddingDirection::Left,
            PaddingDirection::Right => release::PaddingDirection::Right,
        },
        pad_to_multiple_of: params.pad_to_multiple_of,
        pad_id: params.pad_id,
        pad_type_id: u32::from(params.pad_type_id),
        pad_token: params.pad_token.clone(),
    }
}

fn released_truncation(params: &TruncationParams) -> release::TruncationParams {
    release::TruncationParams {
        direction: match params.direction {
            TruncationDirection::Left => release::TruncationDirection::Left,
            TruncationDirection::Right => release::TruncationDirection::Right,
        },
        max_length: params.max_length,
        strategy: match params.strategy {
            TruncationStrategy::LongestFirst => release::TruncationStrategy::LongestFirst,
            TruncationStrategy::OnlyFirst => release::TruncationStrategy::OnlyFirst,
            TruncationStrategy::OnlySecond => release::TruncationStrategy::OnlySecond,
            other => panic!("0.23 has no truncation strategy {other:?}"),
        },
        stride: params.stride,
    }
}

/// Long documents that each stress a regex in a different way.
fn long_contexts() -> [String; 3] {
    const BASE64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut base64 = String::new();
    for _ in 0..40_000 {
        for _ in 0..76 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            base64.push(BASE64[(state >> 58) as usize] as char);
        }
        base64.push('\n');
    }
    ["word ".repeat(1_000_000), "\n".repeat(1_050_000), base64]
}

fn assert_matches_released(repo: &str, file: &str) -> (Tokenizer, Released) {
    let path = format!("{DATA}/{file}");
    let canonical = match tk_convert::canonicalize_file(&path) {
        Ok(c) => c,
        Err(ConvertError::Io { .. }) => panic!(
            "{repo}: no fixture at {path}. Run `make oracle` to fetch it, or add it to \
             hf-internal-testing/tokenizers-test-data if it isn't there yet."
        ),
        // A refusal here is the regression this oracle exists to catch, so it fails, not skips.
        Err(e) => panic!("{repo}: this pass refuses it: {e}"),
    };
    let pipeline = tk_serialize::from_json(&canonical)
        .unwrap_or_else(|e| panic!("{repo}: the canonical reader refuses the conversion: {e}"));
    let base = Released::from_file(&path).expect("the released crate reads it");

    let cases = cases();
    let mut diverged = Vec::new();
    for (cell, options) in cells() {
        let released = released_with(&base, &options);
        for text in &cases {
            let text = text.as_str();
            let want = released
                .encode_fast(text, options.add_special_tokens)
                .unwrap();
            let ids = want.get_ids().to_vec();
            let encodings = pipeline.encode(text, &options).wait().unwrap();
            let encoding = &encodings[0];
            let got = encoding.ids();
            if ids != got {
                diverged.push(format!("encode {cell:?} {text:?}"));
                continue; // decoding ids we already disagree about says nothing
            }
            let mask: Vec<u32> = match encoding.attention_mask() {
                Some(mask) => mask.iter().copied().map(u32::from).collect(),
                None => vec![1; got.len()],
            };
            if mask != want.get_attention_mask() {
                diverged.push(format!("attention_mask {cell:?} {text:?}"));
            }
            let type_ids: Vec<u32> = match encoding.type_ids() {
                Some(type_ids) => type_ids.iter().copied().map(u32::from).collect(),
                None => vec![0; got.len()],
            };
            if type_ids != want.get_type_ids() {
                diverged.push(format!("type_ids {cell:?} {text:?}"));
            }
            for skip in [false, true] {
                let decoded = released.decode(&ids, skip).unwrap();
                let decode_options = DecodeOptions::default().with_skip_special_tokens(skip);
                if pipeline.decode(&ids, &decode_options).unwrap_or_default() != decoded {
                    diverged.push(format!("decode {cell:?} skip={skip} {text:?}"));
                }
            }
        }
    }
    assert!(
        diverged.is_empty(),
        "{repo} diverges from the released crate:\n{}",
        diverged.join("\n")
    );

    for text in long_contexts() {
        let encodings = pipeline
            .encode(text.as_str(), &EncodeOptions::no_specials())
            .wait()
            .unwrap_or_else(|e| panic!("{repo}: encode failed on {} chars: {e}", text.len()));
        pipeline
            .decode(
                encodings[0].ids(),
                &DecodeOptions::default().with_skip_special_tokens(false),
            )
            .unwrap_or_else(|e| panic!("{repo}: decode failed on {} chars: {e}", text.len()));
    }
    (pipeline, base)
}

fn assert_alignment_matches_released(current: &Tokenizer, legacy: &Released, input: &str) {
    for add_special_tokens in [false, true] {
        let expected = legacy.encode(input, add_special_tokens).unwrap();
        let mut options = if add_special_tokens {
            EncodeOptions::default()
        } else {
            EncodeOptions::no_specials()
        };
        options.return_offsets = true;
        let encoded = current.encode(input, &options).wait().unwrap();
        assert_eq!(encoded[0].ids(), expected.get_ids());
        assert_eq!(encoded[0].offsets(), Some(expected.get_offsets()));
        assert_eq!(encoded[0].word_ids(), Some(expected.get_word_ids()));
    }
}

#[test]
fn gpt2() {
    let (current, legacy) = assert_matches_released("gpt2", "gpt2.json");
    // Each byte-level token for the arrow must map to the whole UTF-8 character.
    assert_alignment_matches_released(&current, &legacy, "i⭢j");

    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{DATA}/gpt2.json")).unwrap())
            .unwrap();
    let trim = |add_prefix_space| {
        serde_json::json!({
            "type": "ByteLevel", "trim_offsets": true, "add_prefix_space": add_prefix_space,
            "use_regex": true
        })
    };
    let roberta = serde_json::json!({"type": "Sequence", "processors": [
        {"type": "RobertaProcessing", "cls": ["<|endoftext|>", 50256],
         "sep": ["<|endoftext|>", 50256], "trim_offsets": true, "add_prefix_space": false}
    ]});
    for processors in [[trim(false), trim(false)], [roberta, trim(true)]] {
        config["post_processor"] =
            serde_json::json!({"type": "Sequence", "processors": processors});
        let json = config.to_string();
        let legacy = Released::from_bytes(json.as_bytes()).unwrap();
        let current =
            tk_serialize::from_json(&tk_convert::canonicalize_str(&json).unwrap()).unwrap();
        assert_alignment_matches_released(&current, &legacy, " hello");
    }
}

#[test]
fn bert_base_uncased() {
    let (current, legacy) = assert_matches_released("bert-base-uncased", "bert-base-uncased.json");
    assert_alignment_matches_released(&current, &legacy, "Café tokenizers");
}

#[test]
fn t5_base() {
    assert_matches_released("t5-base", "t5-base.json");
}

#[test]
fn albert_base_v1() {
    let (current, legacy) =
        assert_matches_released("albert-base-v1", "albert-base-v1-tokenizer.json");
    // NFKD expands the ligature into two letters with the same source character.
    assert_alignment_matches_released(&current, &legacy, "ﬁ");
}

#[test]
fn llama_3_2_1b() {
    assert_matches_released(
        "meta-llama/Llama-3.2-1B",
        "fixtures/models/llama-3.2-1b.json",
    );
}

#[test]
fn all_minilm_l6_v2() {
    assert_matches_released(
        "sentence-transformers/all-MiniLM-L6-v2",
        "fixtures/models/all-minilm-l6-v2.json",
    );
}

#[test]
fn all_mpnet_base_v2() {
    assert_matches_released(
        "sentence-transformers/all-mpnet-base-v2",
        "fixtures/models/all-mpnet-base-v2.json",
    );
}

#[test]
fn siglip_base_patch16_224() {
    assert_matches_released(
        "google/siglip-base-patch16-224",
        "fixtures/models/siglip-base-patch16-224.json",
    );
}

#[test]
fn mistral_7b_v0_1() {
    assert_matches_released(
        "mistralai/Mistral-7B-v0.1",
        "fixtures/models/mistral-7b-v0.1.json",
    );
}

#[test]
fn modernbert_base() {
    assert_matches_released(
        "answerdotai/ModernBERT-base",
        "fixtures/models/modernbert-base.json",
    );
}

#[test]
fn smollm2_135m() {
    assert_matches_released(
        "HuggingFaceTB/SmolLM2-135M",
        "fixtures/models/smollm2-135m.json",
    );
}

#[test]
fn bloomz_560m() {
    assert_matches_released("bigscience/bloomz-560m", "fixtures/models/bloomz-560m.json");
}

#[test]
fn siglip2_base_patch16_224() {
    assert_matches_released(
        "google/siglip2-base-patch16-224",
        "fixtures/models/siglip2-base-patch16-224.json",
    );
}

#[test]
fn parakeet_tdt_0_6b_v3() {
    assert_matches_released(
        "nvidia/parakeet-tdt-0.6b-v3",
        "fixtures/models/parakeet-tdt-0.6b-v3.json",
    );
}

#[test]
fn deepseek_v4() {
    assert_matches_released("deepseek-v4", "deepseek-v4.json");
}

#[test]
fn pplx_embed_v1_0_6b() {
    assert_matches_released(
        "pplx-embed-v1-0.6b",
        "fixtures/models/pplx-embed-v1-0.6b.json",
    );
}

#[test]
fn glm_5_2() {
    assert_matches_released("zai-org/GLM-5.2", "glm-5.2.json");
}

#[test]
fn indonesian_roberta_base_posp_tagger() {
    assert_matches_released(
        "w11wo/indonesian-roberta-base-posp-tagger",
        "fixtures/models/indonesian-roberta-base-posp-tagger.json",
    );
}

#[test]
fn bge_reranker_base() {
    assert_matches_released(
        "BAAI/bge-reranker-base",
        "fixtures/models/bge-reranker-base.json",
    );
}

#[test]
fn blenderbot_400m_distill() {
    assert_matches_released(
        "facebook/blenderbot-400M-distill",
        "fixtures/models/blenderbot-400m-distill.json",
    );
}

#[test]
fn robertuito_sentiment_analysis() {
    assert_matches_released(
        "pysentimiento/robertuito-sentiment-analysis",
        "fixtures/models/robertuito-sentiment-analysis.json",
    );
}

#[test]
fn maira_2() {
    assert_matches_released("microsoft/maira-2", "fixtures/models/maira-2.json");
}

#[test]
fn hyperclovax_seed_text_instruct_0_5b() {
    assert_matches_released(
        "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B",
        "fixtures/models/hyperclovax-seed-text-instruct-0.5b.json",
    );
}

#[test]
fn inclusively_reformulation_it5() {
    assert_matches_released(
        "E-MIMIC/inclusively-reformulation-it5",
        "fixtures/models/inclusively-reformulation-it5.json",
    );
}

#[test]
fn falcon_h1_0_5b_base() {
    assert_matches_released(
        "tiiuae/Falcon-H1-0.5B-Base",
        "fixtures/models/falcon-h1-0.5b-base.json",
    );
}

#[test]
fn falcon_7b() {
    assert_matches_released("tiiuae/falcon-7b", "fixtures/models/falcon-7b.json");
}

#[test]
fn falcon3_1b_base() {
    assert_matches_released(
        "tiiuae/Falcon3-1B-Base",
        "fixtures/models/falcon3-1b-base.json",
    );
}

#[test]
fn bamibert() {
    assert_matches_released(
        "Qualcomm-AI-Research/BamiBERT",
        "fixtures/models/bamibert.json",
    );
}

#[test]
fn ernie_5_5_flash_base() {
    assert_matches_released(
        "baidu/ERNIE-5.5-Flash-Base",
        "fixtures/models/ernie-5.5-flash-base.json",
    );
}

#[test]
fn wemm_embedding_2b() {
    assert_matches_released(
        "tencent/WeMM-Embedding-2B",
        "fixtures/models/wemm-embedding-2b.json",
    );
}

#[test]
fn tiny_cohere2() {
    assert_matches_released(
        "trl-internal-testing/tiny-Cohere2ForCausalLM",
        "fixtures/models/tiny-cohere2.json",
    );
}

#[test]
fn laguna_xs_2() {
    assert_matches_released("poolside/Laguna-XS.2", "fixtures/models/laguna-xs-2.json");
}

#[test]
fn llm_jp_3_150m() {
    assert_matches_released("llm-jp/llm-jp-3-150m", "fixtures/models/llm-jp-3-150m.json");
}
