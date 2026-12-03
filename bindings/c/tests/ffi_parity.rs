//! Rust integration tests checking FFI parity against `tk-encode` / `tk-serialize`.

use std::ffi::CStr;
#[cfg(feature = "convert")]
use std::path::PathBuf;
use std::ptr;

use tokenizers::*;

#[cfg(feature = "convert")]
fn fixture_path(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let local = dir.join("data").join(name);
    if local.exists() {
        return local;
    }
    dir.join("..").join("wasm").join("data").join(name)
}

fn c_str(s: &str) -> HftokStr {
    HftokStr {
        data: s.as_ptr().cast(),
        len: s.len(),
    }
}

#[cfg(feature = "convert")]
#[test]
fn parity_gpt2_encode_decode() {
    let path = fixture_path("gpt2.json");
    let json = std::fs::read_to_string(&path).expect("missing gpt2.json fixture");

    // Reference via core crates
    let canonical = tk_convert::canonicalize_str(&json).unwrap();
    let expected_tok = tk_serialize::from_json(&canonical).unwrap();
    let expected_enc = expected_tok
        .encode(
            "Hello, café 🚀 world!",
            &tk_encode::pipeline::EncodeOptions::default(),
        )
        .wait()
        .unwrap()
        .pop()
        .unwrap();
    let expected_ids: Vec<u32> = expected_enc.ids().iter().map(|t| t.id()).collect();

    unsafe {
        let mut tok: *mut HftokTokenizer = ptr::null_mut();
        let mut err: *mut HftokError = ptr::null_mut();
        let st = hftok_tokenizer_from_json(c_str(&json), &mut tok, &mut err);
        assert_eq!(
            st,
            HFTOK_OK,
            "{}",
            CStr::from_ptr(hftok_error_message(err)).to_string_lossy()
        );
        assert!(err.is_null());
        assert!(!tok.is_null());

        let mut enc: *mut HftokEncoding = ptr::null_mut();
        let input = HftokInput {
            first: c_str("Hello, café 🚀 world!"),
            second: HftokStr::EMPTY,
        };
        assert_eq!(
            hftok_tokenizer_encode(tok, input, ptr::null(), &mut enc, &mut err),
            HFTOK_OK
        );
        let len = hftok_encoding_len(enc);
        let ids = std::slice::from_raw_parts(hftok_encoding_ids(enc), len);
        assert_eq!(ids, expected_ids.as_slice());
        assert!(hftok_encoding_type_ids(enc).is_null());
        assert!(hftok_encoding_attention_mask(enc).is_null());

        let mut decoded = HftokString::NULL;
        assert_eq!(
            hftok_tokenizer_decode(tok, ids.as_ptr(), ids.len(), true, &mut decoded, &mut err),
            HFTOK_OK
        );
        let decoded_str = CStr::from_ptr(decoded.data).to_str().unwrap();
        assert_eq!(decoded_str, "Hello, café 🚀 world!");
        assert_eq!(decoded.len, "Hello, café 🚀 world!".len());

        hftok_string_free(&mut decoded);
        assert!(decoded.data.is_null());
        assert_eq!(decoded.len, 0);

        hftok_encoding_free(enc);
        hftok_tokenizer_free(tok);
    }
}

#[cfg(all(feature = "convert", feature = "wordpiece", feature = "normalizers"))]
#[test]
fn parity_bert_pair_and_padding() {
    let path = fixture_path("bert-base-uncased.json");
    let path_str = path.to_str().unwrap();

    unsafe {
        let mut tok: *mut HftokTokenizer = ptr::null_mut();
        let mut err: *mut HftokError = ptr::null_mut();
        assert_eq!(
            hftok_tokenizer_from_file(c_str(path_str), &mut tok, &mut err),
            HFTOK_OK
        );

        let opts = hftok_encode_options_new();
        assert_eq!(
            hftok_encode_options_set_padding(
                opts,
                HFTOK_PADDING_FIXED,
                16,
                HFTOK_DIRECTION_RIGHT,
                0,
                0,
                0,
            ),
            HFTOK_OK
        );

        let input = HftokInput {
            first: c_str("What is Rust?"),
            second: c_str("A systems language."),
        };
        let mut enc: *mut HftokEncoding = ptr::null_mut();
        assert_eq!(
            hftok_tokenizer_encode(tok, input, opts, &mut enc, &mut err),
            HFTOK_OK
        );
        assert_eq!(hftok_encoding_len(enc), 16);

        let type_ids = std::slice::from_raw_parts(hftok_encoding_type_ids(enc), 16);
        let mask = std::slice::from_raw_parts(hftok_encoding_attention_mask(enc), 16);
        assert!(
            type_ids.contains(&1),
            "pair encoding should contain type_id 1"
        );
        assert_eq!(mask[0], 1);
        assert_eq!(mask[15], 0);

        hftok_encoding_free(enc);
        hftok_encode_options_free(opts);
        hftok_tokenizer_free(tok);
    }
}

#[test]
fn canonical_v2_loads_without_convert_and_queries_roles() {
    // Minimal canonical 2.0 BPE tokenizer with a declared role.
    let v2_json = r#"{
        "version": "2.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 3, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true, "control": false}
        ],
        "role_to_token": {
            "eos_token": "</s>"
        },
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "byte_level": false,
            "vocab": {"a": 0, "b": 1, "ab": 2},
            "merges": [["a", "b"]]
        }
    }"#;

    unsafe {
        let mut tok: *mut HftokTokenizer = ptr::null_mut();
        let mut err: *mut HftokError = ptr::null_mut();
        let st = hftok_tokenizer_from_json(c_str(v2_json), &mut tok, &mut err);
        assert_eq!(
            st,
            HFTOK_OK,
            "{}",
            CStr::from_ptr(hftok_error_message(err)).to_string_lossy()
        );

        assert_eq!(hftok_tokenizer_vocab_size(tok, false), 3);
        assert_eq!(hftok_tokenizer_vocab_size(tok, true), 4);

        let mut role_tok = HftokStr::EMPTY;
        assert_eq!(
            hftok_tokenizer_token_for_role(tok, c_str("eos_token"), &mut role_tok),
            HFTOK_OK
        );
        let role_bytes = std::slice::from_raw_parts(role_tok.data.cast::<u8>(), role_tok.len);
        assert_eq!(role_bytes, b"</s>");

        let mut missing = HftokStr::EMPTY;
        assert_eq!(
            hftok_tokenizer_token_for_role(tok, c_str("bos_token"), &mut missing),
            HFTOK_ERR_NOT_FOUND
        );
        assert!(missing.data.is_null());

        let mut id = 999u32;
        assert_eq!(
            hftok_tokenizer_token_to_id(tok, role_tok, &mut id),
            HFTOK_OK
        );
        assert_eq!(id, 3);

        hftok_tokenizer_free(tok);
    }
}
