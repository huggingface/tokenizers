#include "tokenizers.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HFTOK_STR_LIT(lit) ((hftok_str_t){ (lit), sizeof(lit) - 1 })

static hftok_str_t str_from_cstr(const char *s) {
    hftok_str_t out = { s, s ? strlen(s) : 0 };
    return out;
}

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    assert(f != NULL);
    assert(fseek(f, 0, SEEK_END) == 0);
    long sz = ftell(f);
    assert(sz >= 0);
    assert(fseek(f, 0, SEEK_SET) == 0);
    char *buf = (char *)malloc((size_t)sz);
    assert(buf != NULL);
    size_t n = fread(buf, 1, (size_t)sz, f);
    assert(n == (size_t)sz);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void test_version_and_null_safety(void) {
    assert(hftok_abi_version() == HFTOK_ABI_VERSION);
    const char *ver = hftok_version();
    assert(ver != NULL && strlen(ver) > 0);

    /* All destructors and error helpers must be NULL-safe. */
    hftok_tokenizer_free(NULL);
    hftok_encoding_free(NULL);
    hftok_encoding_batch_free(NULL);
    hftok_decode_stream_free(NULL);
    hftok_encode_options_free(NULL);
    hftok_pretrained_options_free(NULL);
    hftok_error_free(NULL);
    hftok_string_free(NULL);

    hftok_string_t empty_str = { NULL, 0 };
    hftok_string_free(&empty_str);

    assert(hftok_error_code(NULL) == HFTOK_OK);
    assert(strcmp(hftok_error_message(NULL), "") == 0);
    assert(hftok_tokenizer_clone(NULL) == NULL);
    assert(hftok_encoding_len(NULL) == 0);
    assert(hftok_encoding_ids(NULL) == NULL);
    assert(hftok_encoding_type_ids(NULL) == NULL);
    assert(hftok_encoding_attention_mask(NULL) == NULL);
    assert(hftok_encoding_batch_len(NULL) == 0);
    assert(hftok_encoding_batch_get(NULL, 0) == NULL);
    assert(hftok_tokenizer_vocab_size(NULL, true) == 0);
}

static void test_errors_and_defensive_out_zeroing(void) {
    /* Sentinel non-NULL pointer must be zeroed to NULL on failure. */
    hftok_tokenizer_t *tok = (hftok_tokenizer_t *)0x1;
    hftok_error_t *err = NULL;

    /* Missing file -> HFTOK_ERR_IO */
    hftok_status_t st = hftok_tokenizer_from_file(
        HFTOK_STR_LIT("/nonexistent/path/tokenizer.json"), &tok, &err);
    assert(st == HFTOK_ERR_IO);
    assert(tok == NULL);
    assert(err != NULL);
    assert(hftok_error_code(err) == HFTOK_ERR_IO);
    assert(strlen(hftok_error_message(err)) > 0);
    hftok_error_free(err);

    /* Invalid JSON with NULL out_err -> must not leak or crash */
    tok = (hftok_tokenizer_t *)0x1;
    st = hftok_tokenizer_from_json(HFTOK_STR_LIT("{not valid json"), &tok, NULL);
    assert(st == HFTOK_ERR_PARSE);
    assert(tok == NULL);

    /* Invalid UTF-8 -> HFTOK_ERR_INVALID_UTF8 */
    const char bad_utf8[2] = { (char)0xFF, (char)0xFE };
    hftok_str_t bad = { bad_utf8, 2 };
    st = hftok_tokenizer_from_json(bad, &tok, &err);
    assert(st == HFTOK_ERR_INVALID_UTF8);
    assert(tok == NULL);
    assert(hftok_error_code(err) == HFTOK_ERR_INVALID_UTF8);
    hftok_error_free(err);

    /* NULL pointer with non-zero len -> HFTOK_ERR_INVALID_ARG */
    hftok_str_t bad_slice = { NULL, 5 };
    st = hftok_tokenizer_from_json(bad_slice, &tok, &err);
    assert(st == HFTOK_ERR_INVALID_ARG);
    hftok_error_free(err);

    /* Invalid enum values in options -> HFTOK_ERR_INVALID_ARG (never UB) */
    hftok_encode_options_t *opts = hftok_encode_options_new();
    assert(opts != NULL);
    assert(hftok_encode_options_set_padding(
               opts, (hftok_padding_strategy_t)99, 0, HFTOK_DIRECTION_RIGHT, 0, 0, 0) ==
           HFTOK_ERR_INVALID_ARG);
    assert(hftok_encode_options_set_padding(
               opts, HFTOK_PADDING_BATCH_LONGEST, 0, (hftok_direction_t)-5, 0, 0, 0) ==
           HFTOK_ERR_INVALID_ARG);
    assert(hftok_encode_options_set_truncation(
               opts, 10, (hftok_truncation_strategy_t)42, HFTOK_DIRECTION_RIGHT) ==
           HFTOK_ERR_INVALID_ARG);
    hftok_encode_options_free(opts);

    /* Pretrained invalid repo id is rejected before any network request */
    hftok_pretrained_options_t *popts = hftok_pretrained_options_new();
    assert(popts != NULL);
    assert(hftok_pretrained_options_set_revision(popts, HFTOK_STR_LIT("main")) == HFTOK_OK);
    assert(hftok_pretrained_options_set_token(popts, (hftok_str_t){ NULL, 0 }) == HFTOK_OK);
    st = hftok_tokenizer_from_pretrained(HFTOK_STR_LIT("bad?repo"), popts, &tok, &err);
    assert(st == HFTOK_ERR_INVALID_ARG || st == HFTOK_ERR_UNSUPPORTED);
    assert(tok == NULL);
    hftok_error_free(err);
    hftok_pretrained_options_free(popts);
}

static void test_gpt2_roundtrip_and_streaming(const char *gpt2_path) {
    size_t json_len = 0;
    char *json_buf = read_file_all(gpt2_path, &json_len);
    hftok_str_t json = { json_buf, json_len };

    hftok_tokenizer_t *tok = NULL;
    hftok_error_t *err = NULL;
    hftok_status_t st = hftok_tokenizer_from_json(json, &tok, &err);
    free(json_buf);
    assert(st == HFTOK_OK);
    assert(err == NULL);
    assert(tok != NULL);

    /* Vocab queries */
    size_t vs_base = hftok_tokenizer_vocab_size(tok, false);
    size_t vs_all = hftok_tokenizer_vocab_size(tok, true);
    assert(vs_base == 50257);
    assert(vs_all >= vs_base);

    uint32_t hello_id = 0;
    assert(hftok_tokenizer_token_to_id(tok, HFTOK_STR_LIT("Hello"), &hello_id) == HFTOK_OK);
    hftok_string_t tok_str = { NULL, 0 };
    assert(hftok_tokenizer_id_to_token(tok, hello_id, &tok_str) == HFTOK_OK);
    assert(tok_str.len == 5 && strcmp(tok_str.data, "Hello") == 0);
    hftok_string_free(&tok_str);
    assert(tok_str.data == NULL && tok_str.len == 0);

    uint32_t missing_id = 123;
    assert(hftok_tokenizer_token_to_id(tok, HFTOK_STR_LIT("___not_a_real_token___"), &missing_id) ==
           HFTOK_ERR_NOT_FOUND);
    assert(hftok_tokenizer_id_to_token(tok, 99999999u, &tok_str) == HFTOK_ERR_NOT_FOUND);

    /* Encode empty input {NULL, 0} */
    hftok_input_t empty_in = { { NULL, 0 }, { NULL, 0 } };
    hftok_encoding_t *empty_enc = NULL;
    assert(hftok_tokenizer_encode(tok, empty_in, NULL, &empty_enc, &err) == HFTOK_OK);
    assert(hftok_encoding_len(empty_enc) == 0);
    assert(hftok_encoding_ids(empty_enc) == NULL);
    hftok_encoding_free(empty_enc);

    /* Encode + decode with multibyte UTF-8 & emoji */
    const char *msg = "Hello, caf\xC3\xA9 \xF0\x9F\x9A\x80 world!";
    hftok_input_t input = { str_from_cstr(msg), { NULL, 0 } };
    hftok_encoding_t *enc = NULL;
    assert(hftok_tokenizer_encode(tok, input, NULL, &enc, &err) == HFTOK_OK);
    size_t n_ids = hftok_encoding_len(enc);
    const uint32_t *ids = hftok_encoding_ids(enc);
    assert(n_ids > 0 && ids != NULL);

    hftok_string_t decoded = { NULL, 0 };
    assert(hftok_tokenizer_decode(tok, ids, n_ids, true, &decoded, &err) == HFTOK_OK);
    assert(decoded.len == strlen(msg));
    assert(strcmp(decoded.data, msg) == 0);
    hftok_string_free(&decoded);

    /* Decode empty ids {NULL, 0} */
    assert(hftok_tokenizer_decode(tok, NULL, 0, true, &decoded, &err) == HFTOK_OK);
    assert(decoded.data != NULL && decoded.len == 0 && decoded.data[0] == '\0');
    hftok_string_free(&decoded);

    /* Streaming decode token-by-token (handles multi-token emoji UTF-8 cleanly) */
    hftok_decode_stream_t *stream = NULL;
    assert(hftok_decode_stream_new(NULL, 0, true, &stream, &err) == HFTOK_OK);
    char assembled[256];
    size_t pos = 0;
    size_t none_steps = 0;
    for (size_t i = 0; i < n_ids; ++i) {
        hftok_string_t chunk = { NULL, 0 };
        assert(hftok_decode_stream_step(stream, tok, &ids[i], 1, &chunk, &err) == HFTOK_OK);
        if (chunk.data == NULL) {
            assert(chunk.len == 0);
            none_steps++;
        } else {
            assert(pos + chunk.len < sizeof(assembled));
            memcpy(assembled + pos, chunk.data, chunk.len);
            pos += chunk.len;
            hftok_string_free(&chunk);
        }
    }
    assembled[pos] = '\0';
    assert(none_steps > 0); /* emoji splits across >1 GPT-2 tokens */
    assert(strcmp(assembled, msg) == 0);
    hftok_decode_stream_free(stream);

    hftok_encoding_free(enc);
    hftok_tokenizer_free(tok);
}

static void test_bert_batch_padding_truncation(const char *bert_path) {
    hftok_tokenizer_t *tok = NULL;
    hftok_error_t *err = NULL;
    assert(hftok_tokenizer_from_file(str_from_cstr(bert_path), &tok, &err) == HFTOK_OK);

    /* Batch with mixed single and pair + BatchLongest padding to multiple of 4 */
    hftok_encode_options_t *opts = hftok_encode_options_new();
    assert(hftok_encode_options_set_padding(
               opts, HFTOK_PADDING_BATCH_LONGEST, 0, HFTOK_DIRECTION_RIGHT, 0, 0, 4) == HFTOK_OK);

    hftok_input_t batch_in[3] = {
        { HFTOK_STR_LIT("Hi"), { NULL, 0 } },
        { HFTOK_STR_LIT("Hello world"), HFTOK_STR_LIT("How are you today?") },
        { HFTOK_STR_LIT("Short"), { "", 0 } }, /* explicit empty second sequence = pair */
    };
    hftok_encoding_batch_t *batch = NULL;
    assert(hftok_tokenizer_encode_batch(tok, batch_in, 3, opts, &batch, &err) == HFTOK_OK);
    assert(hftok_encoding_batch_len(batch) == 3);
    assert(hftok_encoding_batch_get(batch, 3) == NULL);

    size_t len0 = hftok_encoding_len(hftok_encoding_batch_get(batch, 0));
    size_t len1 = hftok_encoding_len(hftok_encoding_batch_get(batch, 1));
    size_t len2 = hftok_encoding_len(hftok_encoding_batch_get(batch, 2));
    assert(len0 == len1 && len1 == len2);
    assert(len0 % 4 == 0);
    assert(hftok_encoding_attention_mask(hftok_encoding_batch_get(batch, 0)) != NULL);
    assert(hftok_encoding_type_ids(hftok_encoding_batch_get(batch, 1)) != NULL);
    hftok_encoding_batch_free(batch);

    /* Truncation: OnlySecond on single input -> HFTOK_ERR_TRUNCATION */
    assert(hftok_encode_options_set_padding_off(opts) == HFTOK_OK);
    assert(hftok_encode_options_set_truncation(
               opts, 4, HFTOK_TRUNCATION_ONLY_SECOND, HFTOK_DIRECTION_RIGHT) == HFTOK_OK);
    hftok_encoding_t *enc = NULL;
    hftok_input_t long_single = {
        HFTOK_STR_LIT("one two three four five six seven eight nine ten"),
        { NULL, 0 },
    };
    assert(hftok_tokenizer_encode(tok, long_single, opts, &enc, &err) == HFTOK_ERR_TRUNCATION);
    assert(enc == NULL);
    assert(hftok_error_code(err) == HFTOK_ERR_TRUNCATION);
    hftok_error_free(err);

    /* Truncation: LongestFirst caps length at 5 */
    assert(hftok_encode_options_set_truncation(
               opts, 5, HFTOK_TRUNCATION_LONGEST_FIRST, HFTOK_DIRECTION_LEFT) == HFTOK_OK);
    assert(hftok_tokenizer_encode(tok, long_single, opts, &enc, &err) == HFTOK_OK);
    assert(hftok_encoding_len(enc) == 5);
    hftok_encoding_free(enc);

    /* add_special_tokens = false omits [CLS] and [SEP] */
    assert(hftok_encode_options_set_truncation_off(opts) == HFTOK_OK);
    assert(hftok_encode_options_set_add_special_tokens(opts, false) == HFTOK_OK);
    hftok_input_t hello = { HFTOK_STR_LIT("hello"), { NULL, 0 } };
    assert(hftok_tokenizer_encode(tok, hello, opts, &enc, &err) == HFTOK_OK);
    assert(hftok_encoding_len(enc) == 1);
    hftok_encoding_free(enc);

    hftok_encode_options_free(opts);
    hftok_tokenizer_free(tok);
}

typedef struct {
    const hftok_tokenizer_t *tok;
    const hftok_encode_options_t *opts;
} worker_ctx_t;

static void *worker_thread(void *arg) {
    worker_ctx_t *ctx = (worker_ctx_t *)arg;
    hftok_input_t input = { HFTOK_STR_LIT("Concurrent tokenization across threads!"), { NULL, 0 } };
    for (int i = 0; i < 50; ++i) {
        hftok_encoding_t *enc = NULL;
        hftok_status_t st = hftok_tokenizer_encode(ctx->tok, input, ctx->opts, &enc, NULL);
        assert(st == HFTOK_OK);
        assert(hftok_encoding_len(enc) > 0);
        hftok_encoding_free(enc);
    }
    return NULL;
}

static void test_clone_and_multithreading(const char *gpt2_path) {
    hftok_tokenizer_t *tok = NULL;
    assert(hftok_tokenizer_from_file(str_from_cstr(gpt2_path), &tok, NULL) == HFTOK_OK);

    hftok_tokenizer_t *cloned = hftok_tokenizer_clone(tok);
    assert(cloned != NULL);
    /* Original can be freed while clone remains valid. */
    hftok_tokenizer_free(tok);

    hftok_encode_options_t *opts = hftok_encode_options_new();
    worker_ctx_t ctx = { cloned, opts };

    pthread_t threads[4];
    for (int i = 0; i < 4; ++i) {
        assert(pthread_create(&threads[i], NULL, worker_thread, &ctx) == 0);
    }
    for (int i = 0; i < 4; ++i) {
        assert(pthread_join(threads[i], NULL) == 0);
    }

    assert(hftok_set_num_threads(2) == HFTOK_OK);
    assert(hftok_set_num_threads(0) == HFTOK_OK);

    hftok_encode_options_free(opts);
    hftok_tokenizer_free(cloned);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const char *gpt2_path = argv[1];
    const char *bert_path = argv[2];

    test_version_and_null_safety();
    test_errors_and_defensive_out_zeroing();
    test_gpt2_roundtrip_and_streaming(gpt2_path);
    test_bert_batch_padding_truncation(bert_path);
    test_clone_and_multithreading(gpt2_path);

    printf("All C99 API tests passed!\n");
    return 0;
}
