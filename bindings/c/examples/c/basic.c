/*
 * Basic C99 example: load a tokenizer (from a local file or from the Hugging Face Hub
 * with `--pretrained`), encode text, inspect vocabulary lookups, and decode back to text.
 *
 * Build (from bindings/c/):
 *   cc -std=c99 -Wall -Wextra -Iinclude examples/c/basic.c \
 *      -Ltarget/release -Wl,-rpath,$(pwd)/target/release -ltokenizers -o basic
 *
 * Run:
 *   ./basic data/gpt2.json
 *   ./basic --pretrained openai-community/gpt2
 */

#include <tokenizers.h>

#include <stdio.h>
#include <string.h>

static hftok_str_t cstr(const char *s) {
    hftok_str_t out = { s, s ? strlen(s) : 0 };
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n  %s <path/to/tokenizer.json>\n  %s --pretrained <repo_id>\n",
                argv[0], argv[0]);
        return 1;
    }

    int exit_code = 1;
    hftok_tokenizer_t *tok = NULL;
    hftok_encoding_t *enc = NULL;
    hftok_string_t decoded = { NULL, 0 };
    hftok_string_t token_str = { NULL, 0 };
    hftok_error_t *err = NULL;

    printf("libtokenizers %s (ABI v%u)\n", hftok_version(), hftok_abi_version());

    hftok_status_t st;
    if (strcmp(argv[1], "--pretrained") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Missing repo id after --pretrained\n");
            goto cleanup;
        }
        st = hftok_tokenizer_from_pretrained(cstr(argv[2]), NULL, &tok, &err);
    } else {
        st = hftok_tokenizer_from_file(cstr(argv[1]), &tok, &err);
    }
    if (st != HFTOK_OK) {
        fprintf(stderr, "Failed to load tokenizer (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    printf("Vocab size: %zu (base: %zu)\n",
           hftok_tokenizer_vocab_size(tok, true),
           hftok_tokenizer_vocab_size(tok, false));

    const char *text = "Hello, world! Tokenizers v1 from C99.";
    hftok_input_t input = { cstr(text), { NULL, 0 } };
    st = hftok_tokenizer_encode(tok, input, NULL, &enc, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Encode failed (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    size_t n = hftok_encoding_len(enc);
    const uint32_t *ids = hftok_encoding_ids(enc);
    printf("Encoded %zu tokens:\n", n);
    for (size_t i = 0; i < n; ++i) {
        if (hftok_tokenizer_id_to_token(tok, ids[i], &token_str) == HFTOK_OK) {
            printf("  [%zu] id=%u  token=\"%s\"\n", i, ids[i], token_str.data);
            hftok_string_free(&token_str);
        }
    }

    st = hftok_tokenizer_decode(tok, ids, n, true, &decoded, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Decode failed (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }
    printf("Decoded (%zu bytes): %s\n", decoded.len, decoded.data);

    exit_code = 0;

cleanup:
    hftok_string_free(&token_str);
    hftok_string_free(&decoded);
    hftok_encoding_free(enc);
    hftok_tokenizer_free(tok);
    hftok_error_free(err);
    return exit_code;
}
