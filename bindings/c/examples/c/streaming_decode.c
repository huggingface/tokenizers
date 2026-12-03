/*
 * Token-by-token streaming detokenization using `hftok_decode_stream_t`.
 *
 * Byte-level BPE tokenizers (such as GPT-2 / Llama / Qwen) split multi-byte UTF-8
 * characters like emojis across multiple tokens. `hftok_decode_stream_step` buffers
 * incomplete sequences (returning `{NULL, 0}`) and emits text as soon as it is valid UTF-8.
 *
 * Run:
 *   ./streaming_decode data/gpt2.json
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
        fprintf(stderr, "Usage: %s <path/to/gpt2.json>\n", argv[0]);
        return 1;
    }

    int exit_code = 1;
    hftok_tokenizer_t *tok = NULL;
    hftok_encoding_t *enc = NULL;
    hftok_decode_stream_t *stream = NULL;
    hftok_error_t *err = NULL;

    hftok_status_t st = hftok_tokenizer_from_file(cstr(argv[1]), &tok, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Failed to load tokenizer (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    /* UTF-8 bytes for: "Streaming caf\xC3\xA9 \xF0\x9F\x9A\x80 tokens!" (café 🚀) */
    const char *text = "Streaming caf\xC3\xA9 \xF0\x9F\x9A\x80 tokens!";
    hftok_input_t input = { cstr(text), { NULL, 0 } };
    st = hftok_tokenizer_encode(tok, input, NULL, &enc, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Encode failed (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    st = hftok_decode_stream_new(NULL, 0, true, &stream, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Stream init failed (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    size_t n = hftok_encoding_len(enc);
    const uint32_t *ids = hftok_encoding_ids(enc);
    printf("Streaming %zu tokens:\n", n);
    for (size_t i = 0; i < n; ++i) {
        hftok_string_t chunk = { NULL, 0 };
        st = hftok_decode_stream_step(stream, tok, &ids[i], 1, &chunk, &err);
        if (st != HFTOK_OK) {
            fprintf(stderr, "\nStream step failed (%d): %s\n", st, hftok_error_message(err));
            goto cleanup;
        }
        if (chunk.data == NULL) {
            printf("  step %zu (id=%u): <buffering incomplete UTF-8>\n", i, ids[i]);
        } else {
            printf("  step %zu (id=%u): \"%.*s\"\n", i, ids[i], (int)chunk.len, chunk.data);
            hftok_string_free(&chunk);
        }
    }

    exit_code = 0;

cleanup:
    hftok_decode_stream_free(stream);
    hftok_encoding_free(enc);
    hftok_tokenizer_free(tok);
    hftok_error_free(err);
    return exit_code;
}
