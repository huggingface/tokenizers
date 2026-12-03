/*
 * Batch encoding, sequence pairs, padding, and truncation with a reusable
 * opaque `hftok_encode_options_t` handle.
 *
 * Run:
 *   ./batch_and_options data/bert-base-uncased.json
 */

#include <tokenizers.h>

#include <stdio.h>
#include <string.h>

#define HFTOK_STR(lit) ((hftok_str_t){ (lit), sizeof(lit) - 1 })

static hftok_str_t cstr(const char *s) {
    hftok_str_t out = { s, s ? strlen(s) : 0 };
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <path/to/bert-base-uncased.json>\n", argv[0]);
        return 1;
    }

    int exit_code = 1;
    hftok_tokenizer_t *tok = NULL;
    hftok_encode_options_t *opts = NULL;
    hftok_encoding_batch_t *batch = NULL;
    hftok_error_t *err = NULL;

    /* Optionally tune the background batch thread pool (0 = hardware default). */
    hftok_set_num_threads(0);

    hftok_status_t st = hftok_tokenizer_from_file(cstr(argv[1]), &tok, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Failed to load tokenizer (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    /* Configure options once and reuse across calls. */
    opts = hftok_encode_options_new();
    hftok_encode_options_set_truncation(
        opts, 16, HFTOK_TRUNCATION_LONGEST_FIRST, HFTOK_DIRECTION_RIGHT);
    hftok_encode_options_set_padding(
        opts, HFTOK_PADDING_BATCH_LONGEST, 0, HFTOK_DIRECTION_RIGHT, 0, 0, 4);

    hftok_input_t inputs[3] = {
        { HFTOK_STR("Short sentence."), { NULL, 0 } },
        { HFTOK_STR("What is a tokenizer?"), HFTOK_STR("It splits text into token IDs.") },
        { HFTOK_STR("A longer sequence that will be truncated at sixteen tokens total."), { NULL, 0 } },
    };

    st = hftok_tokenizer_encode_batch(tok, inputs, 3, opts, &batch, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Batch encode failed (%d): %s\n", st, hftok_error_message(err));
        goto cleanup;
    }

    size_t count = hftok_encoding_batch_len(batch);
    for (size_t i = 0; i < count; ++i) {
        const hftok_encoding_t *enc = hftok_encoding_batch_get(batch, i);
        size_t len = hftok_encoding_len(enc);
        const uint32_t *ids = hftok_encoding_ids(enc);
        const uint8_t *type_ids = hftok_encoding_type_ids(enc);
        const uint8_t *mask = hftok_encoding_attention_mask(enc);

        printf("Item %zu (len=%zu):\n  ids:      ", i, len);
        for (size_t j = 0; j < len; ++j) printf("%u ", ids[j]);
        printf("\n  type_ids: ");
        for (size_t j = 0; j < len; ++j) printf("%u ", type_ids ? type_ids[j] : 0u);
        printf("\n  mask:     ");
        for (size_t j = 0; j < len; ++j) printf("%u ", mask ? mask[j] : 1u);
        printf("\n");
    }

    exit_code = 0;

cleanup:
    hftok_encoding_batch_free(batch);
    hftok_encode_options_free(opts);
    hftok_tokenizer_free(tok);
    hftok_error_free(err);
    return exit_code;
}
