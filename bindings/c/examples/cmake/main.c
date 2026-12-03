#include <tokenizers.h>

#include <stdio.h>
#include <string.h>

static hftok_str_t cstr(const char *s) {
    hftok_str_t out = { s, s ? strlen(s) : 0 };
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <path/to/tokenizer.json>\n", argv[0]);
        return 1;
    }

    hftok_tokenizer_t *tok = NULL;
    hftok_encoding_t *enc = NULL;
    hftok_string_t decoded = { NULL, 0 };
    hftok_error_t *err = NULL;

    if (hftok_tokenizer_from_file(cstr(argv[1]), &tok, &err) != HFTOK_OK) {
        fprintf(stderr, "Load failed: %s\n", hftok_error_message(err));
        hftok_error_free(err);
        return 1;
    }

    const char *text = "Built and linked with CMake!";
    hftok_input_t input = { cstr(text), { NULL, 0 } };
    if (hftok_tokenizer_encode(tok, input, NULL, &enc, &err) == HFTOK_OK &&
        hftok_tokenizer_decode(
            tok, hftok_encoding_ids(enc), hftok_encoding_len(enc), true, &decoded, &err) ==
            HFTOK_OK) {
        printf("CMake example (%zu tokens): %s\n", hftok_encoding_len(enc), decoded.data);
    } else {
        fprintf(stderr, "Error: %s\n", hftok_error_message(err));
    }

    hftok_string_free(&decoded);
    hftok_encoding_free(enc);
    hftok_tokenizer_free(tok);
    hftok_error_free(err);
    return err ? 1 : 0;
}
