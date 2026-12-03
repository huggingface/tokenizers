#include "tokenizers.h"

#include <cassert>
#include <cstdio>
#include <string_view>

static hftok_str_t to_hftok_str(std::string_view sv) {
    return hftok_str_t{ sv.data(), sv.size() };
}

int main(int argc, char **argv) {
    assert(argc == 2);

    hftok_tokenizer_t *tok = nullptr;
    hftok_error_t *err = nullptr;
    hftok_status_t st = hftok_tokenizer_from_file(to_hftok_str(argv[1]), &tok, &err);
    assert(st == HFTOK_OK);
    assert(tok != nullptr);

    constexpr std::string_view kText = "Hello from C++17!";
    hftok_input_t input{ to_hftok_str(kText), hftok_str_t{ nullptr, 0 } };
    hftok_encoding_t *enc = nullptr;
    assert(hftok_tokenizer_encode(tok, input, nullptr, &enc, &err) == HFTOK_OK);

    hftok_string_t decoded{ nullptr, 0 };
    assert(hftok_tokenizer_decode(
               tok, hftok_encoding_ids(enc), hftok_encoding_len(enc), true, &decoded, &err) ==
           HFTOK_OK);
    assert(std::string_view(decoded.data, decoded.len) == kText);

    hftok_string_free(&decoded);
    hftok_encoding_free(enc);
    hftok_tokenizer_free(tok);

    std::printf("C++17 smoke test passed!\n");
    return 0;
}
