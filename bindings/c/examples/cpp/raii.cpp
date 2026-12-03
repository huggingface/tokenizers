// Modern C++17 example wrapping `tokenizers.h` in zero-overhead RAII handles
// (`std::unique_ptr` custom deleters) + `std::string_view` zero-copy slices.
//
// Build (from bindings/c/):
//   c++ -std=c++17 -Wall -Wextra -Iinclude examples/cpp/raii.cpp \
//       -Ltarget/release -Wl,-rpath,$(pwd)/target/release -ltokenizers -o raii
//
// Run:
//   ./raii data/gpt2.json

#include <tokenizers.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace hftok {

template <auto FreeFn>
struct Deleter {
    template <typename T>
    void operator()(T *ptr) const noexcept {
        FreeFn(ptr);
    }
};

using TokenizerPtr = std::unique_ptr<hftok_tokenizer_t, Deleter<hftok_tokenizer_free>>;
using EncodingPtr = std::unique_ptr<hftok_encoding_t, Deleter<hftok_encoding_free>>;
using BatchPtr = std::unique_ptr<hftok_encoding_batch_t, Deleter<hftok_encoding_batch_free>>;
using EncodeOptsPtr = std::unique_ptr<hftok_encode_options_t, Deleter<hftok_encode_options_free>>;
using StreamPtr = std::unique_ptr<hftok_decode_stream_t, Deleter<hftok_decode_stream_free>>;
using ErrorPtr = std::unique_ptr<hftok_error_t, Deleter<hftok_error_free>>;

struct OwnedString {
    hftok_string_t raw{ nullptr, 0 };
    OwnedString() = default;
    ~OwnedString() { hftok_string_free(&raw); }
    OwnedString(const OwnedString &) = delete;
    OwnedString &operator=(const OwnedString &) = delete;

    std::string_view view() const noexcept {
        return raw.data ? std::string_view(raw.data, raw.len) : std::string_view{};
    }
    explicit operator bool() const noexcept { return raw.data != nullptr; }
};

inline hftok_str_t slice(std::string_view sv) noexcept {
    return hftok_str_t{ sv.data(), sv.size() };
}

inline void check(hftok_status_t status, hftok_error_t *raw_err) {
    ErrorPtr err(raw_err);
    if (status != HFTOK_OK) {
        throw std::runtime_error(
            std::string("tokenizers error (") + std::to_string(status) + "): " +
            hftok_error_message(err.get()));
    }
}

} // namespace hftok

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path/to/tokenizer.json>\n";
        return 1;
    }

    try {
        hftok_tokenizer_t *raw_tok = nullptr;
        hftok_error_t *raw_err = nullptr;
        hftok::check(hftok_tokenizer_from_file(hftok::slice(argv[1]), &raw_tok, &raw_err), raw_err);
        hftok::TokenizerPtr tok(raw_tok);

        // Batch encode with reusable options
        hftok::EncodeOptsPtr opts(hftok_encode_options_new());
        hftok_encode_options_set_truncation(
            opts.get(), 32, HFTOK_TRUNCATION_LONGEST_FIRST, HFTOK_DIRECTION_RIGHT);

        std::vector<std::string_view> prompts = {
            "Hello from C++17!",
            "Streaming UTF-8: caf\xC3\xA9 \xF0\x9F\x9A\x80",
        };
        std::vector<hftok_input_t> inputs;
        inputs.reserve(prompts.size());
        for (auto p : prompts) {
            inputs.push_back(hftok_input_t{ hftok::slice(p), hftok_str_t{ nullptr, 0 } });
        }

        hftok_encoding_batch_t *raw_batch = nullptr;
        hftok::check(
            hftok_tokenizer_encode_batch(
                tok.get(), inputs.data(), inputs.size(), opts.get(), &raw_batch, &raw_err),
            raw_err);
        hftok::BatchPtr batch(raw_batch);

        for (size_t i = 0; i < hftok_encoding_batch_len(batch.get()); ++i) {
            const hftok_encoding_t *enc = hftok_encoding_batch_get(batch.get(), i);
            size_t len = hftok_encoding_len(enc);
            const uint32_t *ids = hftok_encoding_ids(enc);

            // Stream-decode token by token back to text
            hftok_decode_stream_t *raw_stream = nullptr;
            hftok::check(hftok_decode_stream_new(nullptr, 0, true, &raw_stream, &raw_err), raw_err);
            hftok::StreamPtr stream(raw_stream);

            std::string rebuilt;
            for (size_t j = 0; j < len; ++j) {
                hftok::OwnedString chunk;
                hftok::check(
                    hftok_decode_stream_step(
                        stream.get(), tok.get(), &ids[j], 1, &chunk.raw, &raw_err),
                    raw_err);
                if (chunk) {
                    rebuilt.append(chunk.view());
                }
            }
            std::cout << "[" << i << "] " << len << " tokens -> \"" << rebuilt << "\"\n";
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }

    return 0;
}
