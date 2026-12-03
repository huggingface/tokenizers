// Swift example calling `libtokenizers` directly via `-import-objc-header include/tokenizers.h`.
//
// Build & run (from bindings/c/):
//   swiftc -import-objc-header include/tokenizers.h examples/swift/main.swift \
//     -Ltarget/release -Xlinker -rpath -Xlinker "$(pwd)/target/release" -ltokenizers -o swift_example
//   ./swift_example data/gpt2.json

import Foundation

func withHftokStr<R>(_ string: String, _ body: (hftok_str_t) throws -> R) rethrows -> R {
    var copy = string
    return try copy.withUTF8 { buf in
        let ptr = buf.baseAddress.map { UnsafeRawPointer($0).assumingMemoryBound(to: CChar.self) }
        return try body(hftok_str_t(data: ptr, len: buf.count))
    }
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: \(CommandLine.arguments[0]) <path/to/tokenizer.json>\n", stderr)
    exit(1)
}

let path = CommandLine.arguments[1]
var tok: OpaquePointer? = nil
var err: OpaquePointer? = nil
defer {
    hftok_tokenizer_free(tok)
    hftok_error_free(err)
}

let loadStatus = withHftokStr(path) { pathSlice in
    hftok_tokenizer_from_file(pathSlice, &tok, &err)
}
guard loadStatus == HFTOK_OK, let tokenizer = tok else {
    let msg = String(cString: hftok_error_message(err))
    fputs("Failed to load tokenizer (\(loadStatus)): \(msg)\n", stderr)
    exit(1)
}

print("libtokenizers \(String(cString: hftok_version())) (vocab=\(hftok_tokenizer_vocab_size(tokenizer, true)))")

let prompt = "Hello from Swift! café 🚀"
var enc: OpaquePointer? = nil
defer { hftok_encoding_free(enc) }

let encStatus = withHftokStr(prompt) { promptSlice in
    let input = hftok_input_t(first: promptSlice, second: hftok_str_t(data: nil, len: 0))
    return hftok_tokenizer_encode(tokenizer, input, nil, &enc, &err)
}
guard encStatus == HFTOK_OK, let encoding = enc else {
    let msg = String(cString: hftok_error_message(err))
    fputs("Encode failed (\(encStatus)): \(msg)\n", stderr)
    exit(1)
}

let count = hftok_encoding_len(encoding)
let idsPtr = hftok_encoding_ids(encoding)!
let ids = Array(UnsafeBufferPointer(start: idsPtr, count: count))
print("Encoded \(count) tokens: \(ids)")

// Streaming decode back to Swift String
var stream: OpaquePointer? = nil
defer { hftok_decode_stream_free(stream) }
guard hftok_decode_stream_new(nil, 0, true, &stream, &err) == HFTOK_OK, let decodeStream = stream else {
    exit(1)
}

var rebuilt = ""
for var id in ids {
    var chunk = hftok_string_t(data: nil, len: 0)
    defer { hftok_string_free(&chunk) }
    guard hftok_decode_stream_step(decodeStream, tokenizer, &id, 1, &chunk, &err) == HFTOK_OK else {
        exit(1)
    }
    if let data = chunk.data {
        let bytes = UnsafeRawBufferPointer(start: data, count: chunk.len)
        rebuilt += String(decoding: bytes, as: UTF8.self)
    }
}
print("Streamed: \(rebuilt)")
