private import CTokenizers
import Foundation

struct TokenizerError: LocalizedError {
    let errorDescription: String?
}

private func checkedCall<T>(
    _ initial: T,
    _ call: (inout T, inout OpaquePointer?) -> hftok_status_t
) throws -> T {
    var output = initial
    var error: OpaquePointer?
    guard call(&output, &error) == HFTOK_OK else {
        defer { hftok_error_free(error) }
        throw TokenizerError(errorDescription: String(cString: hftok_error_message(error)))
    }
    return output
}

private func checkedCall<T>(
    _ call: (inout T?, inout OpaquePointer?) -> hftok_status_t
) throws -> T {
    guard let output = try checkedCall(nil, call) else {
        throw TokenizerError(errorDescription: "Missing result handle")
    }
    return output
}

public final class Tokenizer: Sendable {
    // Rust verifies Send + Sync for the immutable tokenizer behind this pointer.
    nonisolated(unsafe) private let handle: OpaquePointer

    public init(data: Data) throws {
        handle = try checkedCall { tokenizer, error in
            data.withUnsafeBytes { buffer in
                let bytes = buffer.bindMemory(to: CChar.self)
                let json = hftok_str_t(data: bytes.baseAddress, len: bytes.count)
                return hftok_tokenizer_from_json(json, &tokenizer, &error)
            }
        }
    }

    deinit { hftok_tokenizer_free(handle) }

    public func encode(_ text: String) throws -> [UInt32] {
        let encoding = try checkedCall { encoding, error in
            text.withCString { pointer in
                let first = hftok_str_t(data: pointer, len: text.utf8.count)
                let input = hftok_input_t(first: first, second: .init())
                return hftok_tokenizer_encode(handle, input, nil, &encoding, &error)
            }
        }
        defer { hftok_encoding_free(encoding) }
        let ids = hftok_encoding_ids(encoding)
        return Array(UnsafeBufferPointer(start: ids, count: hftok_encoding_len(encoding)))
    }

    public func decode(_ ids: [UInt32]) throws -> String {
        var text = try checkedCall(hftok_string_t()) { text, error in
            hftok_tokenizer_decode(handle, ids, ids.count, true, &text, &error)
        }
        defer { hftok_string_free(&text) }
        let bytes = UnsafeRawBufferPointer(start: text.data, count: text.len)
        return String(decoding: bytes, as: UTF8.self)
    }
}
