// Zig example consuming `libtokenizers` via `b.addTranslateC` (`@import("tokenizers")`).
//
// Build & run (from bindings/c/examples/zig/):
//   zig build run -- ../../data/gpt2.json
//   zig build run -Dlib_dir=../../target/debug -- ../../data/gpt2.json

const std = @import("std");
const c = @import("tokenizers");

const Error = error{
    InvalidArg,
    InvalidUtf8,
    Io,
    Parse,
    Unsupported,
    NotFound,
    Truncation,
    DecodeStream,
    Internal,
};

fn statusToError(st: c.hftok_status_t) Error!void {
    return switch (st) {
        c.HFTOK_OK => {},
        c.HFTOK_ERR_INVALID_ARG => error.InvalidArg,
        c.HFTOK_ERR_INVALID_UTF8 => error.InvalidUtf8,
        c.HFTOK_ERR_IO => error.Io,
        c.HFTOK_ERR_PARSE => error.Parse,
        c.HFTOK_ERR_UNSUPPORTED => error.Unsupported,
        c.HFTOK_ERR_NOT_FOUND => error.NotFound,
        c.HFTOK_ERR_TRUNCATION => error.Truncation,
        c.HFTOK_ERR_DECODE_STREAM => error.DecodeStream,
        else => error.Internal,
    };
}

fn cStr(s: []const u8) c.hftok_str_t {
    return .{ .data = s.ptr, .len = s.len };
}

pub fn main(init: std.process.Init.Minimal) !void {
    var args = init.args.iterate();
    const prog = args.next() orelse "tokenizers_zig_example";
    const path = args.next() orelse {
        std.debug.print("Usage: {s} <path/to/tokenizer.json>\n", .{prog});
        return;
    };

    var err: ?*c.hftok_error_t = null;
    defer c.hftok_error_free(err);

    // 1. Load tokenizer from file
    var tok: ?*c.hftok_tokenizer_t = null;
    statusToError(c.hftok_tokenizer_from_file(cStr(path), &tok, &err)) catch |e| {
        std.debug.print("Load failed ({s}): {s}\n", .{ @errorName(e), std.mem.span(c.hftok_error_message(err)) });
        return e;
    };
    defer c.hftok_tokenizer_free(tok);

    std.debug.print("libtokenizers {s} (vocab={d})\n", .{
        std.mem.span(c.hftok_version()),
        c.hftok_tokenizer_vocab_size(tok, true),
    });

    // 2. Zero-copy slice encode
    const text = "Hello from Zig! caf\xC3\xA9 \xF0\x9F\x9A\x80";
    const input: c.hftok_input_t = .{
        .first = cStr(text),
        .second = .{ .data = null, .len = 0 },
    };
    var enc: ?*c.hftok_encoding_t = null;
    try statusToError(c.hftok_tokenizer_encode(tok, input, null, &enc, &err));
    defer c.hftok_encoding_free(enc);

    const len = c.hftok_encoding_len(enc);
    const ids = c.hftok_encoding_ids(enc)[0..len];
    std.debug.print("Encoded {d} tokens: {any}\n", .{ len, ids });

    // 3. Streaming decode token-by-token
    var stream: ?*c.hftok_decode_stream_t = null;
    try statusToError(c.hftok_decode_stream_new(null, 0, true, &stream, &err));
    defer c.hftok_decode_stream_free(stream);

    std.debug.print("Streamed: ", .{});
    for (ids) |id| {
        var chunk: c.hftok_string_t = .{ .data = null, .len = 0 };
        defer c.hftok_string_free(&chunk);
        try statusToError(c.hftok_decode_stream_step(stream, tok, &id, 1, &chunk, &err));
        if (chunk.data) |ptr| {
            std.debug.print("{s}", .{ptr[0..chunk.len]});
        }
    }
    std.debug.print("\n", .{});
}
