import Foundation
import Testing
import Tokenizers

@Test func savedSettingsAndSpecialTokens() throws {
    let json = """
        {"version":"2.0",
         "model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"hello":1,"world":2}},
         "pre_tokenizer":{"type":"WhitespaceSplit"},
         "added_tokens":[{"id":3,"content":"<s>","special":true,"normalized":false,
                          "single_word":false,"lstrip":false,"rstrip":false,"control":false}],
         "post_processor":{"type":"TemplateProcessing","single":[{"ids":[3]},{"seq":"A"}],
                           "pair":[{"seq":"A"},{"seq":"B","type_id":1}]},
         "padding":{"strategy":{"Fixed":3},"direction":"Right","pad_id":3,"pad_token":"<s>",
                    "pad_type_id":0,"pad_to_multiple_of":null},
         "truncation":{"max_length":3,"strategy":"LongestFirst","stride":0}}
        """
    let tokenizer = try Tokenizer(data: Data(json.utf8))
    #expect(try tokenizer.encode("") == [3, 3, 3])
    #expect(try tokenizer.encode("hello") == [3, 1, 3])
    let ids = try tokenizer.encode("hello world hello")
    #expect(ids == [3, 1, 2])
    #expect(try tokenizer.decode(ids) == "hello world")
}

@Test func regexReplaceAndSplit() throws {
    let json = """
        {"version":"2.0",
         "model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"item":1,"number":2}},
         "normalizer":{"type":"Replace","pattern":{"Regex":"[0-9]+"},"content":"number"},
         "pre_tokenizer":{"type":"Split","pattern":{"Regex":"[, ]+"},"behavior":"Removed","invert":false}}
        """
    let tokenizer = try Tokenizer(data: Data(json.utf8))
    #expect(try tokenizer.encode("item, 42") == [1, 2])
}

@Test func unicodeScripts() throws {
    let json = """
        {"version":"2.0",
         "model":{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"hello":1,"世界":2}},
         "pre_tokenizer":{"type":"UnicodeScripts"}}
        """
    let tokenizer = try Tokenizer(data: Data(json.utf8))
    #expect(try tokenizer.encode("hello世界") == [1, 2])
}

@Test func byteLevelRoundTrip() throws {
    // The byte alphabet maps C3 A9 to two separate tokens and 00 to Ā.
    let json = #"""
        {"version":"2.0","model":{"type":"BPE","byte_level":true,
          "vocab":{"Ã":0,"©":1,"Ā":2,"x":3},"merges":[]}}
        """#
    let tokenizer = try Tokenizer(data: Data(json.utf8))
    let ids = try tokenizer.encode("é\0x")
    #expect(ids == [0, 1, 2, 3])
    #expect(try tokenizer.decode(ids) == "é\0x")
    #expect(try tokenizer.encode("").isEmpty)
    #expect(try tokenizer.decode([]).isEmpty)
}

@Test func resultsSurviveSubsequentCalls() throws {
    // The missing unknown token makes encoding fail on an out-of-vocabulary word.
    let json = #"""
        {"version":"2.0","pre_tokenizer":{"type":"WhitespaceSplit"},
         "model":{"type":"WordLevel","unk_token":"?","vocab":{"hello":1,"world":2147483648}}}
        """#
    let tokenizer = try Tokenizer(data: Data(json.utf8))
    let ids = try tokenizer.encode("hello world hello")
    let text = try tokenizer.decode(ids)
    #expect(throws: (any Error).self) { try tokenizer.encode("hello unknown") }
    #expect(try tokenizer.decode(tokenizer.encode("world")) == "world")
    #expect(ids == [1, 2_147_483_648, 1])
    #expect(text == "hello world hello")
}

@Test func invalidTokenizerThrows() {
    #expect(throws: (any Error).self) { try Tokenizer(data: Data("{}".utf8)) }
    #expect(throws: (any Error).self) { try Tokenizer(data: Data()) }
    #expect {
        try Tokenizer(data: Data([0xFF]))
    } throws: { error in
        error.localizedDescription.contains("UTF-8")
    }
}
