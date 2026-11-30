"""`Tokenizer.from_sentencepiece` must encode exactly like `SentencePieceProcessor.encode`.

The vocabulary and merges are a tiny BPE model trained by SentencePiece 0.2.1 with
`--model_type=bpe --normalization_rule_name=identity`. The merges come from the piece scores, as
`convert_slow_tokenizer.build_tokenizer_from_spm_proto` derives them. Every id list is
`SentencePieceProcessor.encode(text)` on that model, or on each chunk between added tokens.
"""

import pytest

from tokenizers import AddedToken, Tokenizer, models

# fmt: off
VOCAB = {
    "<unk>": 0, "▁a": 1, "▁b": 2, "▁c": 3, "▁ab": 4, "▁bc": 5, "▁ca": 6, "▁aa": 7,
    "▁bb": 8, "▁cc": 9, "▁abc": 10, "▁bca": 11, "▁cab": 12, "aa": 13, "ab": 14,
    "bb": 15, "bc": 16, "ca": 17, "cc": 18, "▁": 19, "a": 20, "b": 21, "c": 22,
}
MERGES = [
    ("▁", "a"), ("▁", "b"), ("▁", "c"), ("▁", "ab"), ("▁a", "b"), ("▁", "bc"),
    ("▁b", "c"), ("▁", "ca"), ("▁c", "a"), ("▁", "aa"), ("▁a", "a"), ("▁", "bb"),
    ("▁b", "b"), ("▁", "cc"), ("▁c", "c"), ("▁a", "bc"), ("▁ab", "c"), ("▁b", "ca"),
    ("▁bc", "a"), ("▁c", "ab"), ("▁ca", "b"), ("a", "a"), ("a", "b"), ("b", "b"),
    ("b", "c"), ("c", "a"), ("c", "c"),
]

# (remove_extra_whitespaces, text, SentencePiece's ids). The model has add_dummy_prefix on.
CASES = [
    # The dummy prefix goes in front of a text that already opens with the delimiter.
    (True,  "▁aa",        [19, 7]),
    (True,  "▁",          []),
    # The trailing strip also takes a delimiter the text itself carried.
    (True,  "a▁",         [1]),
    (True,  "aa bb cc",   [7, 8, 9]),
    (True,  "",           []),
    # Only spaces count as whitespace: a tab or a newline stays, and has no piece of its own.
    (True,  "aa\tbb  cc", [7, 0, 15, 9]),
    (True,  "aa\nbb",     [7, 0, 15]),
    (True,  " aa bb",     [7, 8]),
    (True,  "   aa   ",   [7]),
    (True,  "  ",         []),
    (True,  "a  b",       [1, 2]),

    (False, " aa bb",     [19, 7, 8]),
    (False, "   aa   ",   [19, 19, 19, 7, 19, 19, 19]),
    (False, "  ",         [19, 19, 19]),
    (False, "a  b",       [1, 19, 2]),
    (False, "a▁",         [1, 19]),
    (False, "▁",          [19, 19]),
    (False, "aa\tbb  cc", [7, 0, 15, 19, 9]),

    # Each chunk between added tokens is normalized on its own.
    (True,  "aa<s>bb",    [7, 23, 8]),
    (True,  "<s>",        [23]),
    (True,  " aa<s> bb",  [7, 23, 8]),
    (True,  "▁aa<s>▁bb",  [19, 7, 23, 19, 8]),
    # `lstrip` and `rstrip` take the spaces around `</s>` before the chunks are normalized.
    (False, "aa </s> bb", [7, 24, 8]),
    (True,  "aa </s> bb", [7, 24, 8]),
    (False, "cac </s>",   [6, 22, 24]),
    # `single_word` sees the delimiter as a word boundary.
    (True,  "ac </s>",    [25, 24]),
    (True,  "cac </s>",   [6, 22, 24]),
]
# fmt: on


def sentencepiece_tokenizer(add_dummy_prefix, remove_extra_whitespaces):
    model = models.BPE(VOCAB, MERGES, unk_token="<unk>", fuse_unk=True)
    return Tokenizer.from_sentencepiece(
        model,
        add_dummy_prefix=add_dummy_prefix,
        remove_extra_whitespaces=remove_extra_whitespaces,
    )


@pytest.mark.parametrize(("remove_extra_whitespaces", "text", "ids"), CASES)
def test_encodes_like_sentencepiece(remove_extra_whitespaces, text, ids):
    tokenizer = sentencepiece_tokenizer(True, remove_extra_whitespaces)
    tokenizer.add_special_tokens(
        [
            AddedToken("<s>", normalized=False),
            AddedToken("</s>", lstrip=True, rstrip=True, normalized=False),
            AddedToken("ac", single_word=True, normalized=False),
        ]
    )
    assert tokenizer.compile().encode(text).ids == ids


def test_no_dummy_prefix_leaves_the_first_word_bare():
    # SentencePiece normalizes "aa bb" to "aa▁bb" with add_dummy_prefix off.
    tokenizer = sentencepiece_tokenizer(False, True)
    assert tokenizer.compile().encode("aa bb").ids == [13, 8]
