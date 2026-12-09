import json

import pytest

from tokenizers import Padding, Tokenizer

FIELDS = ("ids", "type_ids", "attention_mask")


def test_torch_reads_each_field_as_int64(bert):
    torch = pytest.importorskip("torch")
    encoding = bert.encode("Hello there", padding=Padding(length=8, pad_id=3))

    for field in FIELDS:
        tensor = torch.tensor(getattr(encoding, f"{field}_dlpack"))
        assert tensor.dtype == torch.int64
        assert tensor.tolist() == getattr(encoding, field)


def test_numpy_reads_each_field_as_int64(bert):
    np = pytest.importorskip("numpy")
    encoding = bert.encode("Hello there", padding=Padding(length=8, pad_id=3))

    for field in FIELDS:
        array = np.from_dlpack(getattr(encoding, f"{field}_dlpack"))
        assert array.dtype == np.int64
        assert array.tolist() == getattr(encoding, field)


def test_dlpack_refuses_another_device(bert):
    cuda = (2, 0)

    # The export is a new array in host memory. The reader moves it to another device.
    with pytest.raises(BufferError):
        bert.encode("Hello there").ids_dlpack.__dlpack__(dl_device=cuda)


def test_dlpack_refuses_copy_false(bert):
    # The export widens to int64, so it cannot share the encoding's uint32 buffer.
    with pytest.raises(BufferError):
        bert.encode("Hello there").ids_dlpack.__dlpack__(copy=False)


def test_empty_encoding_exports_an_empty_tensor(gpt2):
    torch = pytest.importorskip("torch")
    ids = torch.tensor(gpt2.encode("").ids_dlpack)

    assert ids.shape == (0,)
    assert ids.dtype == torch.int64


def test_equality_ignores_which_fields_were_read(bert):
    read, unread = bert.encode("Hello there"), bert.encode("Hello there")
    read.type_ids, read.attention_mask

    assert read == unread


def test_equality_compares_tokens(bert):
    assert bert.encode("Hello there") != bert.encode("General Kenobi")


def test_alignment_maps_original_characters_in_a_pair(bert):
    pair = ("Café tokenizers", "World")
    assert bert.encode(pair).offsets is None
    encoding = bert.encode_batch([pair], return_offsets=True)[0]

    # [CLS] cafe tok ##eni ##zer ##s [SEP] world [SEP]
    assert encoding.offsets[1:3] == [(0, 4), (5, 8)]
    assert encoding.word_ids[2:6] == [1, 1, 1, 1]
    assert encoding.char_to_token(1, sequence_index=1) == 7
    assert encoding.token_to_chars(2) == (5, 8)
    assert encoding.word_to_tokens(1) == (2, 6)


@pytest.mark.parametrize(("prepend", "last_id"), [("first", 2), ("always", 4)])
def test_alignment_applies_piece_normalization_after_added_tokens(prepend, last_id):
    config = {
        "version": "2.0",
        "normalizer": {"type": "Lowercase"},
        "piece_normalizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "prepend": prepend,
            "whitespace_match": "only_space",
        },
        "model": {
            "type": "WordLevel",
            "unk_token": "[UNK]",
            "vocab": {"[UNK]": 0, "▁i\u0307": 1, "ü": 2, "<tag>": 3, "▁ü": 4},
        },
        "added_tokens": [
            {
                "id": 3,
                "content": "<tag>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": True,
            }
        ],
    }
    tokenizer = Tokenizer.from_str(json.dumps(config)).compile()
    aligned = tokenizer.encode("İ<TAG>Ü", return_offsets=True)
    assert aligned.ids == tokenizer.encode("İ<TAG>Ü").ids == [1, 3, last_id]
    assert aligned.offsets == [(0, 1), (1, 6), (6, 7)]
    assert aligned.word_ids == [0, 1, 2]


@pytest.mark.parametrize(
    ("use_regex", "individual_digits", "remove_ascii_digits", "word_ids", "numeric_span"),
    [
        (False, False, False, [0, 1, 1, 1, 2], (1, 4)),
        (True, False, False, [0, 1, 2, 2, 3], (1, 2)),
        (False, True, False, [0, 1, 2, 3, 4], (1, 2)),
        (False, False, True, [0, 1, 2], (1, 2)),
    ],
)
def test_alignment_preserves_byte_level_digit_boundaries(
    use_regex, individual_digits, remove_ascii_digits, word_ids, numeric_span
):
    pretokenizers = [
        {"type": "ByteLevel", "use_regex": use_regex, "trim_offsets": True, "add_prefix_space": False},
        {"type": "Digits", "individual_digits": individual_digits},
    ]
    if remove_ascii_digits:
        pretokenizers.append({"type": "Split", "pattern": {"Regex": "[0-9]"}, "behavior": "Removed"})
    # ByteLevel maps β to Î². Digits sees ² as numeric and can group it with the ASCII digits.
    config = {
        "model": {"type": "BPE", "vocab": {"Î": 0, "²": 1, "1": 2, "2": 3, "x": 4}, "merges": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pretokenizers},
    }
    spec = Tokenizer.from_str(json.dumps(config))
    ids = [0, 1, 4] if remove_ascii_digits else [0, 1, 2, 3, 4]
    offsets = [(0, 1), (0, 1), (3, 4)] if remove_ascii_digits else [(0, 1), (0, 1), (1, 2), (2, 3), (3, 4)]
    tokenizer = Tokenizer.from_str(spec.to_str()).compile()
    aligned = tokenizer.encode("β12x", return_offsets=True)
    assert aligned.ids == tokenizer.encode("β12x").ids == ids
    assert aligned.offsets == offsets
    assert aligned.word_ids == word_ids
    assert aligned.word_to_tokens(1) == numeric_span


@pytest.mark.parametrize("model_type", ["WordLevel", "WordPiece"])
def test_trim_uses_the_matched_spelling_when_tokens_share_an_id(model_type):
    model = {
        "type": model_type,
        "unk_token": "[UNK]",
        "vocab": {"[UNK]": 0, " a": 1, "a ": 1, "a": 2, " b": 3, "b ": 3, " x": 0},
    }
    if model_type == "WordPiece":
        model.update(continuing_subword_prefix=" ", max_input_chars_per_word=2)
    config = {
        "model": model,
        "post_processor": {"type": "ByteLevel", "trim_offsets": True, "add_prefix_space": False},
    }
    tokenizer = Tokenizer.from_str(json.dumps(config)).compile()

    for text, offset in [(" a", (1, 2)), ("a ", (0, 1)), (" x", (1, 2)), ("ay", (0, 2)), ("xyz", (0, 3))]:
        assert tokenizer.encode(text, return_offsets=True).token_to_chars(0) == offset, text
    if model_type == "WordPiece":
        assert tokenizer.encode("ab", return_offsets=True).offsets == [(0, 1), (2, 2)]


@pytest.mark.parametrize("processor_type", ["BertProcessing", "RobertaProcessing"])
def test_byte_level_after_a_legacy_frame_assigns_its_special_tokens_to_sequences(processor_type):
    processor = {"type": processor_type, "cls": ["<s>", 3], "sep": ["</s>", 4]}
    if processor_type == "RobertaProcessing":
        processor.update(trim_offsets=False, add_prefix_space=False)
    config = {
        "model": {
            "type": "WordLevel",
            "unk_token": "[UNK]",
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "<s>": 3, "</s>": 4},
        },
        "post_processor": processor,
    }
    pair = ("hello", "world")
    standalone = Tokenizer.from_str(json.dumps(config)).compile()
    assert standalone.encode(pair, return_offsets=True).token_to_chars(0) is None

    for trim, prefix in [(False, False), (True, False), (True, True)]:
        config["post_processor"] = {
            "type": "Sequence",
            "processors": [processor, {"type": "ByteLevel", "trim_offsets": trim, "add_prefix_space": prefix}],
        }
        tokenizer = Tokenizer.from_str(json.dumps(config)).compile()
        encoding = tokenizer.encode(pair, return_offsets=True, padding=Padding(length=8, pad_id=5))
        for token, token_id in enumerate(encoding.ids):
            if token_id in (3, 4):
                assert encoding.token_to_chars(token) == (0, 0)
            elif token_id == 5:
                assert encoding.token_to_chars(token) is None
        assert encoding.char_to_token(0) == 1
        assert encoding.char_to_token(0, sequence_index=1) == encoding.ids.index(2)
        assert tokenizer.encode(pair, return_offsets=True, add_special_tokens=False).offsets == [(0, 5), (0, 5)]
