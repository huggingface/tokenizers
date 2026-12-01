import pytest

from tokenizers import Padding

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
    default = bert.encode(("Café tokenizers", "World"))
    assert default.offsets is None
    assert default.word_ids is None
    assert default.sequence_ids is None
    assert default.char_to_token(0) is None

    padding = Padding(length=10, pad_id=bert.token_to_id("[PAD]"))
    encoding = bert.encode_batch([("Café tokenizers", "World")], return_offsets=True, padding=padding)[0]

    # [CLS] cafe tok ##eni ##zer ##s [SEP] world [SEP] [PAD]
    assert encoding.offsets[1:3] == [(0, 4), (5, 8)]
    assert encoding.word_ids[2:6] == [1, 1, 1, 1]
    assert encoding.sequence_ids == [None, 0, 0, 0, 0, 0, None, 1, None, None]
    assert encoding.char_to_token(5) == 2
    assert encoding.char_to_token(1, sequence_index=1) == 7
    assert encoding.char_to_word(5) == 1
    assert encoding.char_to_word(1, sequence_index=1) == 0
    assert encoding.token_to_chars(7) == (0, 5)
    assert encoding.token_to_chars(9) is None
    assert encoding.token_to_word(2) == 1
    assert encoding.token_to_word(0) is None
    assert encoding.token_to_sequence(7) == 1
    assert encoding.token_to_sequence(9) is None
    assert encoding.word_to_tokens(1) == (2, 6)
    assert encoding.word_to_chars(1) == (5, 15)
    assert encoding.word_to_chars(0, sequence_index=1) == (0, 5)
