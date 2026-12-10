import pytest

from tokenizers import Tokenizer, decoders, models


@pytest.mark.parametrize(
    "text",
    [
        "Hello there, how are you today?",
        " Hello there",
        "naïve café",
        "日本語",
        "👋🏽",
        "line one\nline two",
        "   ",
        "",
    ],
)
def test_gpt2_decode(gpt2, text):
    assert gpt2.decode(gpt2.encode(text).ids) == text


def test_bert_decode(bert):
    assert bert.decode(bert.encode("Hello there").ids) == "hello there"
    assert bert.decode(bert.encode("Café").ids) == "cafe"


def test_decode_skip_special_tokens(llama3):
    ids = llama3.encode("Hello there").ids

    assert llama3.decode(ids) == "Hello there"
    assert llama3.decode(ids, skip_special_tokens=False) == "<|begin_of_text|>Hello there"


@pytest.mark.parametrize("as_sequence", [False, True])
def test_ctc_special_blank_separates_repeated_letters(as_sequence):
    spec = Tokenizer(models.WordLevel({"_": 0, "L": 1, "<s>": 2}, unk_token="<s>"))
    spec.add_special_tokens(["_", "<s>"])
    ctc = decoders.CTC(pad_token="_")
    spec.decoder = decoders.Sequence([ctc, decoders.Fuse()]) if as_sequence else ctc
    tokenizer = spec.compile()

    ids = [2, 1, 1, 0, 0, 1, 1]
    assert tokenizer.decode(ids) == "LL"
    assert tokenizer.decode(ids, skip_special_tokens=False) == "<s>LL"
    assert tokenizer.decode_tokens(ids, skip_special_tokens=True) == ["L"] * 4


def test_decode_tokens(gpt2):
    assert gpt2.decode_tokens([15496, 612]) == ["Hello", "Ġthere"]
    assert gpt2.decode_tokens([]) == []


def test_decode_tokens_skip_special_tokens(llama3):
    ids = llama3.encode("Hello there").ids
    tokens = llama3.decode_tokens(ids)

    assert tokens[0] == "<|begin_of_text|>"
    assert llama3.decode_tokens(ids, skip_special_tokens=True) == tokens[1:]


def test_decode_takes_an_encoding(llama3):
    encoding = llama3.encode("Hello there")

    assert llama3.decode(encoding) == "Hello there"
    assert llama3.decode(encoding, skip_special_tokens=False) == llama3.decode(encoding.ids, skip_special_tokens=False)


def test_decode_tokens_takes_an_encoding(llama3):
    encoding = llama3.encode("Hello there")

    assert llama3.decode_tokens(encoding) == llama3.decode_tokens(encoding.ids)
