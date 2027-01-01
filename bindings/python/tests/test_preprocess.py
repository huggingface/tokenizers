import pytest

from tokenizers import Truncation


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("bert", "Héllo, World!", ["hello", ",", "world", "!"]),
        ("wiki", "Hello, y'all!", ["Hello", ",", "y", "'", "all", "!"]),
        ("gpt2", "Hello  world, é!", ["Hello", " ", " world", ",", " é", "!"]),
        ("gpt2", "", []),
    ],
)
def test_preprocess_str(request, name, text, expected):
    assert request.getfixturevalue(name).preprocess_str(text) == expected


def test_special_tokens_are_one_item(llama3):
    assert llama3.preprocess_str("Hello<|eot_id|> world") == ["Hello", "<|eot_id|>", " world"]


def test_encode_special_tokens_splits_them_as_text(llama3):
    pieces = llama3.preprocess_str("Hello<|eot_id|>", encode_special_tokens=True)

    assert "<|eot_id|>" not in pieces
    assert "".join(pieces) == "Hello<|eot_id|>"


def test_ignores_post_processor_and_truncation(bert_spec):
    bert_spec.truncation = Truncation(max_length=3)
    bert = bert_spec.compile()

    assert bert.preprocess_str("one two three four") == ["one", "two", "three", "four"]


def test_without_normalizer_and_pre_tokenizer(wiki_spec):
    wiki_spec.normalizer = None
    wiki_spec.pre_tokenizer = None

    assert wiki_spec.compile().preprocess_str("Hello  World") == ["Hello  World"]
