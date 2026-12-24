import copy
import json
import pickle
import weakref

import pytest

from conftest import BERT, GPT2
from tokenizers import AddedToken, Padding, Tokenizer, Truncation, normalizers

TEXT = "Hello there, how are you today?"
EOT = 50256


def test_frozen(gpt2_spec):
    compiled = gpt2_spec.compile()

    gpt2_spec.padding = Padding(length=12, pad_id=EOT)
    gpt2_spec.truncation = Truncation(4)

    assert len(compiled.encode(TEXT)) == 8
    assert len(gpt2_spec.compile().encode(TEXT)) == 12


# transformers deepcopies every tokenizer it loads, and a real copy would mean a recompile.
def test_copy(gpt2):
    assert copy.copy(gpt2) is gpt2
    assert copy.deepcopy(gpt2) is gpt2


# Apache Beam's `shared.Shared` holds the tokenizer it shares by weak reference (#1958).
def test_weakref(gpt2):
    assert weakref.ref(gpt2)() is gpt2


def test_pickle(gpt2_spec):
    gpt2_spec.padding = Padding(length=12, pad_id=EOT)
    compiled = gpt2_spec.compile()

    restored = pickle.loads(pickle.dumps(compiled))

    assert restored.encode(TEXT) == compiled.encode(TEXT)
    assert len(restored.encode(TEXT)) == 12


# The compiled tokenizer stores a normalized added token in its normalized form, here "x<tok>".
# A pickle written from it would normalize the token again on load, to "xx<tok>".
def test_pickle_keeps_normalized_added_tokens(gpt2_spec):
    gpt2_spec.normalizer = normalizers.Prepend("x")
    gpt2_spec.add_tokens([AddedToken("<tok>", normalized=True)])
    compiled = gpt2_spec.compile()

    restored = pickle.loads(pickle.dumps(compiled))

    assert restored.encode("<tok>") == compiled.encode("<tok>")


def test_compile_error(tmp_path):
    declared = json.loads(GPT2.read_text())
    declared["pre_tokenizer"]["type"] = "NotAPreTokenizer"
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(declared))
    tokenizer = Tokenizer.from_file(path)

    with pytest.raises(ValueError, match="NotAPreTokenizer"):
        tokenizer.compile()


def test_repr():
    tokenizer = Tokenizer.from_file(BERT)
    tokenizer.padding = Padding(length=12, pad_id=3)
    tokenizer.truncation = Truncation(10)

    rendered = repr(tokenizer.compile())

    assert rendered.startswith(
        'CompiledTokenizer(\n    version="2.0",\n'
        '    truncation=Truncation(max_length=10, strategy="longest_first", direction="right"),\n'
        "    padding=Padding(\n"
    )
    assert """        vocab={"!": 5, "\\"": 6, "#": 7, "##'": 5611, "##,": 6150, ...},\n""" in rendered


def test_repr_nested(llama3):
    rendered = repr(llama3)

    assert '            "id": 128004,' in rendered
    assert '            "id": 128005,' not in rendered
    assert "        ...,\n    ],\n    normalizer=None," in rendered
    assert "    pre_tokenizer=Sequence(\n        pretokenizers=[\n            Split(\n" in rendered
    assert '                behavior="Isolated",\n                invert=False,\n' in rendered


# vLLM's streaming detokenizer calls this method.
def test_get_added_tokens_decoder(gpt2):
    with pytest.warns(DeprecationWarning, match="added_tokens"):
        assert gpt2.get_added_tokens_decoder() == gpt2.added_tokens


# vLLM caches `added_token_ids` as an attribute on the tokenizer.
def test_accepts_new_attributes(gpt2_spec):
    compiled = gpt2_spec.compile()

    compiled.added_token_ids = {EOT: "<|endoftext|>"}

    assert compiled.added_token_ids == {EOT: "<|endoftext|>"}
