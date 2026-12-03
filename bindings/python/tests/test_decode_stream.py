import pytest

from tokenizers import DecodeStream, decoders

TEXT = "Hello, streaming 世界"


def run_stream(decode_stream, ids):
    return "".join(decode_stream.step(id) or "" for id in ids)


def test_reexported_from_top_level_and_decoders():
    assert DecodeStream is decoders.DecodeStream


def test_steps_add_up_to_decode(gpt2):
    ids = gpt2.encode(TEXT).ids

    assert run_stream(gpt2.decode_stream(), ids) == gpt2.decode(ids)
    assert run_stream(DecodeStream(gpt2), ids) == gpt2.decode(ids)
    assert run_stream(DecodeStream(tokenizer=gpt2), ids) == gpt2.decode(ids)


def test_step_takes_a_list_of_ids(gpt2):
    ids = gpt2.encode(TEXT).ids

    assert gpt2.decode_stream().step(ids) == gpt2.decode(ids)
    assert DecodeStream(gpt2).step(ids) == gpt2.decode(ids)


def test_prompt_ids_are_not_returned(gpt2):
    prompt = gpt2.encode("Hello there,")
    generated = gpt2.encode(" general Kenobi").ids

    assert run_stream(gpt2.decode_stream(ids=prompt.ids), generated) == " general Kenobi"
    assert run_stream(gpt2.decode_stream(ids=prompt), generated) == " general Kenobi"
    assert run_stream(DecodeStream(gpt2, ids=prompt.ids), generated) == " general Kenobi"


def test_keeps_special_tokens_by_default(llama3):
    ids = llama3.encode("Hello").ids

    assert run_stream(llama3.decode_stream(), ids) == llama3.decode(ids, skip_special_tokens=False)
    assert run_stream(llama3.decode_stream(skip_special_tokens=True), ids) == llama3.decode(ids)
    assert run_stream(DecodeStream(llama3, skip_special_tokens=True), ids) == llama3.decode(ids)


# vLLM catches TypeError and OverflowError, and skips the invalid id.
@pytest.mark.parametrize("id", [-1, 2**32, "1"])
def test_an_invalid_id_is_a_type_error(gpt2, id):
    with pytest.raises(TypeError):
        gpt2.decode_stream().step(id)


def test_constructor_requires_tokenizer():
    with pytest.raises(TypeError):
        DecodeStream()  # ty: ignore[missing-argument]


def test_step_rejects_extra_arguments(gpt2):
    id = gpt2.encode("Hello").ids[0]
    with pytest.raises(TypeError):
        gpt2.decode_stream().step(gpt2, id)
