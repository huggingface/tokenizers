import pytest

from tokenizers import AddedToken, Tokenizer, get_max_threads, models, pre_tokenizers, set_max_threads


@pytest.fixture(autouse=True)
def _restore_default_threads():
    set_max_threads(None)
    yield
    set_max_threads(None)


def test_default_max_threads():
    default = get_max_threads()
    assert type(default) is int
    assert default >= 1


def test_set_and_restore_max_threads():
    default = get_max_threads()

    set_max_threads(1)
    assert get_max_threads() == 1

    set_max_threads(3)
    assert get_max_threads() == 3

    set_max_threads(max_threads=2)
    assert get_max_threads() == 2

    set_max_threads(None)
    assert get_max_threads() == default


@pytest.mark.parametrize("bad_value", [0, -1, -100])
def test_set_max_threads_rejects_non_positive(bad_value):
    set_max_threads(2)
    with pytest.raises(ValueError, match="at least 1"):
        set_max_threads(bad_value)
    assert get_max_threads() == 2


@pytest.mark.parametrize("bad_value", [True, False, "2", 1.5])
def test_set_max_threads_rejects_wrong_type(bad_value):
    set_max_threads(2)
    with pytest.raises(TypeError):
        set_max_threads(bad_value)
    assert get_max_threads() == 2


def test_parallel_added_token_keeps_original_word_boundary():
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_tokens([AddedToken("x", normalized=False), AddedToken("foo", normalized=False, single_word=True)])
    compiled = tokenizer.compile()

    # Splitting after "x" must not turn the following "foo" into a whole word.
    suffix = " " * (16 * 1024) + "a"
    batch = ["xfoo" + suffix, "x foo" + suffix, "xfoo"]
    set_max_threads(1)
    expected = [compiled.encode(text).ids for text in batch]
    assert expected == [[2, 0, 1], [2, 3, 1], [2, 0]]

    set_max_threads(2)
    assert [row.ids for row in compiled.encode_batch(batch)] == expected


def test_encode_matches_across_thread_counts(gpt2):
    # Sized well past the 8 KiB parallel threshold so both single and batch hit the worker pool.
    long_text = "The quick brown fox jumps over the lazy dog. " * 600
    batch = [f"Sentence number {n}. " * 10 for n in range(200)]

    set_max_threads(1)
    serial_single = gpt2.encode(long_text).ids
    serial_batch = [e.ids for e in gpt2.encode_batch(batch)]

    set_max_threads(4)
    assert gpt2.encode(long_text).ids == serial_single
    assert [e.ids for e in gpt2.encode_batch(batch)] == serial_batch

    set_max_threads(None)
    assert gpt2.encode(long_text).ids == serial_single
    assert [e.ids for e in gpt2.encode_batch(batch)] == serial_batch
