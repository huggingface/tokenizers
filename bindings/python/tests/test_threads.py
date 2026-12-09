import pickle
import sys
import sysconfig
import threading

import pytest

from conftest import BERT
from tokenizers import Tokenizer


def test_concurrent_encode(gpt2):
    texts = [f"Sentence number {n}. " * (n % 17 + 1) for n in range(300)]
    expected = [e.ids for e in gpt2.encode_batch(texts)]
    results = []

    def encode():
        for _ in range(5):
            results.append([e.ids for e in gpt2.encode_batch(texts)])

    threads = [threading.Thread(target=encode) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 40
    assert all(run == expected for run in results)


def test_concurrent_io_and_serialization(bert_spec, bert, tmp_path):
    raw_json = BERT.read_text()
    expected_compact = bert_spec.to_str()
    expected_pretty = bert_spec.to_str(pretty=True)
    expected_ids = bert.encode("Hello there").ids
    errors = []

    def worker(idx):
        try:
            loaded_file = Tokenizer.from_file(BERT)
            loaded_str = Tokenizer.from_str(raw_json)
            assert loaded_file.to_str() == expected_compact
            assert loaded_str.to_str(pretty=True) == expected_pretty
            out = tmp_path / f"tok_{idx}.json"
            bert_spec.save(out, pretty=False)
            assert out.read_text() == expected_compact
            restored_spec = pickle.loads(pickle.dumps(bert_spec))
            assert restored_spec.to_str() == expected_compact
            restored_compiled = pickle.loads(pickle.dumps(bert))
            assert restored_compiled.encode("Hello there").ids == expected_ids
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []


# `sys._is_gil_enabled` exists on every build from 3.13 on, so only the config var tells the two apart.
@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="only meaningful on a free-threaded build")
def test_gil_disabled():
    assert sys._is_gil_enabled() is False  # ty: ignore[missing-attribute]
