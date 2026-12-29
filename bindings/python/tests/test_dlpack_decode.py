import numpy as np
import pytest


class DLPackOnly:
    """A producer with no sequence protocol or Python-int conversion."""

    def __init__(self, array):
        self.array = array
        self.exports = 0

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        self.exports += 1
        return self.array.__dlpack__(**kwargs)


@pytest.mark.parametrize("method", ["decode", "decode_tokens", "stream"])
def test_decode_accepts_dlpack_only_producers(gpt2, method):
    ids = gpt2.encode("Hello, streaming 世界").ids
    producer = DLPackOnly(np.array(ids, dtype=np.int64))
    if method == "stream":
        result = gpt2.decode_stream().step(producer)
        expected = gpt2.decode(ids)
    else:
        result = getattr(gpt2, method)(producer)
        expected = getattr(gpt2, method)(ids)
    assert result == expected
    assert producer.exports == 1


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64])
def test_dlpack_integer_types_and_offset_views(gpt2, dtype):
    ids = np.array([0, 32, 33, 0], dtype=dtype)
    assert gpt2.decode_tokens(DLPackOnly(ids[1:3])) == gpt2.decode_tokens([32, 33])
    assert ids.tolist() == [0, 32, 33, 0]


@pytest.mark.parametrize("values", [[], [2**32 - 1]])
def test_dlpack_empty_and_maximum_id(gpt2, values):
    assert gpt2.decode_tokens(DLPackOnly(np.array(values, dtype=np.int64))) == gpt2.decode_tokens(values)


@pytest.mark.parametrize("values", [[-1], [2**32]])
def test_dlpack_rejects_out_of_range_ids(gpt2, values):
    with pytest.raises(OverflowError):
        gpt2.decode(DLPackOnly(np.array(values, dtype=np.int64)))


@pytest.mark.parametrize("array", [np.array([1.5]), np.array([[1, 2]]), np.arange(8, dtype=np.int64)[::2]])
def test_dlpack_rejects_invalid_dtype_rank_or_strides(gpt2, array):
    with pytest.raises((TypeError, ValueError, BufferError)):
        gpt2.decode(DLPackOnly(array))


@pytest.mark.parametrize("method", ["decode", "stream"])
def test_dlpack_rejects_device_before_export(gpt2, method):
    class DeviceProducer:
        def __index__(self):
            pytest.fail("converting a device tensor to an integer can synchronize the GPU")

        def __dlpack_device__(self):
            return (2, 0)  # CUDA

        def __dlpack__(self, **kwargs):
            pytest.fail("device memory must never be exported or read by the CPU decoder")

    with pytest.raises(BufferError, match="CPU"):
        decode = gpt2.decode if method == "decode" else gpt2.decode_stream().step
        decode(DeviceProducer())


def test_dlpack_stream_prompt_and_successive_steps(gpt2):
    prompt = gpt2.encode("Hello there,").ids
    generated = gpt2.encode(" general Kenobi").ids
    stream = gpt2.decode_stream(ids=DLPackOnly(np.array(prompt, dtype=np.int64)))
    text = "".join(stream.step(DLPackOnly(np.array([id], dtype=np.int64))) or "" for id in generated)
    assert text == " general Kenobi"


def test_dlpack_pytorch_tensor(gpt2):
    torch = pytest.importorskip("torch")
    ids = gpt2.encode("Hello there").ids
    tensor = torch.tensor(ids, dtype=torch.int64)
    assert gpt2.decode(tensor) == gpt2.decode(ids)
    assert gpt2.decode_stream().step(tensor[0]) == gpt2.decode([ids[0]])
    assert tensor.tolist() == ids


def test_strided_sequence_keeps_indexing_semantics(gpt2):
    ids = np.array([32, 0, 33, 0])[::2]
    assert gpt2.decode(ids) == gpt2.decode([32, 33])


def test_pinned_host_slot_after_cuda_copy(gpt2):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    ids = gpt2.encode("Hello there").ids
    source = torch.tensor(ids, dtype=torch.int64, device="cuda")
    slot = torch.empty(len(ids), dtype=torch.int64, pin_memory=True)
    slot.copy_(source, non_blocking=True)
    ready = torch.cuda.Event()
    ready.record()
    ready.synchronize()
    assert gpt2.decode_stream().step(slot) == gpt2.decode(ids)
