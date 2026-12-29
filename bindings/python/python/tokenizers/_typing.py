from typing import Protocol


class DLPackInput(Protocol):
    """A tensor producer implementing the Python DLPack protocol.

    Decoding accepts contiguous, one-dimensional CPU integer tensors with ids
    in the uint32 range. The producer's storage is read, never modified. Callers
    must finish asynchronous writes before decoding and must not mutate it during
    the call. A Rust-owned copy is made before decoding releases the GIL.
    """

    def __dlpack__(self) -> object: ...

    def __dlpack_device__(self) -> tuple[int, int]: ...
