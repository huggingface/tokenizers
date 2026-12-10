# tokenizers Python bindings

This module is still experimental, expect the API to change or break.
If used in a production setting, please pin the version number.

## Install

```
pip install --pre tokenizers
```


## Usage

```python
import numpy as np
import torch
from tokenizers import Padding, Tokenizer

# A `Tokenizer` represents a tokenizer's spec (json) and can be edited.
# You can load it from the JSON file
tokenizer = Tokenizer.from_file("tokenizer.json")
# Or load the `tokenizer.json` of a model repo on the Hub.
# Downloads go through the `huggingface_hub` package
tokenizer = Tokenizer.from_pretrained("answerdotai/ModernBERT-base", revision="main")

# `compile()` compiles the specification to an optimized tokenizer in rust.
# The resulting `CompiledTokenizer` object can encode text to token ids and decode ids back to text.
# It's immutable and can be shared among threads.
compiled = tokenizer.compile()

encoding = compiled.encode("Hello there, how are you?")
encoding.ids             # [50281, 12092, 627, 13, 849, 403, 368, 32, 50282]
encoding.type_ids        # [0, 0, 0, 0, 0, 0, 0, 0, 0]
encoding.attention_mask  # [1, 1, 1, 1, 1, 1, 1, 1, 1]

# The same fields for array libraries, through DLPack. Each read is an `int64` copy.
torch.tensor(encoding.ids_dlpack)   # tensor([50281, 12092, ...]), torch 2.6 or later
np.from_dlpack(encoding.attention_mask_dlpack)  # array([1, 1, ...])

compiled.encode("Hello", add_special_tokens=False).ids  # no [CLS]/[SEP]
compiled.decode(encoding.ids)                           # "Hello there, how are you?"
compiled.decode(encoding.ids, skip_special_tokens=False)

# Pad one call. `length=None` pads each batch to its longest item.
short, long = compiled.encode_batch(
    ["Hello", "Hello there, how are you?"],
    padding=Padding(direction="left", pad_id=50283, pad_token="[PAD]"),
)
len(short) == len(long)  # True
short.attention_mask     # [0, 0, 0, 0, 0, 0, 1, 1, 1]
compiled.encode("Hello", padding=Padding(length=16))  # exactly 16 ids

# Padding and truncation can also be set on the spec.
# `padding=None` switches the default off for one call.
tokenizer.padding = Padding(pad_to_multiple_of=8)
padded = tokenizer.compile()
padded.encode("Hello", padding=None)
```

`examples/` holds a runnable script for each of these; `make examples` runs them all.

## Parallelism

Large inputs and batches encode in parallel across threads in Rust, using at most `get_max_threads()`
threads (the calling thread included). By default this equals the number of available CPU cores.

Control the process-wide limit with `set_max_threads`:

```python
import tokenizers

tokenizers.get_max_threads()  # defaults to the number of available cores
tokenizers.set_max_threads(4)  # cap encoding to 4 threads (caller + 3 workers)
tokenizers.set_max_threads(1)  # disable the worker pool (encode serially)
tokenizers.set_max_threads(None)  # restore the default
```

A child process forked after the worker pool has already been created encodes serially regardless
of this setting.

## multiprocessing and Worker processes

Every class can be pickled, so a tokenizer can be sent to a worker process:
`multiprocessing`, a PyTorch `DataLoader`, `datasets.map(num_proc=...)`.

A pickled `CompiledTokenizer` carries the bytes of `tokenizer.json`, and unpickling compiles it again.
Compiling a large vocabulary can take up to a few seconds, so the method for sending the tokenizer
to the workers matters.

- With `"spawn"` or `"forkserver"`, pass the `Tokenizer` (uncompiled spec) to the pool's `initializer` and compile once per worker.
- With `"fork"`, compile before starting the pool. The workers inherit the compiled tokenizer.
- **Never** pass a tokenizer as a task argument, as in `pool.imap(partial(encode, compiled), texts)`.
  The pool would pickle it with every chunk of tasks, and every chunk would compile it again.

How many times the tokenizer gets compiled per method:

| How the tokenizer reaches the workers | fork | forkserver, spawn |
|---|---|---|
| `CompiledTokenizer` compiled before the pool | once, in the parent | n/a |
| `Tokenizer` in `initargs`, compiled in the initializer | once per worker | once per worker |
| `CompiledTokenizer` in `initargs` | once, in the parent | once in the parent, then once per worker |
| `CompiledTokenizer` as a task argument | once per chunk of tasks | once per chunk of tasks |

```python
def compile_tokenizer(tokenizer):
    global compiled
    compiled = tokenizer.compile()


def encode(text):
    return compiled.encode(text)


with multiprocessing.get_context("spawn").Pool(4, initializer=compile_tokenizer, initargs=(tokenizer,)) as pool:
    encoded = list(pool.imap(encode, texts, chunksize=32))
```

## Developers

- `make develop` regenerates the `.pyi` stubs, builds the extension in release mode and
  reinstalls it in editable mode.
- `make test` does the above, then runs `tests/` with pytest.
- `make examples` does the above, then runs every script in `examples/`.
- `make stubs` regenerates the `.pyi` stub of every module, including the members
  `python/tokenizers/__init__.py` attaches to the Rust classes.
- `make style` / `make check-style` regenerate the stub, then format/lint the Rust and
  Python sides and type-check with `ty`. CI runs `make check-style` and fails if the
  regenerated stub differs from the committed one.
