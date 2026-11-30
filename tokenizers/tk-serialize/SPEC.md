# The canonical `tokenizer.json`, version `2.0`

What this crate reads and writes. Anything not drawn here is refused.

A `1.0` file is a *legacy* file. tk-convert turns one into a `2.0` file; this crate never reads one.

## Shape

```text
{                                        ← key order is exact, as written
  "version"          : "2.0"
  "truncation"       : null                  encode-time settings, never read
  "padding"          : null
  "added_tokens"     : [ AddedToken, … ]
  "normalizer"       : Component | null
  "piece_normalizer" : Component | null
  "pre_tokenizer"    : Component | null
  "post_processor"   : Component | null
  "decoder"          : Component | null
  "model"            : Model
}
```

## Pipeline

```text
  text
    │
    ├─▶ extract added/special tokens on the *raw* string
    │
    ├─▶ normalizer          rewrite each leftover segment
    │
    ├─▶ extract added/special tokens on the *normalized* segments
    │     (`normalized: true` added tokens land here)
    │
    ├─▶ piece_normalizer    rewrite each piece on its own
    │
    ├─▶ pre_tokenizer       cut leftover text into words
    │
    ├─▶ model               words → ids
    │
    └─▶ post_processor      add template specials  ──▶ ids

                                             decoder
  ids   ─────────────────────────────────────────────────────────────────────▶  text
```

Added-token extraction before the pre-tokenizer is intentional: an `AddedToken`
is a literal carve-out, so a `Split` / digit / RTL pre-tokenizer never sees those
spans. Pieces that must go through the pre-tokenizer belong in the model vocab,
not in `added_tokens`.

A piece is the text left between two added tokens. `piece_normalizer` rewrites each piece on its
own, so what it writes at the start of a piece never lands in front of an added token.

## Component

Every component, at every depth, is an object tagged with `"type"`.

```text
{ "type": "Split", … }                    a component

{ "type": "Sequence", "<children>": [ … ] }    nests, one key per family (no piece_normalizer Sequence):

     normalizer ─▶ "normalizers"      post_processor ─▶ "processors"
  pre_tokenizer ─▶ "pretokenizers"           decoder ─▶ "decoders"
```

| slot | `"type"` |
|---|---|
| **normalizer** | `Sequence` `BertNormalizer` `ByteLevel` `Lowercase` `NFC` `NFD` `NFKC` `NFKD` `Nmt` `Precompiled` `Prepend` `Replace` `Strip` `StripAccents` |
| **piece_normalizer** | `Metaspace` `PrefixSpace` |
| **pre_tokenizer** | `Sequence` `BertPreTokenizer` `CharDelimiterSplit` `Digits` `FixedLength` `Punctuation` `Split` `UnicodeScripts` `Whitespace` `WhitespaceSplit` |
| **post_processor** | `TemplateProcessing` |
| **decoder** | `Sequence` `BPEDecoder` `ByteFallback` `ByteLevel` `CTC` `Fuse` `Metaspace` `Replace` `Strip` `WordPiece` |

There is one post-processor. `Sequence`, `BertProcessing`, `ByteLevel` and `RobertaProcessing` were
spellings of a template, and tk-convert rewrites each into the `TemplateProcessing` it named -- so
this reader has no arm for them, and only that pass has to know what the old names meant.

There is no `Metaspace` pre-tokenizer. One is two components — it rewrites text *and* cuts it, which
the pipeline keeps apart — so canonically it is spelled as the two it is:

```text
  "piece_normalizer": {"type":"Metaspace", "replacement":"▁",
                       "prepend":"always"|"first"|"never",
                       "whitespace_match":"only_space"|"any_unicode",
                       "collapse_contiguous":bool, "skip_prefix":bool,
                       "trim_trailing_delimiters":bool}
  "pre_tokenizer":    {"type":"Split", "pattern":{"String":"▁"},
                       "behavior":"MergedWithNext", "invert":false}
```

- `prepend` says which pieces get the delimiter in front.
- `whitespace_match` says which characters count as whitespace.
- `collapse_contiguous` writes one delimiter for a run of whitespace, and drops the runs at a piece's edges.
  `any_unicode` needs it `true`: a reader refuses `any_unicode` with `collapse_contiguous: false`.
- `skip_prefix` leaves the prefix out when the piece already starts with whitespace or the delimiter.
- `trim_trailing_delimiters` drops the delimiters that end a piece.

tk-convert writes the two 1.0 shapes like this:

| 1.0 pre-tokenizer | `whitespace_match` | `collapse_contiguous` | `skip_prefix` | `trim_trailing_delimiters` |
|---|---|---|---|---|
| `Metaspace` | `only_space` | `false` | `true` | `false` |
| `Sequence[WhitespaceSplit, Metaspace]` | `any_unicode` | `true` | `true` | `false` |

A tokenizer built from a `.model` file sets them from its `normalizer_spec` instead
(`Metaspace::from_sentencepiece`), and then needs no normalizer but the charsmap in front of this one.
SentencePiece's `remove_extra_whitespaces` is `collapse_contiguous` plus `trim_trailing_delimiters`,
and its `add_dummy_prefix` is `prepend: "always"` with `skip_prefix: false`.

There is no `ByteLevel` pre-tokenizer either. Byte-level describes how the vocabulary is encoded,
so it is `"byte_level"` on the model; the split it used to imply is a plain `Split` on the GPT-2
regex, or nothing at all where it said `use_regex: false`. Its `add_prefix_space: true` is
`{"type":"PrefixSpace"}` in `piece_normalizer`.

tk-convert rewrites a legacy `Metaspace` into that pair, and a legacy `ByteLevel` into the model
flag plus that `Split`. Spelling it out beats folding it back: the
legacy tag could not say `collapse_contiguous` without a wrapping `WhitespaceSplit`, and could not
sit beside a byte-level model.

## Model

```text
BPE        { "type", "unk_token":str|null,
             "continuing_subword_prefix":str|null, "end_of_word_suffix":str|null,
             "fuse_unk":bool, "byte_fallback":bool, "ignore_merges":bool,
             "byte_level":bool,
             "vocab": {token: id},
             "merges": [ [left, right], … ] }        ← array index IS the rank

Unigram    { "type", "unk_id":int|null,
             "vocab": [ [token, score], … ],         ← array index IS the id
             "byte_fallback":bool }

WordPiece  { "type", "unk_token":str, "continuing_subword_prefix":str,
             "max_input_chars_per_word":int, "vocab": {token: id} }

WordLevel  { "type", "unk_token":str, "vocab": {token: id} }
```

## TemplateProcessing

```text
{ "type", "single": [ Piece, … ], "pair": [ Piece, … ] }

Piece = { "seq": "A"|"B"  }               one input sequence
      | { "ids": [int, …] }               a run of special tokens, by id

        + "type_id": int                  on either, and only when it is not 0
```

A run carries its own ids, so there is no `special_tokens` table and no placeholder names: the
strings behind the ids are in the vocabulary already. The `1.0` spelling — a `SpecialToken`
wrapper naming a table entry — is one more thing tk-convert rewrites.

## AddedToken

```text
{ "id":0, "content":"<s>", "single_word":false, "lstrip":false,
  "rstrip":false, "normalized":false, "special":true, "control":false }
```

## Refused

Each is an error naming what to convert.

```text
  "version" other than "2.0"               ─┐
  a "model" with no "type"                  │
  "merges" spelled "a b" not ["a","b"]      ├──▶ tk-convert ──▶ canonical 2.0 ──▶ here
  a Metaspace *pre-tokenizer* (it is two)   │
  a Metaspace with "add_prefix_space"       │
  an added token with no "control"          │
  a ByteLevel pre-tokenizer                ─┘

  a vocabulary named by path ("files")     ─────▶ refused, nothing converts it
```
