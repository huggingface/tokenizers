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
                       "whitespace_match":"only_space"|"any_unicode"}
  "pre_tokenizer":    {"type":"Split", "pattern":{"String":"▁"},
                       "behavior":"MergedWithNext", "invert":false}
```

- `prepend` says which pieces get the delimiter in front. A piece that already starts with
  whitespace or the delimiter gets none.
- `whitespace_match` says which characters become the delimiter. `only_space` turns each space into
  one. `any_unicode` turns each run of Unicode whitespace into one: it is what a 1.0
  `Sequence[WhitespaceSplit, Metaspace]` (t5, albert) becomes.

There is no `ByteLevel` pre-tokenizer either. Byte-level describes how the vocabulary is encoded,
so it is `"byte_level"` on the model; the split it used to imply is a plain `Split` on the GPT-2
regex, or nothing at all where it said `use_regex: false`. Its `add_prefix_space: true` is
`{"type":"PrefixSpace"}` in `piece_normalizer`.

tk-convert rewrites a legacy `Metaspace` into that pair, and a legacy `ByteLevel` into the model
flag plus that `Split`. Spelling it out beats folding it back: the
legacy tag could not say `any_unicode` without a wrapping `WhitespaceSplit`, and could not
sit beside a byte-level model.

A `Split` in a pre-tokenizer `Sequence` carries `"byte_level_digits": true` when lowered from
legacy `Digits` after `ByteLevel`. Each marked split uses
`{"Regex":{"pattern":"[0-9]","syntax":"fancy_regex"}}` with `Isolated` or `Contiguous` behavior and
no inversion. Other members after the first marked split must also be `Split`s whose regex
consists of one or more `[0-9]` groups. In aligned encoding, a byte-level BPE model uses these
flags to reproduce word boundaries from the original byte-mapped text. Configurations without
the field use their declared pre-tokenizers for word boundaries.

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

        + "trim_offsets": "all" | "preserve_prefix"    optional offset trimming
        | "byte_level_trim": [Trim, …]                 ordered passes if one mode cannot express them
        + "byte_level_retag": "after_bert" | "after_roberta"  optional sequence reassignment

Trim = false | true | "after_bert" | "after_roberta"

Piece = { "seq": "A"|"B"  }               one input sequence
      | { "ids": [int, …] }               a run of special tokens, by id

        + "type_id": int                  on either, and only when it is not 0
```

A run carries its own ids, so there is no `special_tokens` table and no placeholder names: the
strings behind the ids are in the vocabulary already. The `1.0` spelling — a `SpecialToken`
wrapper naming a table entry — is one more thing tk-convert rewrites. `trim_offsets` affects
offsets only: `"all"` (`false`) trims leading and trailing whitespace. `"preserve_prefix"` (`true`)
keeps a single leading space on the first token or on a token starting at byte 0. The string
passes use that same exemption after BERT or RoBERTa has inserted a special before the content
of sequence A or both sequences, respectively. A ByteLevel processor after BERT or RoBERTa also
assigns the inserted tokens to their sequences, even when it does not trim offsets. The matching
string trim pass already captures that reassignment. Use `byte_level_retag` when no such pass
records it.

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
