import { test } from 'node:test'
import assert from 'node:assert'
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Tokenizer, type EncodeOptions } from '../index.js'

// `make test` fetches this one; see the Makefile's TESTS_RESOURCES.
const MODEL = fileURLToPath(new URL('../data/tokenizer-wiki.json', import.meta.url))

// Every id in this file comes from released tokenizers 0.23.1 on the same fixture.
const LONG = 'Hello there, how are you today?'
const LONG_IDS = [27253, 5503, 16, 6447, 5112, 6218, 8773, 35]

// The fixture configures neither padding nor truncation, so tests that need one write a copy with
// that block added.
const PADDING = {
  strategy: { Fixed: 16 },
  direction: 'Right',
  pad_to_multiple_of: null,
  pad_id: 7,
  pad_type_id: 0,
  pad_token: '[PAD]',
}
const TRUNCATION = { direction: 'Left', max_length: 4, strategy: 'LongestFirst', stride: 0 }

function modelWith(blocks: Record<string, unknown>): string {
  const config = { ...JSON.parse(readFileSync(MODEL, 'utf8')), ...blocks }
  const path = join(mkdtempSync(join(tmpdir(), 'tokenizers-node-')), 'tokenizer.json')
  writeFileSync(path, JSON.stringify(config))
  return path
}

test('fromFile reads a legacy tokenizer.json', () => {
  const tok = Tokenizer.fromFile(MODEL)
  assert.ok(tok instanceof Tokenizer)
})

test('encode returns an Encoding of typed arrays', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const encoding = tok.encode('Hello', { padding: { length: 3 } })
  assert.ok(encoding.ids instanceof Uint32Array, 'ids must marshal as a typed array, not a JS Array')
  assert.deepStrictEqual(encoding.ids, Uint32Array.of(LONG_IDS[0], 0, 0))
  assert.deepStrictEqual(encoding.typeIds, Uint32Array.of(0, 0, 0))
  assert.deepStrictEqual(encoding.attentionMask, Uint32Array.of(1, 0, 0))
  assert.strictEqual(encoding.length, 3)
})

// The two entry points run the same encode; the only difference is who owns the buffer. If they
// ever disagree, one of them is marshalling wrong.
test('encodeBytesInto writes the same ids as encode', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const text = 'Hello there, how are you?'
  const want = tok.encode(text).ids
  const out = new Uint32Array(want.length)
  const n = tok.encodeBytesInto(Buffer.from(text, 'utf8'), out)
  assert.strictEqual(n, want.length)
  assert.deepStrictEqual(out.subarray(0, n), want)
})

test('encodeBytesInto rejects a buffer that is too small', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const text = 'Hello there, how are you?'
  const tooSmall = new Uint32Array(1)
  assert.throws(() => tok.encodeBytesInto(Buffer.from(text, 'utf8'), tooSmall), /buffer holds 1/)
})

test('addSpecialTokens is honoured', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const withSpecials = tok.encode('Hello', { addSpecialTokens: true }).ids
  const without = tok.encode('Hello', { addSpecialTokens: false }).ids
  assert.ok(withSpecials.length >= without.length)
})

test('encodeSpecialTokens sends a special token through the model', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const sepId = JSON.parse(readFileSync(MODEL, 'utf8')).added_tokens.find(
    (t: { content: string; id: number }) => t.content === '[SEP]',
  ).id
  const carved = tok.encode('[SEP]', { addSpecialTokens: false }).ids
  const encoded = tok.encode('[SEP]', { addSpecialTokens: false, encodeSpecialTokens: true }).ids
  assert.deepStrictEqual(carved, Uint32Array.of(sepId))
  // `Whitespace` cuts `[SEP]` into `[`, `SEP`, `]`: the same pieces the spaced spelling gives.
  assert.deepStrictEqual(encoded, tok.encode('[ SEP ]', { addSpecialTokens: false }).ids)
})

test('padding.length pads to a fixed length', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const plain = tok.encode('Hello').ids
  const padded = tok.encode('Hello', { padding: { length: 16 } }).ids
  assert.ok(plain.length < 16)
  assert.strictEqual(padded.length, 16)
  assert.deepStrictEqual(padded.subarray(0, plain.length), plain)
  assert.ok(padded.subarray(plain.length).every((id) => id === 0))
})

test('padding: false turns the configured padding off', () => {
  const tok = Tokenizer.fromFile(modelWith({ padding: PADDING }))
  assert.strictEqual(tok.encode('Hello').ids.length, 16)
  assert.ok(tok.encode('Hello', { padding: false }).ids.length < 16)
})

test('a padding override replaces the configured padding', () => {
  const tok = Tokenizer.fromFile(modelWith({ padding: PADDING }))
  assert.deepStrictEqual(Array.from(tok.encode('Hello').ids), [LONG_IDS[0], ...Array(15).fill(7)])
  assert.deepStrictEqual(Array.from(tok.encode('Hello', { padding: { length: 4 } }).ids), [LONG_IDS[0], 0, 0, 0])
})

test('encodeBytesInto takes the same options', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const out = new Uint32Array(16)
  const n = tok.encodeBytesInto(Buffer.from('Hello', 'utf8'), out, { padding: { length: 16 } })
  assert.strictEqual(n, 16)
})

test('a padding direction other than left or right is refused', () => {
  const tok = Tokenizer.fromFile(MODEL)
  // @ts-expect-error the union is the whole point of the check
  assert.throws(() => tok.encode('Hello', { padding: { direction: 'up' } }), /'left' or 'right'/)
})

test('truncation.maxLength keeps the first ids', () => {
  const tok = Tokenizer.fromFile(MODEL)
  assert.deepStrictEqual(Array.from(tok.encode(LONG).ids), LONG_IDS)
  assert.deepStrictEqual(Array.from(tok.encode(LONG, { truncation: { maxLength: 4 } }).ids), LONG_IDS.slice(0, 4))
})

test('a text shorter than maxLength is left alone', () => {
  const tok = Tokenizer.fromFile(MODEL)
  assert.deepStrictEqual(tok.encode('Hello there', { truncation: { maxLength: 4 } }).ids, tok.encode('Hello there').ids)
})

test('truncation.direction left keeps the last ids', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const left = tok.encode(LONG, { truncation: { maxLength: 4, direction: 'left' } }).ids
  assert.deepStrictEqual(Array.from(left), LONG_IDS.slice(-4))
})

test('fromFile reads a truncation block', () => {
  const tok = Tokenizer.fromFile(modelWith({ truncation: TRUNCATION }))
  assert.deepStrictEqual(Array.from(tok.encode(LONG).ids), LONG_IDS.slice(-4))
})

test('truncation: false turns the configured truncation off', () => {
  const tok = Tokenizer.fromFile(modelWith({ truncation: TRUNCATION }))
  assert.deepStrictEqual(Array.from(tok.encode(LONG, { truncation: false }).ids), LONG_IDS)
})

test('a truncation override replaces the configured truncation', () => {
  const tok = Tokenizer.fromFile(modelWith({ truncation: TRUNCATION }))
  assert.deepStrictEqual(Array.from(tok.encode(LONG, { truncation: { maxLength: 2 } }).ids), LONG_IDS.slice(0, 2))
})

test('truncation.maxLength is required', () => {
  const tok = Tokenizer.fromFile(MODEL)
  // @ts-expect-error the required field is the whole point of the check
  const noLength: EncodeOptions = { truncation: {} }
  assert.throws(() => tok.encode(LONG, noLength), /none of these types .*Truncation/)
})

// Padding to more than maxLength tells the two orders apart: padding first would leave the long
// text at 4 ids, cutting first pads it back out to 6.
test('truncation cuts before padding fills', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const options = { truncation: { maxLength: 4 }, padding: { length: 6 } }
  assert.deepStrictEqual(Array.from(tok.encode('Hello', options).ids), [LONG_IDS[0], 0, 0, 0, 0, 0])
  assert.deepStrictEqual(Array.from(tok.encode(LONG, options).ids), [...LONG_IDS.slice(0, 4), 0, 0])
})

// A single text has no second sequence for `only_second` to cut.
test('only_second has nothing to cut', () => {
  const tok = Tokenizer.fromFile(MODEL)
  const onlySecond = { truncation: { maxLength: 4, strategy: 'only_second' as const } }
  assert.throws(() => tok.encode(LONG, onlySecond), /Second sequence not provided/)
})

test('a truncation strategy other than the three is refused', () => {
  const tok = Tokenizer.fromFile(MODEL)
  // @ts-expect-error the union is the whole point of the check
  const sideways: EncodeOptions = { truncation: { maxLength: 4, strategy: 'sideways' } }
  assert.throws(() => tok.encode(LONG, sideways), /'longest_first', 'only_first' or 'only_second'/)
})

test('a truncation direction other than left or right is refused', () => {
  const tok = Tokenizer.fromFile(MODEL)
  // @ts-expect-error the union is the whole point of the check
  const up: EncodeOptions = { truncation: { maxLength: 4, direction: 'up' } }
  assert.throws(() => tok.encode(LONG, up), /truncation direction must be 'left' or 'right'/)
})

// Its post-processor wraps every text in `[CLS] ... [SEP]`.
const BERT = fileURLToPath(new URL('../data/bert-wiki.json', import.meta.url))

test('decode skips special tokens unless told otherwise', () => {
  const tok = Tokenizer.fromFile(BERT)
  const ids = tok.encode('Hello there').ids
  assert.strictEqual(tok.decode(ids), 'hello there')
  assert.strictEqual(tok.decode(ids, false), '[CLS] hello there [SEP]')
})

test('decodeTokens keeps special tokens unless told otherwise', () => {
  const tok = Tokenizer.fromFile(BERT)
  const ids = tok.encode('Hello there').ids
  assert.deepStrictEqual(tok.decodeTokens(ids), ['[CLS]', 'hello', 'there', '[SEP]'])
  assert.deepStrictEqual(tok.decodeTokens(ids, true), ['hello', 'there'])
})

test('encode takes a pair of texts', () => {
  const tok = Tokenizer.fromFile(BERT)
  const encoding = tok.encode(['Hello', 'there'])
  assert.deepStrictEqual(tok.decodeTokens(encoding.ids), ['[CLS]', 'hello', '[SEP]', 'there', '[SEP]'])
  assert.deepStrictEqual(encoding.typeIds, Uint32Array.of(0, 0, 0, 1, 1))
})

test('encode refuses an array that is not a pair', () => {
  const tok = Tokenizer.fromFile(BERT)
  // @ts-expect-error the tuple type is the whole point of the check
  assert.throws(() => tok.encode(['Hello', 'there', 'again']), /a pair holds 2 texts, not 3/)
})

test('encodeBatch encodes texts and pairs in input order', () => {
  const tok = Tokenizer.fromFile(BERT)
  const inputs: Array<string | [string, string]> = ['Hello there', ['Hello', 'there'], 'Hello']
  const batch = tok.encodeBatch(inputs)
  assert.deepStrictEqual(
    batch.map((encoding) => encoding.ids),
    inputs.map((input) => tok.encode(input).ids),
  )
})

test('encodeBatch pads the whole batch to its longest item', () => {
  const tok = Tokenizer.fromFile(BERT)
  const batch = tok.encodeBatch(['Hello', 'Hello there'], { padding: {} })
  assert.deepStrictEqual(
    batch.map((encoding) => encoding.attentionMask),
    [Uint32Array.of(1, 1, 1, 0), Uint32Array.of(1, 1, 1, 1)],
  )
})

test('tokenize is decodeTokens of encode, with the same options', () => {
  const tok = Tokenizer.fromFile(BERT)
  assert.deepStrictEqual(tok.tokenize(['Hello', 'there']), ['[CLS]', 'hello', '[SEP]', 'there', '[SEP]'])
  assert.deepStrictEqual(tok.tokenize(['Hello', 'there'], { addSpecialTokens: false }), ['hello', 'there'])
})

const BERT_JSON = readFileSync(BERT, 'utf8')

test('fromJson reads a legacy tokenizer.json string', () => {
  const fromFile = Tokenizer.fromFile(BERT)
  const fromJson = Tokenizer.fromJson(BERT_JSON)
  assert.ok(fromJson instanceof Tokenizer)
  assert.deepStrictEqual(fromJson.encode('Hello there').ids, fromFile.encode('Hello there').ids)
})

test('fromJson rejects invalid JSON or non-tokenizer objects', () => {
  assert.throws(() => Tokenizer.fromJson('not json'))
  assert.throws(() => Tokenizer.fromJson('{}'))
})

async function withEnv(vars: Record<string, string | undefined>, fn: () => Promise<void>): Promise<void> {
  const previous = new Map<string, string | undefined>()
  for (const [key, value] of Object.entries(vars)) {
    previous.set(key, process.env[key])
    if (value === undefined) {
      delete process.env[key]
    } else {
      process.env[key] = value
    }
  }
  try {
    await fn()
  } finally {
    for (const [key, value] of previous) {
      if (value === undefined) {
        delete process.env[key]
      } else {
        process.env[key] = value
      }
    }
  }
}

test('fromPretrained fetches tokenizer.json with default Hub URL and revision', async () => {
  await withEnv({ HF_TOKEN: undefined, HF_ENDPOINT: undefined, HF_HUB_USER_AGENT_ORIGIN: 'ci-test/1.0' }, async () => {
    let seenUrl: string | undefined
    let seenAuth: string | null = null
    let seenUserAgent: string | null = null
    const tok = await Tokenizer.fromPretrained('google-bert/bert-base-uncased', {
      fetch: async (url, init) => {
        const headers = new Headers(init?.headers)
        seenUrl = String(url)
        seenAuth = headers.get('Authorization')
        seenUserAgent = headers.get('User-Agent')
        return new Response(BERT_JSON)
      },
    })
    assert.strictEqual(seenUrl, 'https://huggingface.co/google-bert/bert-base-uncased/resolve/main/tokenizer.json')
    assert.strictEqual(seenAuth, null)
    assert.match(seenUserAgent ?? '', /^tokenizers\/[^;]+; bindings\/node; ci-test\/1\.0$/)
    assert.ok(tok instanceof Tokenizer)
    assert.deepStrictEqual(tok.encode('Hello there').ids, Tokenizer.fromFile(BERT).encode('Hello there').ids)
  })
})

test('fromPretrained honours hubUrl, revision, subfolder and token', async () => {
  let seenUrl: string | undefined
  let seenAuth: string | null = null
  const tok = await Tokenizer.fromPretrained('google-bert/bert-base-uncased', {
    hubUrl: 'https://hub.test/',
    revision: 'refs/pr/1',
    subfolder: '/tok/',
    token: 'hf_secret',
    fetch: async (url, init) => {
      seenUrl = String(url)
      seenAuth = new Headers(init?.headers).get('Authorization')
      return new Response(BERT_JSON)
    },
  })
  assert.strictEqual(seenUrl, 'https://hub.test/google-bert/bert-base-uncased/resolve/refs%2Fpr%2F1/tok/tokenizer.json')
  assert.strictEqual(seenAuth, 'Bearer hf_secret')
  assert.ok(tok instanceof Tokenizer)
})

test('fromPretrained falls back to HF_ENDPOINT and HF_TOKEN without leaking HF_TOKEN to a custom hubUrl', async () => {
  await withEnv({ HF_TOKEN: 'hf_env_secret', HF_ENDPOINT: 'https://mirror.example.com/' }, async () => {
    let seenUrl: string | undefined
    let seenAuth: string | null = null
    const fakeFetch: typeof globalThis.fetch = async (url, init) => {
      seenUrl = String(url)
      seenAuth = new Headers(init?.headers).get('Authorization')
      return new Response(BERT_JSON)
    }

    await Tokenizer.fromPretrained('google-bert/bert-base-uncased', { fetch: fakeFetch })
    assert.strictEqual(seenUrl, 'https://mirror.example.com/google-bert/bert-base-uncased/resolve/main/tokenizer.json')
    assert.strictEqual(seenAuth, 'Bearer hf_env_secret')

    // Explicit empty token suppresses HF_TOKEN.
    await Tokenizer.fromPretrained('google-bert/bert-base-uncased', { token: '', fetch: fakeFetch })
    assert.strictEqual(seenAuth, null)

    // Explicit custom hubUrl must not receive ambient HF_TOKEN.
    await Tokenizer.fromPretrained('google-bert/bert-base-uncased', {
      hubUrl: 'https://other.test',
      fetch: fakeFetch,
    })
    assert.strictEqual(seenUrl, 'https://other.test/google-bert/bert-base-uncased/resolve/main/tokenizer.json')
    assert.strictEqual(seenAuth, null)
  })
})

test('fromPretrained rejects on HTTP error, network error, sync throw, or invalid JSON', async () => {
  await assert.rejects(
    Tokenizer.fromPretrained('missing/repo', {
      hubUrl: 'https://hub.test',
      fetch: async () => new Response('not found', { status: 404 }),
    }),
    /404 fetching https:\/\/hub\.test\/missing\/repo\/resolve\/main\/tokenizer\.json/,
  )

  await assert.rejects(
    Tokenizer.fromPretrained('missing/repo', {
      fetch: async () => {
        throw new Error('network down')
      },
    }),
    /network down/,
  )

  const syncRejected = Tokenizer.fromPretrained('missing/repo', {
    fetch: () => {
      throw new Error('sync failure')
    },
  })
  assert.ok(syncRejected instanceof Promise)
  await assert.rejects(syncRejected, /sync failure/)

  await assert.rejects(
    Tokenizer.fromPretrained('bad/json', {
      fetch: async () => new Response('not json'),
    }),
  )
})
