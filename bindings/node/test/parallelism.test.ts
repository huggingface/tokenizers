import { test } from 'node:test'
import assert from 'node:assert'
import { fileURLToPath } from 'node:url'
import { Tokenizer, getMaxThreads, setMaxThreads } from '../index.js'

const MODEL = fileURLToPath(new URL('../data/tokenizer-wiki.json', import.meta.url))

test('getMaxThreads returns a positive integer by default', () => {
  setMaxThreads(null)
  const n = getMaxThreads()
  assert.ok(Number.isInteger(n) && n >= 1)
})

test('setMaxThreads updates and restores the default', () => {
  setMaxThreads(null)
  const fallback = getMaxThreads()
  try {
    setMaxThreads(1)
    assert.strictEqual(getMaxThreads(), 1)

    setMaxThreads(3)
    assert.strictEqual(getMaxThreads(), 3)

    setMaxThreads(null)
    assert.strictEqual(getMaxThreads(), fallback)

    setMaxThreads(2)
    setMaxThreads(undefined)
    assert.strictEqual(getMaxThreads(), fallback)

    setMaxThreads(2)
    setMaxThreads()
    assert.strictEqual(getMaxThreads(), fallback)
  } finally {
    setMaxThreads(null)
  }
})

test('setMaxThreads rejects non-positive, non-integer and out-of-range values', () => {
  try {
    setMaxThreads(2)
    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 2 ** 32]) {
      assert.throws(() => setMaxThreads(bad), /positive integer/)
    }
    for (const wrongType of ['2', false, true, {}]) {
      assert.throws(() => setMaxThreads(wrongType as unknown as number))
    }
    assert.strictEqual(getMaxThreads(), 2)
  } finally {
    setMaxThreads(null)
  }
})

test('encode and encodeBatch match across thread counts', () => {
  const tok = Tokenizer.fromFile(MODEL)
  // Sized well past the 8 KiB parallel threshold so both single and batch hit the worker pool.
  const longText = 'The quick brown fox jumps over the lazy dog. '.repeat(600)
  const batch = Array.from({ length: 200 }, (_, i) => `Sentence number ${i}. `.repeat(10))

  try {
    setMaxThreads(1)
    const serialSingle = tok.encode(longText).ids
    const serialBatch = tok.encodeBatch(batch).map((e) => e.ids)

    setMaxThreads(4)
    assert.deepStrictEqual(tok.encode(longText).ids, serialSingle)
    assert.deepStrictEqual(
      tok.encodeBatch(batch).map((e) => e.ids),
      serialBatch,
    )

    setMaxThreads(null)
    assert.deepStrictEqual(tok.encode(longText).ids, serialSingle)
    assert.deepStrictEqual(
      tok.encodeBatch(batch).map((e) => e.ids),
      serialBatch,
    )
  } finally {
    setMaxThreads(null)
  }
})
