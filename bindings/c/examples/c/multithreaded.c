/*
 * Lock-free multithreaded encoding in C99 using pthreads.
 *
 * `hftok_tokenizer_t` is `Send + Sync` with internal scratch pooling, and a configured
 * `const hftok_encode_options_t*` is safe to share across threads with no mutexes.
 * `hftok_tokenizer_clone` cheaply bumps the underlying `Arc` refcount when workers own
 * independent handles.
 *
 * Run:
 *   ./multithreaded data/gpt2.json
 */

#include <tokenizers.h>

#include <pthread.h>
#include <stdio.h>
#include <string.h>

#define NUM_THREADS 4
#define ITERS_PER_THREAD 25

static hftok_str_t cstr(const char *s) {
    hftok_str_t out = { s, s ? strlen(s) : 0 };
    return out;
}

typedef struct {
    int id;
    hftok_tokenizer_t *tok; /* cloned handle owned by this worker */
    const hftok_encode_options_t *opts;
    size_t total_tokens;
    hftok_status_t status;
} worker_t;

static void *worker_main(void *arg) {
    worker_t *w = (worker_t *)arg;
    const char *text = "Concurrent lock-free tokenization from multiple pthreads.";
    hftok_input_t input = { cstr(text), { NULL, 0 } };

    w->total_tokens = 0;
    w->status = HFTOK_OK;

    for (int i = 0; i < ITERS_PER_THREAD; ++i) {
        hftok_encoding_t *enc = NULL;
        hftok_status_t st = hftok_tokenizer_encode(w->tok, input, w->opts, &enc, NULL);
        if (st != HFTOK_OK) {
            w->status = st;
            break;
        }
        w->total_tokens += hftok_encoding_len(enc);
        hftok_encoding_free(enc);
    }

    hftok_tokenizer_free(w->tok);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <path/to/tokenizer.json>\n", argv[0]);
        return 1;
    }

    hftok_tokenizer_t *tok = NULL;
    hftok_error_t *err = NULL;
    hftok_status_t st = hftok_tokenizer_from_file(cstr(argv[1]), &tok, &err);
    if (st != HFTOK_OK) {
        fprintf(stderr, "Failed to load tokenizer (%d): %s\n", st, hftok_error_message(err));
        hftok_error_free(err);
        return 1;
    }

    hftok_encode_options_t *opts = hftok_encode_options_new();
    hftok_encode_options_set_add_special_tokens(opts, true);

    pthread_t threads[NUM_THREADS];
    worker_t workers[NUM_THREADS];

    for (int i = 0; i < NUM_THREADS; ++i) {
        workers[i].id = i;
        workers[i].tok = hftok_tokenizer_clone(tok);
        workers[i].opts = opts;
        pthread_create(&threads[i], NULL, worker_main, &workers[i]);
    }

    /* Main thread can release its own handle while workers hold their clones. */
    hftok_tokenizer_free(tok);

    int ok = 1;
    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], NULL);
        if (workers[i].status != HFTOK_OK) {
            fprintf(stderr, "Worker %d failed with status %d\n", i, workers[i].status);
            ok = 0;
        } else {
            printf("Worker %d encoded %zu tokens across %d calls\n",
                   i, workers[i].total_tokens, ITERS_PER_THREAD);
        }
    }

    hftok_encode_options_free(opts);
    return ok ? 0 : 1;
}
