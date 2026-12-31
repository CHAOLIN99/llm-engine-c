#include "team.h"

#include <arm_acle.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>

enum {
    // Matrices with fewer weights than this stay on one thread. Set by speed on stories15M, one token at a time:
    // from 2^17 on, its attention is no longer shared; below 2^16 nothing more is gained.
    SMALLEST_SHARED = 1 << 16,
    SPINS = 1 << 16, // roughly how long a worker watches for the next job before it sleeps
};

struct team {
    const char *kernel;
    int bits;
    matvec *matvec;
    int threads;
    pthread_t *workers; // [threads - 1]

    // The job. Written only while no worker is busy.
    float *out;
    struct matrix w, x;
    int rows, cols, inputs, share;
    bool closing;

    atomic_uint job;    // goes up by one for every job
    atomic_int next;    // the first row nobody has taken
    atomic_int busy;    // workers that have not finished this job
    atomic_int asleep;
    pthread_mutex_t lock;
    pthread_cond_t wake;
};

// Takes shares until none are left, so a slow core simply takes fewer.
static void work(struct team *t) {
    for (;;) {
        const int row = atomic_fetch_add(&t->next, t->share);
        if (row >= t->rows) {
            return;
        }
        const int left = t->rows - row;
        t->matvec(t->out + row, t->rows, matrix_from(t->w, row, t->cols), t->x, left < t->share ? left : t->share,
                  t->cols, t->inputs);
    }
}

static void wait_for_job(struct team *t, unsigned done) {
    for (int i = 0; i < SPINS; i++) {
        if (atomic_load(&t->job) != done) {
            return;
        }
        __yield();
    }
    pthread_mutex_lock(&t->lock);
    atomic_fetch_add(&t->asleep, 1); // before looking again, so start_job sees it or we see the job
    while (atomic_load(&t->job) == done) {
        pthread_cond_wait(&t->wake, &t->lock);
    }
    atomic_fetch_sub(&t->asleep, 1);
    pthread_mutex_unlock(&t->lock);
}

static void *worker(void *team) {
    struct team *t = team;
    matvec_named(t->kernel, t->bits); // Accelerate's thread limit is set for each thread
    for (unsigned done = 0;; done++) {
        wait_for_job(t, done);
        if (t->closing) {
            return NULL;
        }
        work(t);
        atomic_fetch_sub(&t->busy, 1);
    }
}

static void start_job(struct team *t) {
    atomic_fetch_add(&t->job, 1);
    if (atomic_load(&t->asleep) > 0) {
        pthread_mutex_lock(&t->lock);
        pthread_cond_broadcast(&t->wake);
        pthread_mutex_unlock(&t->lock);
    }
}

void team_multiply(struct team *t, float *out, struct matrix w, struct matrix x, int rows, int cols, int inputs) {
    // Accelerate rounds differently when the rows are split, so `inputs` must not decide about it: tokens read
    // together have to give the same logits as one by one.
    if (t->threads == 1 || (long)rows * cols < SMALLEST_SHARED) {
        t->matvec(out, rows, w, x, rows, cols, inputs);
        return;
    }
    t->out = out;
    t->w = w;
    t->x = x;
    t->rows = rows;
    t->cols = cols;
    t->inputs = inputs;
    t->share = rows / (4 * t->threads) / 16 * 16 + 16; // whole groups of rows, for the fast kernels
    atomic_store(&t->next, 0);
    atomic_store(&t->busy, t->threads - 1);
    start_job(t);
    work(t);
    while (atomic_load(&t->busy) > 0) {
        __yield();
    }
}

int team_threads(const char *text) {
    char *end;
    const long threads = strtol(text, &end, 10);
    return *end == '\0' && threads >= 1 && threads <= 64 ? (int)threads : 0;
}

struct team *team_open(const char *kernel, int bits, int threads) {
    matvec *matvec = threads > 0 ? matvec_named(kernel, bits) : NULL;
    struct team *t = calloc(1, sizeof *t);
    pthread_t *workers = calloc((size_t)threads, sizeof *workers);
    if (!matvec || !t || !workers) {
        free(t);
        free(workers);
        return NULL;
    }
    t->kernel = kernel;
    t->bits = bits;
    t->matvec = matvec;
    t->workers = workers;
    pthread_mutex_init(&t->lock, NULL);
    pthread_cond_init(&t->wake, NULL);
    for (t->threads = 1; t->threads < threads; t->threads++) {
        if (pthread_create(&workers[t->threads - 1], NULL, worker, t) != 0) {
            team_close(t);
            return NULL;
        }
    }
    return t;
}

void team_close(struct team *t) {
    t->closing = true;
    start_job(t);
    for (int i = 0; i < t->threads - 1; i++) {
        pthread_join(t->workers[i], NULL);
    }
    pthread_cond_destroy(&t->wake);
    pthread_mutex_destroy(&t->lock);
    free(t->workers);
    free(t);
}
