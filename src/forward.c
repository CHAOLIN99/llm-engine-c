#include "forward.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

bool session_open(struct session *s, const struct model *m, struct team *team) {
    const size_t dim = (size_t)m->dim;
    const size_t hidden = (size_t)m->hidden;
    const size_t context = (size_t)m->context;
    const size_t most = MOST_TOKENS;
    const size_t cache = (size_t)m->layers * context * (dim / (size_t)m->heads * (size_t)m->kv_heads);
    const struct {
        float **start;
        size_t count;
    } parts[] = {
        {&s->keys, cache},
        {&s->values, cache},
        {&s->state, most * dim},
        {&s->normed, most * dim},
        {&s->query, most * dim},
        {&s->mixed, most * dim},
        {&s->change, most * dim},
        {&s->gate, most * hidden},
        {&s->up, most * hidden},
        {&s->scores, context},
        {&s->logits, most * (size_t)m->vocab},
        {&s->rounded, most * (dim > hidden ? dim : hidden) / sizeof(float) + 1},
    };
    const size_t count = sizeof parts / sizeof parts[0];

    size_t floats = 0;
    for (size_t i = 0; i < count; i++) {
        floats += parts[i].count;
    }
    s->model = m;
    s->team = team;
    s->memory = calloc(floats, sizeof(float));
    if (!s->memory) {
        return false;
    }
    float *at = s->memory;
    for (size_t i = 0; i < count; i++) {
        *parts[i].start = at;
        at += parts[i].count;
    }
    return true;
}

void session_close(struct session *s) {
    free(s->memory);
}

static void normalize_one(float *out, const float *x, const float *weight, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(sum / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * scale * weight[i];
    }
}

static void normalize(float *out, const float *x, const float *weight, int n, int count) {
    for (int i = 0; i < count; i++) {
        normalize_one(out + (long)i * n, x + (long)i * n, weight, n);
    }
}

static void add(float *x, const float *change, int n) {
    for (int i = 0; i < n; i++) {
        x[i] += change[i];
    }
}

// Marks the position by turning each neighbouring pair of values, slower for later pairs.
static void rotate(float *heads, int count, int size, int position) {
    for (int i = 0; i < size; i += 2) {
        const float angle = (float)position * powf(10000.0f, -(float)i / (float)size);
        const float c = cosf(angle);
        const float s = sinf(angle);
        for (int h = 0; h < count; h++) {
            float *pair = heads + h * size + i;
            const float even = pair[0];
            const float odd = pair[1];
            pair[0] = even * c - odd * s;
            pair[1] = even * s + odd * c;
        }
    }
}

// Mixes the values of all positions so far, weighted by how well their keys match the query.
static void attend(float *out, const float *query, const float *keys, const float *values,
                   float *scores, int size, int stride, int position) {
    for (int p = 0; p <= position; p++) {
        const float *key = keys + (long)p * stride;
        float dot = 0.0f;
        for (int i = 0; i < size; i++) {
            dot += query[i] * key[i];
        }
        scores[p] = dot / sqrtf((float)size);
    }
    softmax(scores, position + 1);
    memset(out, 0, (size_t)size * sizeof *out);
    for (int p = 0; p <= position; p++) {
        const float *value = values + (long)p * stride;
        for (int i = 0; i < size; i++) {
            out[i] += scores[p] * value[i];
        }
    }
}

// Multiplies each row of x[count][cols] by the `rows` rows of w that start at row `from`.
static void multiply(struct session *s, float *out, struct matrix w, long from, const float *x, int rows, int cols,
                     int count) {
    struct matrix input = {.floats = x};
    float scales[MOST_TOKENS];
    if (!w.floats) {
        int8_t *bytes = (int8_t *)s->rounded;
        for (int i = 0; i < count; i++) {
            round_row(bytes + (long)i * cols, &scales[i], x + (long)i * cols, cols);
        }
        input = (struct matrix){.bytes = bytes, .scales = scales};
    }
    team_multiply(s->team, out, matrix_from(w, from, cols), input, rows, cols, count);
}

static void attention(struct session *s, int layer, int position, int count) {
    const struct model *m = s->model;
    const int size = m->dim / m->heads;
    const int shared = size * m->kv_heads;
    const int sharing = m->heads / m->kv_heads;
    const long square = (long)layer * m->dim;
    const long narrow = (long)layer * shared;
    float *keys = s->keys + (long)layer * m->context * shared;
    float *values = s->values + (long)layer * m->context * shared;
    const long first = (long)position * shared;

    multiply(s, s->query, m->query, square, s->normed, m->dim, m->dim, count);
    multiply(s, keys + first, m->key, narrow, s->normed, shared, m->dim, count);
    multiply(s, values + first, m->value, narrow, s->normed, shared, m->dim, count);
    for (int i = 0; i < count; i++) { // all keys first: each token also looks at those before it in the group
        rotate(s->query + (long)i * m->dim, m->heads, size, position + i);
        rotate(keys + first + (long)i * shared, m->kv_heads, size, position + i);
    }
    for (int i = 0; i < count; i++) {
        for (int h = 0; h < m->heads; h++) {
            const int from = h / sharing * size;
            const long to = (long)i * m->dim + h * size;
            attend(s->mixed + to, s->query + to, keys + from, values + from, s->scores, size, shared, position + i);
        }
    }
    multiply(s, s->change, m->attention_out, square, s->mixed, m->dim, m->dim, count);
}

static void feed_forward(struct session *s, int layer, int count) {
    const struct model *m = s->model;
    const long wide = (long)layer * m->hidden;
    multiply(s, s->gate, m->gate, wide, s->normed, m->hidden, m->dim, count);
    multiply(s, s->up, m->up, wide, s->normed, m->hidden, m->dim, count);
    for (int i = 0; i < count * m->hidden; i++) {
        s->gate[i] = s->gate[i] / (1.0f + expf(-s->gate[i])) * s->up[i];
    }
    multiply(s, s->change, m->down, (long)layer * m->dim, s->gate, m->dim, m->hidden, count);
}

float *forward(struct session *s, const int *tokens, int count, int position, int wanted) {
    const struct model *m = s->model;
    for (int i = 0; i < count; i++) {
        read_row(s->state + (long)i * m->dim, m->embedding, tokens[i], m->dim);
    }
    for (int layer = 0; layer < m->layers; layer++) {
        const long norm = (long)layer * m->dim;
        normalize(s->normed, s->state, m->attention_norm + norm, m->dim, count);
        attention(s, layer, position, count);
        add(s->state, s->change, count * m->dim);
        normalize(s->normed, s->state, m->hidden_norm + norm, m->dim, count);
        feed_forward(s, layer, count);
        add(s->state, s->change, count * m->dim);
    }
    normalize(s->normed, s->state + (long)(count - wanted) * m->dim, m->final_norm, m->dim, wanted);
    multiply(s, s->logits, m->output, 0, s->normed, m->vocab, m->dim, wanted);
    return s->logits;
}
