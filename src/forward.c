#include "forward.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"

bool session_open(struct session *s, const struct model *m) {
    const size_t dim = (size_t)m->dim;
    const size_t hidden = (size_t)m->hidden;
    const size_t context = (size_t)m->context;
    const size_t cache = (size_t)m->layers * context * (dim / (size_t)m->heads * (size_t)m->kv_heads);
    const struct {
        float **start;
        size_t count;
    } parts[] = {
        {&s->keys, cache},
        {&s->values, cache},
        {&s->state, dim},
        {&s->normed, dim},
        {&s->query, dim},
        {&s->mixed, dim},
        {&s->change, dim},
        {&s->gate, hidden},
        {&s->up, hidden},
        {&s->scores, context},
        {&s->logits, (size_t)m->vocab},
    };
    const size_t count = sizeof parts / sizeof parts[0];

    size_t floats = 0;
    for (size_t i = 0; i < count; i++) {
        floats += parts[i].count;
    }
    s->model = m;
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

static void normalize(float *out, const float *x, const float *weight, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(sum / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) {
        out[i] = x[i] * scale * weight[i];
    }
}

static void softmax(float *x, int n) {
    float largest = x[0];
    for (int i = 1; i < n; i++) {
        largest = fmaxf(largest, x[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - largest); // subtracting keeps expf from overflowing
        sum += x[i];
    }
    for (int i = 0; i < n; i++) {
        x[i] /= sum;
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

static void attention(struct session *s, int layer, int position) {
    const struct model *m = s->model;
    const int size = m->dim / m->heads;
    const int shared = size * m->kv_heads;
    const int sharing = m->heads / m->kv_heads;
    const long square = (long)layer * m->dim * m->dim;
    const long narrow = (long)layer * shared * m->dim;
    float *keys = s->keys + (long)layer * m->context * shared;
    float *values = s->values + (long)layer * m->context * shared;
    float *key = keys + (long)position * shared;

    matvec_plain(s->query, m->query + square, s->normed, m->dim, m->dim);
    matvec_plain(key, m->key + narrow, s->normed, shared, m->dim);
    matvec_plain(values + (long)position * shared, m->value + narrow, s->normed, shared, m->dim);
    rotate(s->query, m->heads, size, position);
    rotate(key, m->kv_heads, size, position);
    for (int h = 0; h < m->heads; h++) {
        const int from = h / sharing * size;
        attend(s->mixed + h * size, s->query + h * size, keys + from, values + from, s->scores, size, shared,
               position);
    }
    matvec_plain(s->change, m->attention_out + square, s->mixed, m->dim, m->dim);
}

static void feed_forward(struct session *s, int layer) {
    const struct model *m = s->model;
    const long wide = (long)layer * m->dim * m->hidden;
    matvec_plain(s->gate, m->gate + wide, s->normed, m->hidden, m->dim);
    matvec_plain(s->up, m->up + wide, s->normed, m->hidden, m->dim);
    for (int i = 0; i < m->hidden; i++) {
        s->gate[i] = s->gate[i] / (1.0f + expf(-s->gate[i])) * s->up[i];
    }
    matvec_plain(s->change, m->down + wide, s->gate, m->dim, m->hidden);
}

const float *forward(struct session *s, int token, int position) {
    const struct model *m = s->model;
    memcpy(s->state, m->embedding + (long)token * m->dim, (size_t)m->dim * sizeof *s->state);
    for (int layer = 0; layer < m->layers; layer++) {
        const long norm = (long)layer * m->dim;
        normalize(s->normed, s->state, m->attention_norm + norm, m->dim);
        attention(s, layer, position);
        add(s->state, s->change, m->dim);
        normalize(s->normed, s->state, m->hidden_norm + norm, m->dim);
        feed_forward(s, layer);
        add(s->state, s->change, m->dim);
    }
    normalize(s->normed, s->state, m->final_norm, m->dim);
    matvec_plain(s->logits, m->output, s->normed, m->vocab, m->dim);
    return s->logits;
}
