#include "model.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { FIELDS = 7 };

// Far above any model that fits in memory, and small enough that sizes cannot overflow 64 bits.
static const int32_t MAX_FIELD = 1 << 18;

struct part {
    struct matrix *matrix; // or NULL for a norm
    const float **norm;
    int64_t rows;
    int cols;
};

static const char *read_fields(struct model *m, const int32_t fields[FIELDS]) {
    for (int i = 0; i < FIELDS; i++) {
        if (fields[i] < 1 || fields[i] > MAX_FIELD) {
            return "not a model file: a header value is out of range";
        }
    }
    m->dim = fields[0];
    m->hidden = fields[1];
    m->layers = fields[2];
    m->heads = fields[3];
    m->kv_heads = fields[4];
    m->vocab = fields[5];
    m->context = fields[6];
    // Rotary positions act on pairs, so a head needs an even size.
    if (m->dim % m->heads != 0 || m->dim / m->heads % 2 != 0 || m->heads % m->kv_heads != 0) {
        return "not a model file: the head counts do not fit the model size";
    }
    return NULL;
}

static const char *read_header(struct model *m, bool *separate_output) {
    int32_t header[MODEL_HEADER] = {0};
    memcpy(header, m->file.bytes, m->file.size < sizeof header ? m->file.size : sizeof header);
    if (header[0] != MODEL_MAGIC) {
        m->bits = 32;
        *separate_output = header[5] < 0;
        if (*separate_output && header[5] >= -MAX_FIELD) {
            header[5] = -header[5];
        }
        return read_fields(m, header);
    }
    m->bits = header[2];
    *separate_output = header[10] == 1;
    static const int32_t zeros[MODEL_HEADER - 11];
    if (header[1] != 1 || (m->bits != 8 && m->bits != 4) || (header[10] != 0 && header[10] != 1) ||
        memcmp(header + 11, zeros, sizeof zeros) != 0) {
        return "a model file of a kind this version cannot read";
    }
    const char *error = read_fields(m, header + 3);
    if (!error && (m->dim > MODEL_LONGEST_ROW || m->hidden > MODEL_LONGEST_ROW)) {
        return "its rows are too long for 8-bit or 4-bit weights";
    }
    return error;
}

// Returns the size of the file. With `place`, also points the parts into it.
static int64_t lay_out_floats(const struct model *m, const struct part *parts, int count, bool place) {
    int64_t at = FIELDS * (int64_t)sizeof(int32_t);
    for (int i = 0; i < count; i++) {
        if (place) {
            const float *start = (const float *)m->file.bytes + at / (int64_t)sizeof(float);
            if (parts[i].matrix) {
                *parts[i].matrix = (struct matrix){.floats = start};
            } else {
                *parts[i].norm = start;
            }
        }
        at += parts[i].rows * parts[i].cols * (int64_t)sizeof(float);
    }
    return at;
}

static int64_t padded(int64_t size) {
    return (size + 63) / 64 * 64;
}

static int64_t lay_out_small(const struct model *m, const struct part *parts, int count, bool place) {
    const char *file = m->file.bytes;
    const bool packed = m->bits == 4;
    int64_t at = MODEL_HEADER * (int64_t)sizeof(int32_t);
    for (int i = 0; i < count; i++) {
        if (!parts[i].matrix) {
            if (place) {
                *parts[i].norm = (const float *)(const void *)(file + at);
            }
            at += padded(parts[i].rows * parts[i].cols * (int64_t)sizeof(float));
        }
    }
    for (int i = 0; i < count; i++) {
        if (parts[i].matrix) {
            const int64_t scales = at;
            at += padded(parts[i].rows * (packed ? 2 : 1) * (int64_t)sizeof(float));
            if (place) {
                *parts[i].matrix = (struct matrix){.scales = (const float *)(const void *)(file + scales),
                                                   .bytes = packed ? NULL : (const int8_t *)file + at,
                                                   .packed = packed ? (const uint8_t *)file + at : NULL};
            }
            at += padded(parts[i].rows * (packed ? packed_size(parts[i].cols) : parts[i].cols));
        }
    }
    return at;
}

static const char *find_weights(struct model *m, bool separate_output) {
    const int64_t layers = m->layers;
    const int64_t shared = layers * (m->dim / m->heads * m->kv_heads);
    const float *positions = NULL; // two tables from an older version of the llama2.c format, unused

    // In the order of the llama2.c format.
    const struct part parts[] = {
        {&m->embedding, NULL, m->vocab, m->dim},
        {NULL, &m->attention_norm, layers, m->dim},
        {&m->query, NULL, layers * m->dim, m->dim},
        {&m->key, NULL, shared, m->dim},
        {&m->value, NULL, shared, m->dim},
        {&m->attention_out, NULL, layers * m->dim, m->dim},
        {NULL, &m->hidden_norm, layers, m->dim},
        {&m->gate, NULL, layers * m->hidden, m->dim},
        {&m->down, NULL, layers * m->dim, m->hidden},
        {&m->up, NULL, layers * m->hidden, m->dim},
        {NULL, &m->final_norm, 1, m->dim},
        {NULL, &positions, m->bits == 32 ? m->context : 0, m->dim / m->heads},
        {&m->output, NULL, separate_output ? m->vocab : 0, m->dim},
    };
    const int count = sizeof parts / sizeof parts[0];
    int64_t (*const lay_out)(const struct model *, const struct part *, int, bool) =
        m->bits == 32 ? lay_out_floats : lay_out_small;
    if ((int64_t)m->file.size != lay_out(m, parts, count, false)) {
        return "the file size does not match its header: cut off, or not a model file";
    }
    lay_out(m, parts, count, true);
    if (!separate_output) {
        m->output = m->embedding;
    }
    return NULL;
}

const char *model_open(struct model *m, const char *path) {
    *m = (struct model){0};
    const char *error = file_open(&m->file, path, FIELDS * sizeof(int32_t));
    if (error) {
        return error;
    }
    bool separate_output;
    error = read_header(m, &separate_output);
    if (!error) {
        error = find_weights(m, separate_output);
    }
    if (error) {
        model_close(m);
    }
    return error;
}

void model_close(struct model *m) {
    file_close(&m->file);
}
