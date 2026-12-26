#include "model.h"

#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { HEADER_FIELDS = 7, HEADER_BYTES = HEADER_FIELDS * 4 };

// Far above any model that fits in memory, and small enough that sizes cannot overflow 64 bits.
static const int32_t MAX_FIELD = 1 << 18;

static const char *read_header(struct model *m, const int32_t *header, bool *separate_output) {
    int32_t fields[HEADER_FIELDS];
    for (int i = 0; i < HEADER_FIELDS; i++) {
        fields[i] = header[i];
    }
    *separate_output = fields[5] < 0;
    if (*separate_output && fields[5] >= -MAX_FIELD) {
        fields[5] = -fields[5];
    }
    for (int i = 0; i < HEADER_FIELDS; i++) {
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

static const char *find_weights(struct model *m, bool separate_output) {
    const int64_t dim = m->dim;
    const int64_t layers = m->layers;
    const int64_t head = dim / m->heads;
    const int64_t square = layers * dim * dim;
    const int64_t shared = layers * dim * head * m->kv_heads;
    const int64_t wide = layers * dim * m->hidden;
    const float *positions; // two tables from an older version of the format, unused

    // In file order.
    const struct {
        const float **start;
        int64_t count;
    } parts[] = {
        {&m->embedding, m->vocab * dim},
        {&m->attention_norm, layers * dim},
        {&m->query, square},
        {&m->key, shared},
        {&m->value, shared},
        {&m->attention_out, square},
        {&m->hidden_norm, layers * dim},
        {&m->gate, wide},
        {&m->down, wide},
        {&m->up, wide},
        {&m->final_norm, dim},
        {&positions, m->context * head},
        {&m->output, separate_output ? m->vocab * dim : 0},
    };
    const int count = sizeof parts / sizeof parts[0];

    int64_t floats = 0;
    for (int i = 0; i < count; i++) {
        floats += parts[i].count;
    }
    if ((int64_t)m->map_size != HEADER_BYTES + floats * (int64_t)sizeof(float)) {
        return "the file size does not match its header: cut off, or not a model file";
    }

    const float *at = (const float *)m->map + HEADER_FIELDS;
    for (int i = 0; i < count; i++) {
        *parts[i].start = at;
        at += parts[i].count;
    }
    if (!separate_output) {
        m->output = m->embedding;
    }
    return NULL;
}

const char *model_open(struct model *m, const char *path) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return "cannot open the file";
    }
    struct stat info;
    const bool sized = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= HEADER_BYTES;
    void *map = sized ? mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (!sized) {
        return "not a model file: a folder, or too short";
    }
    if (map == MAP_FAILED) {
        return "cannot map the file into memory";
    }
    m->map = map;
    m->map_size = (size_t)info.st_size;

    bool separate_output;
    const char *error = read_header(m, map, &separate_output);
    if (!error) {
        error = find_weights(m, separate_output);
    }
    if (error) {
        model_close(m);
    }
    return error;
}

void model_close(struct model *m) {
    munmap(m->map, m->map_size);
}
