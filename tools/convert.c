// Writes a model with 32-bit weights as one with 8-bit weights. src/model.h describes the file.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "model.h"

static const char *unfinished; // the new file, once it exists

static void fail(const char *path, const char *error) {
    if (unfinished) {
        remove(unfinished);
    }
    fprintf(stderr, "convert: %s: %s\n", path, error);
    exit(1);
}

// Writes one part, and zeros up to the next multiple of 64 bytes. main checks for write errors.
static void write_part(FILE *out, const void *bytes, size_t size) {
    static const char zeros[64];
    fwrite(bytes, 1, size, out);
    fwrite(zeros, 1, (64 - size % 64) % 64, out);
}

static void write_matrix(FILE *out, struct matrix w, long rows, int cols) {
    int8_t *bytes = malloc((size_t)rows * (size_t)cols);
    float *scales = malloc((size_t)rows * sizeof *scales);
    if (!bytes || !scales) {
        fail("weights", "not enough memory");
    }
    for (long r = 0; r < rows; r++) {
        round_row(bytes + r * cols, &scales[r], w.floats + r * cols, cols);
        if (isnan(scales[r])) {
            fail("weights", "a value is not a finite number");
        }
    }
    write_part(out, scales, (size_t)rows * sizeof *scales);
    write_part(out, bytes, (size_t)rows * (size_t)cols);
    free(bytes);
    free(scales);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fputs("usage: convert model.bin new-model.q8\n", stderr);
        return 2;
    }
    struct model m;
    const char *error = model_open(&m, argv[1]);
    if (error || m.bits != 32) {
        fail(argv[1], error ? error : "already has 8-bit weights");
    }
    if (m.dim > MODEL_LONGEST_ROW || m.hidden > MODEL_LONGEST_ROW) {
        fail(argv[1], "its rows are too long for 8-bit weights");
    }
    FILE *out = fopen(argv[2], "wbx"); // x: never replace a file, least of all the one being read
    if (!out) {
        fail(argv[2], "cannot create it, or it already exists");
    }
    unfinished = argv[2];
    const bool separate = m.output.floats != m.embedding.floats;
    const int32_t header[MODEL_HEADER] = {MODEL_MAGIC, 1,         8,       m.dim,     m.hidden, m.layers,
                                          m.heads,     m.kv_heads, m.vocab, m.context, separate};
    const long layers = m.layers;
    const long shared = layers * (m.dim / m.heads * m.kv_heads);
    const size_t norm = (size_t)m.dim * sizeof(float);
    write_part(out, header, sizeof header);
    write_part(out, m.attention_norm, (size_t)layers * norm);
    write_part(out, m.hidden_norm, (size_t)layers * norm);
    write_part(out, m.final_norm, norm);
    write_matrix(out, m.embedding, m.vocab, m.dim);
    write_matrix(out, m.query, layers * m.dim, m.dim);
    write_matrix(out, m.key, shared, m.dim);
    write_matrix(out, m.value, shared, m.dim);
    write_matrix(out, m.attention_out, layers * m.dim, m.dim);
    write_matrix(out, m.gate, layers * m.hidden, m.dim);
    write_matrix(out, m.down, layers * m.dim, m.hidden);
    write_matrix(out, m.up, layers * m.hidden, m.dim);
    if (separate) {
        write_matrix(out, m.output, m.vocab, m.dim);
    }
    if (ferror(out) || fclose(out) != 0) {
        fail(argv[2], "could not write all of it");
    }
    model_close(&m);
    return 0;
}
