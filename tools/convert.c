// Writes a model with 32-bit weights as one with 8-bit or 4-bit weights. src/model.h describes the file.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void write_matrix(FILE *out, int bits, struct matrix w, long rows, int cols) {
    const size_t size = (size_t)(bits == 4 ? packed_size(cols) : cols); // of one row
    const size_t count = bits == 4 ? 2 : 1;                             // of its scales
    char *bytes = malloc((size_t)rows * size);
    float *scales = malloc((size_t)rows * count * sizeof *scales);
    if (!bytes || !scales) {
        fail("weights", "not enough memory");
    }
    for (size_t r = 0; r < (size_t)rows; r++) {
        const float *row = w.floats + r * (size_t)cols;
        if (bits == 4) {
            pack_row((uint8_t *)bytes + r * size, scales + r * count, row, cols);
        } else {
            round_row((int8_t *)bytes + r * size, scales + r, row, cols);
        }
        if (isnan(scales[r * count])) {
            fail("weights", "a value is not finite, or too large");
        }
    }
    write_part(out, scales, (size_t)rows * count * sizeof *scales);
    write_part(out, bytes, (size_t)rows * size);
    free(bytes);
    free(scales);
}

// Returns 8 or 4, or 0 when the arguments are wrong.
static int read_bits(int argc, char **argv) {
    if (argc == 3) {
        return 8;
    }
    if (argc != 4 || (strcmp(argv[3], "8") != 0 && strcmp(argv[3], "4") != 0)) {
        return 0;
    }
    return argv[3][0] - '0';
}

int main(int argc, char **argv) {
    const int bits = read_bits(argc, argv);
    if (!bits) {
        fputs("usage: convert model.bin new-model [8|4]   (bits per weight, default 8)\n", stderr);
        return 2;
    }
    struct model m;
    const char *error = model_open(&m, argv[1]);
    if (error || m.bits != 32) {
        fail(argv[1], error ? error : "its weights are already smaller");
    }
    if (m.dim > MODEL_LONGEST_ROW || m.hidden > MODEL_LONGEST_ROW) {
        fail(argv[1], "its rows are too long for 8-bit or 4-bit weights");
    }
    FILE *out = fopen(argv[2], "wbx"); // x: never replace a file, least of all the one being read
    if (!out) {
        fail(argv[2], "cannot create it, or it already exists");
    }
    unfinished = argv[2];
    const bool separate = m.output.floats != m.embedding.floats;
    const int32_t header[MODEL_HEADER] = {MODEL_MAGIC, 1,         bits,    m.dim,     m.hidden, m.layers,
                                          m.heads,     m.kv_heads, m.vocab, m.context, separate};
    const long layers = m.layers;
    const long shared = layers * (m.dim / m.heads * m.kv_heads);
    const size_t norm = (size_t)m.dim * sizeof(float);
    write_part(out, header, sizeof header);
    write_part(out, m.attention_norm, (size_t)layers * norm);
    write_part(out, m.hidden_norm, (size_t)layers * norm);
    write_part(out, m.final_norm, norm);
    write_matrix(out, bits, m.embedding, m.vocab, m.dim);
    write_matrix(out, bits, m.query, layers * m.dim, m.dim);
    write_matrix(out, bits, m.key, shared, m.dim);
    write_matrix(out, bits, m.value, shared, m.dim);
    write_matrix(out, bits, m.attention_out, layers * m.dim, m.dim);
    write_matrix(out, bits, m.gate, layers * m.hidden, m.dim);
    write_matrix(out, bits, m.down, layers * m.dim, m.hidden);
    write_matrix(out, bits, m.up, layers * m.hidden, m.dim);
    if (separate) {
        write_matrix(out, bits, m.output, m.vocab, m.dim);
    }
    if (ferror(out) || fclose(out) != 0) {
        fail(argv[2], "could not write all of it");
    }
    model_close(&m);
    return 0;
}
