#ifndef KERNELS_H
#define KERNELS_H

#include <stdint.h>

// Values stored row by row, in one of three ways: floats, bytes from -127 to 127 with one scale per row,
// or packed into 4 bits. A packed row has groups of GROUP values, the last one filled up with zeros. It
// holds one uint8 per group, its step; one int8 per group, its low; then 16 bytes per group: the low halves
// are its first 16 values, the high halves the others. scales has two numbers per packed row.
// value = (0 to 15) * step * scales[0] + low * scales[1]
// A broken model file can hold -128 too. model_open refuses rows of bytes, and packed ones, longer than
// LONGEST_ROW.
struct matrix {
    const float *floats; // two of these three are NULL
    const int8_t *bytes;
    const uint8_t *packed;
    const float *scales; // for bytes: value = byte * scale of its row
};
enum { GROUP = 32 };
enum { LONGEST_ROW = 1 << 17 }; // a sum of this many products of bytes still fits in 32 bits

// The size of one packed row.
int packed_size(int cols);

// The same matrix without its first `rows` rows.
struct matrix matrix_from(struct matrix m, long rows, int cols);

// Turns one row back into floats.
void read_row(float *out, struct matrix m, long row, int cols);

// Rounds one row to bytes. The scale is NaN when a value is not finite, so that errors stay visible.
void round_row(int8_t *bytes, float *scale, const float *row, int cols);

// Packs one row into packed_size(cols) bytes and two scales. The scales are NaN when a value is not
// finite or too large to pack.
void pack_row(uint8_t *packed, float *scales, const float *row, int cols);

// Multiplies w[rows][cols] by each row of x[inputs][cols], which holds floats for floats and otherwise bytes.
// The results for row i of x are out[i * apart] and the rows - 1 values after it.
// With bytes or packed weights, the fast kernels need cols <= LONGEST_ROW: they size their sums and buffers for it.
typedef void matvec(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int inputs);

matvec matvec_plain; // the reference for every other one

// Returns the matvec called "plain", "accelerate" (32 bits) or "neon" (8 or 4 bits), or NULL if there is none
// for weights of this many bits. Call it on the thread that will use it.
matvec *matvec_named(const char *name, int bits);

// Turns scores into probabilities that add up to 1.
void softmax(float *x, int n);

#endif
