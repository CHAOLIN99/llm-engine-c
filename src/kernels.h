#ifndef KERNELS_H
#define KERNELS_H

#include <stdint.h>

// Values stored row by row: floats, or whole numbers from -127 to 127 with one scale per row.
// A broken model file can hold -128 too. model_open refuses rows of bytes so long that a sum of products
// would not fit in 32 bits.
struct matrix {
    const float *floats; // NULL when the values are bytes
    const int8_t *bytes;
    const float *scales; // for bytes: value = byte * scale of its row
};

// The same matrix without its first `rows` rows.
struct matrix matrix_from(struct matrix m, long rows, int cols);

// Rounds one row to bytes. The scale is NaN when a value is not finite, so that errors stay visible.
void round_row(int8_t *bytes, float *scale, const float *row, int cols);

// out[rows] = w[rows][cols] * x[cols]. x is a matrix of one row, of the same kind as w.
typedef void matvec(float *out, struct matrix w, struct matrix x, int rows, int cols);

matvec matvec_plain; // the reference for every other one

// Returns the matvec called "plain", "accelerate" (32 bits) or "neon" (8 bits), or NULL if there is none
// for weights of this many bits. Call it on the thread that will use it.
matvec *matvec_named(const char *name, int bits);

// Turns scores into probabilities that add up to 1.
void softmax(float *x, int n);

#endif
