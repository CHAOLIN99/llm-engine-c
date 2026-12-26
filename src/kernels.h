#ifndef KERNELS_H
#define KERNELS_H

// out[rows] = w[rows][cols] * x[cols], with w stored row by row.
typedef void matvec(float *out, const float *w, const float *x, int rows, int cols);

matvec matvec_plain; // the reference for every other one

// Returns the matvec called "plain" or "accelerate", or NULL. Call it on the thread that will use it.
matvec *matvec_named(const char *name);

// Turns scores into probabilities that add up to 1.
void softmax(float *x, int n);

#endif
