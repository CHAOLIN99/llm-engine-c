#ifndef KERNELS_H
#define KERNELS_H

// out[rows] = w[rows][cols] * x[cols], with w stored row by row.
void matvec_plain(float *out, const float *w, const float *x, int rows, int cols);

// Turns scores into probabilities that add up to 1.
void softmax(float *x, int n);

#endif
