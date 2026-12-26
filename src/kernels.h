#ifndef KERNELS_H
#define KERNELS_H

// out[rows] = w[rows][cols] * x[cols], with w stored row by row.
void matvec_plain(float *out, const float *w, const float *x, int rows, int cols);

void matvec_copy(float *out, const float *w, const float *x, int rows, int cols);
#endif
int planted_unused(int a);
