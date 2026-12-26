#include "kernels.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <string.h>

void matvec_plain(float *out, const float *w, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *row = w + (long)r * cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
}

static void matvec_accelerate(float *out, const float *w, const float *x, int rows, int cols) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, w, cols, x, 1, 0.0f, out, 1);
}

matvec *matvec_named(const char *name) {
    if (strcmp(name, "plain") == 0) {
        return matvec_plain;
    }
    if (strcmp(name, "accelerate") == 0 && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0) {
        return matvec_accelerate;
    }
    return NULL;
}

void softmax(float *x, int n) {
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
