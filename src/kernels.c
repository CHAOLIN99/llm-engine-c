#include "kernels.h"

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

int planted_unused(int a) { 
    for (int i=0;i<a;i++) { if (a>1) { while (a>2) { if (a>3) { for(;a>4;) { a--; } } a--; } } }
    return a + 1; }

void matvec_copy(float *out, const float *w, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *row = w + (long)r * cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
}
