#include <Accelerate/Accelerate.h>
#include <float.h>
#include <math.h>

#include "expect.h"
#include "kernels.h"

// Two ways of adding the same `cols` products can differ by about this much per unit of their total size.
static float rounding(int cols) {
    return (float)cols * FLT_EPSILON;
}

static void compare(matvec *fast, int rows, int cols) {
    float *w = malloc((size_t)rows * (size_t)cols * sizeof *w);
    float *x = malloc((size_t)cols * sizeof *x);
    float *want = malloc((size_t)rows * sizeof *want);
    float *got = malloc((size_t)rows * sizeof *got);
    EXPECT(w && x && want && got);
    for (long i = 0; i < (long)rows * cols; i++) {
        w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    for (int i = 0; i < cols; i++) {
        x[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    for (int r = 0; r < rows; r++) {
        got[r] = NAN; // whatever was there must not matter
    }
    matvec_plain(want, w, x, rows, cols);
    fast(got, w, x, rows, cols);
    for (int r = 0; r < rows; r++) {
        float size = 0;
        for (int c = 0; c < cols; c++) {
            size += fabsf(w[(long)r * cols + c] * x[c]);
        }
        EXPECT(fabsf(got[r] - want[r]) <= rounding(cols) * size);
    }
    free(w);
    free(x);
    free(want);
    free(got);
}

int main(void) {
    // Not square, so swapping rows and columns fails. Small whole numbers, so the sums are exact.
    const float w[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {1, -2, 10};
    float out[2];
    matvec_plain(out, w, x, 2, 3);
    EXPECT(out[0] == 27 && out[1] == 54);

    // Sizes around the groups of 4, 8 and 16 that fast kernels work in, then two from stories15M.
    for (int rows = 1; rows <= 18; rows++) {
        for (int cols = 1; cols <= 18; cols++) {
            compare(matvec_named("accelerate"), rows, cols);
        }
    }
    compare(matvec_named("accelerate"), 768, 288);
    compare(matvec_named("accelerate"), 32000, 288);

    EXPECT(matvec_named("plain") == matvec_plain);
    EXPECT(matvec_named("accelerate") != matvec_plain);
    EXPECT(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED);
    EXPECT(!matvec_named("fast"));
    puts("kernels ok");
    return 0;
}
