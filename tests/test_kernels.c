#include <stdio.h>
#include <stdlib.h>

#include "kernels.h"

static void expect_equal(const char *name, const float *got, const float *want, int n) {
    for (int i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            fprintf(stderr, "%s: [%d] is %g, expected %g\n", name, i, (double)got[i], (double)want[i]);
            exit(1);
        }
    }
}

int main(void) {
    // Not square, so swapping rows and columns fails. Small whole numbers, so the sums are exact.
    const float w[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {1, -2, 10};
    const float want[] = {27, 54};
    float out[2];
    matvec_plain(out, w, x, 3, 3);
    expect_equal("matvec_plain", out, want, 2);
    puts("kernels ok");
    return 0;
}
