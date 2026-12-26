#include "expect.h"
#include "kernels.h"

int main(void) {
    // Not square, so swapping rows and columns fails. Small whole numbers, so the sums are exact.
    const float w[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {1, -2, 10};
    float out[2];
    matvec_plain(out, w, x, 2, 3);
    EXPECT(out[0] == 27 && out[1] == 54);
    puts("kernels ok");
    return 0;
}
