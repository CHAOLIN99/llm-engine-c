#include <Accelerate/Accelerate.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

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
    const struct matrix weights = {.floats = w};
    const struct matrix input = {.floats = x};
    matvec_plain(want, weights, input, rows, cols);
    fast(got, weights, input, rows, cols);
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

// Whole numbers add up exactly, so here the results must be the same to the last bit.
static void compare_bytes(matvec *fast, int rows, int cols, bool largest) {
    int8_t *w = malloc((size_t)rows * (size_t)cols);
    int8_t *x = malloc((size_t)cols);
    float *scales = malloc((size_t)rows * sizeof *scales);
    float *want = malloc((size_t)rows * sizeof *want);
    float *got = calloc((size_t)rows, sizeof *got);
    EXPECT(w && x && scales && want && got);
    for (long i = 0; i < (long)rows * cols; i++) {
        w[i] = (int8_t)(largest ? -128 : rand() % 256 - 128);
    }
    for (int i = 0; i < cols; i++) {
        x[i] = (int8_t)(largest ? -127 : rand() % 255 - 127);
    }
    for (int r = 0; r < rows; r++) {
        scales[r] = (float)rand() / (float)RAND_MAX;
    }
    const struct matrix weights = {.bytes = w, .scales = scales};
    const struct matrix input = {.bytes = x, .scales = &(const float){0.3f}};
    matvec_plain(want, weights, input, rows, cols);
    fast(got, weights, input, rows, cols);
    EXPECT(memcmp(got, want, (size_t)rows * sizeof *got) == 0);
    free(w);
    free(x);
    free(scales);
    free(want);
    free(got);
}

static void test_rounding(void) {
    int8_t bytes[4];
    float scale;
    round_row(bytes, &scale, (const float[]){0.5f, -2.54f, 0.011f, 1}, 4);
    EXPECT(fabsf(scale - 0.02f) < 1e-8f);
    EXPECT(bytes[0] == 25 && bytes[1] == -127 && bytes[2] == 1 && bytes[3] == 50);
    round_row(bytes, &scale, (const float[]){0, 0, 0, 0}, 4);
    EXPECT(scale == 0 && bytes[0] == 0 && bytes[3] == 0);
    round_row(bytes, &scale, (const float[]){1e-37f, 1e-37f, 0, 0}, 4); // the scale is too small to divide by exactly
    EXPECT(scale > 0 && scale < FLT_MIN && bytes[0] == 0);
    round_row(bytes, &scale, (const float[]){3e38f, 3e38f, 3e38f, -3e38f}, 4); // the sum is not finite, each value is
    EXPECT(bytes[0] == 127 && bytes[3] == -127);
    round_row(bytes, &scale, (const float[]){1, NAN, 0, 0}, 4);
    EXPECT(isnan(scale));
    round_row(bytes, &scale, (const float[]){1, 0, 0, -INFINITY}, 4);
    EXPECT(isnan(scale));
}

static void test_bytes(void) {
    const struct matrix w = {.bytes = (const int8_t[]){1, 2, 3, 4, 5, 6, 127, 127, -127},
                             .scales = (const float[]){2, 0.5f, 1}};
    const struct matrix x = {.bytes = (const int8_t[]){1, -2, 10}, .scales = (const float[]){4}};
    float out[2];
    matvec_plain(out, w, x, 2, 3);
    EXPECT(out[0] == 27 * 2 * 4 && out[1] == 54 * 0.5f * 4);
    matvec_plain(out, matrix_from(w, 2, 3), x, 1, 3);
    EXPECT(out[0] == 127 * (1 - 2 - 10) * 4);

    enum { WIDE = 140000 }; // the sum does not fit in 32 bits
    static int8_t largest[WIDE];
    memset(largest, 127, sizeof largest);
    const struct matrix wide = {.bytes = largest, .scales = (const float[]){1}};
    matvec_plain(out, wide, wide, 1, WIDE);
    EXPECT(out[0] == (float)(127L * 127 * WIDE));
}

static float unpacked(const uint8_t *packed, const float *scales, int cols, int c) {
    const int groups = (cols + 31) / 32;
    const uint8_t both = packed[2 * groups + c / 32 * 16 + c % 16];
    const int level = c % 32 < 16 ? both & 15 : both >> 4;
    return (float)(level * packed[c / 32]) * scales[0] + (float)((const int8_t *)packed)[groups + c / 32] * scales[1];
}

static void test_packing(void) {
    enum { COLS = 40 }; // a whole group and a part of one
    uint8_t packed[2 * 18];
    float scales[2];
    float row[COLS];
    EXPECT(packed_size(32) == 18 && packed_size(COLS) == sizeof packed);

    // 16 even levels fit exactly, below and above zero. The rest of the last group is zeros.
    for (int low = -20; low <= 20; low += 40) {
        for (int c = 0; c < COLS; c++) {
            row[c] = (float)(c < 32 ? c * 7 % 16 + low : c % 2 * 15);
        }
        pack_row(packed, scales, row, COLS);
        for (int c = 0; c < 64; c++) {
            EXPECT(fabsf(unpacked(packed, scales, COLS, c) - (c < COLS ? row[c] : 0)) < 1e-5f);
        }
    }

    // One far value: fitting must beat 16 levels over the full range, and stay near every value.
    float error = 0;
    float full_range = 0;
    for (int c = 0; c < COLS; c++) {
        row[c] = c == 3 ? 3.0f : (float)rand() / (float)RAND_MAX - 0.5f;
    }
    pack_row(packed, scales, row, COLS);
    for (int c = 0; c < 32; c++) {
        const float step = 3.5f / 15;
        const float simple = roundf((row[c] + 0.5f) / step) * step - 0.5f;
        error += powf(unpacked(packed, scales, COLS, c) - row[c], 2);
        full_range += powf(simple - row[c], 2);
    }
    printf("packing: squared error %g, over the full range %g\n", (double)error, (double)full_range);
    EXPECT(error < 0.9f * full_range);

    row[39] = INFINITY;
    pack_row(packed, scales, row, COLS);
    EXPECT(isnan(scales[0]) && isnan(scales[1]));
    memset(row, 0, sizeof row);
    pack_row(packed, scales, row, COLS);
    EXPECT(scales[0] == 0 && scales[1] == 0 && unpacked(packed, scales, COLS, 0) == 0);
}

// Compares with the unpacked weights, multiplied one by one.
static void test_packed_matvec(void) {
    enum { ROWS = 5, COLS = 83 };
    uint8_t packed[ROWS * 54];
    float scales[ROWS * 2];
    int8_t x[COLS];
    float out[ROWS];
    EXPECT(packed_size(COLS) == 54);
    for (size_t i = 0; i < sizeof packed; i++) {
        packed[i] = (uint8_t)rand();
    }
    for (int r = 0; r < ROWS * 2; r++) {
        scales[r] = (float)rand() / (float)RAND_MAX;
    }
    for (int c = 0; c < COLS; c++) {
        x[c] = (int8_t)(rand() % 255 - 127);
    }
    const struct matrix w = {.packed = packed, .scales = scales};
    matvec_plain(out, w, (struct matrix){.bytes = x, .scales = (const float[]){0.5f}}, ROWS, COLS);
    for (int r = 0; r < ROWS; r++) {
        double sum = 0;
        double size = 0;
        for (int c = 0; c < COLS; c++) {
            const double product = (double)unpacked(packed + r * 54, scales + r * 2, COLS, c) * x[c] * 0.5;
            sum += product;
            size += fabs(product);
        }
        EXPECT(fabs((double)out[r] - sum) <= 1e-6 * size);
    }
}

int main(void) {
    // Not square, so swapping rows and columns fails. Small whole numbers, so the sums are exact.
    const float w[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {1, -2, 10};
    float out[2];
    matvec_plain(out, (struct matrix){.floats = w}, (struct matrix){.floats = x}, 2, 3);
    EXPECT(out[0] == 27 && out[1] == 54);

    // Sizes around the groups of 4, 8 and 16 that fast kernels work in, then two from stories15M.
    for (int rows = 1; rows <= 18; rows++) {
        for (int cols = 1; cols <= 18; cols++) {
            compare(matvec_named("accelerate", 32), rows, cols);
        }
    }
    for (int rows = 1; rows <= 9; rows++) {
        for (int cols = 1; cols <= 70; cols++) {
            compare_bytes(matvec_named("neon", 8), rows, cols, false);
        }
    }
    compare_bytes(matvec_named("neon", 8), 4, 1 << 17, true); // the longest row that model_open accepts
    compare(matvec_named("accelerate", 32), 768, 288);
    compare(matvec_named("accelerate", 32), 32000, 288);

    test_rounding();
    test_bytes();
    test_packing();
    test_packed_matvec();
    EXPECT(matvec_named("plain", 32) == matvec_plain);
    EXPECT(matvec_named("accelerate", 32) != matvec_plain);
    EXPECT(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED);
    EXPECT(!matvec_named("fast", 32) && !matvec_named("accelerate", 8) && !matvec_named("neon", 32));
    EXPECT(matvec_named("neon", 8) != matvec_plain);
    puts("kernels ok");
    return 0;
}
