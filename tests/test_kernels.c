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
    const int inputs = 1 + (rows + cols) % 6;
    const int apart = rows + 1;
    float *w = malloc((size_t)rows * (size_t)cols * sizeof *w);
    float *x = malloc((size_t)inputs * (size_t)cols * sizeof *x);
    float *want = malloc((size_t)rows * sizeof *want);
    float *got = malloc((size_t)inputs * (size_t)apart * sizeof *got);
    EXPECT(w && x && want && got);
    for (long i = 0; i < (long)rows * cols; i++) {
        w[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    for (int i = 0; i < inputs * cols; i++) {
        x[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    for (int i = 0; i < inputs * apart; i++) {
        got[i] = NAN; // whatever was there must not matter
    }
    const struct matrix weights = {.floats = w};
    fast(got, apart, weights, (struct matrix){.floats = x}, rows, cols, inputs);
    for (int i = 0; i < inputs; i++) {
        const float *input = x + (long)i * cols;
        matvec_plain(want, rows, weights, (struct matrix){.floats = input}, rows, cols, 1);
        for (int r = 0; r < rows; r++) {
            float size = 0;
            for (int c = 0; c < cols; c++) {
                size += fabsf(w[(long)r * cols + c] * input[c]);
            }
            EXPECT(fabsf(got[i * apart + r] - want[r]) <= rounding(cols) * size);
        }
        EXPECT(isnan(got[i * apart + rows])); // between the results
    }
    free(w);
    free(x);
    free(want);
    free(got);
}

enum { MOST_INPUTS = 6 }; // fast kernels may take several at a time

// Whole numbers add up exactly, so with bytes the results must be the same to the last bit. Each input is
// compared with the plain loops on that input alone. It is random, or the largest there is.
static void compare_exactly(matvec *fast, struct matrix weights, int rows, int cols, int inputs, bool largest) {
    const int apart = rows + 1;
    int8_t *x = malloc((size_t)inputs * (size_t)cols); // no longer than needed, so that reading further is an error
    float scales[MOST_INPUTS];
    float *want = malloc((size_t)rows * sizeof *want);
    float *got = malloc((size_t)inputs * (size_t)apart * sizeof *got);
    EXPECT(x && want && got);
    for (int i = 0; i < inputs * cols; i++) {
        x[i] = (int8_t)(largest ? -127 : rand() % 255 - 127);
    }
    for (int i = 0; i < inputs; i++) {
        scales[i] = (float)rand() / (float)RAND_MAX;
    }
    for (int i = 0; i < inputs * apart; i++) {
        got[i] = NAN;
    }
    fast(got, apart, weights, (struct matrix){.bytes = x, .scales = scales}, rows, cols, inputs);
    for (int i = 0; i < inputs; i++) {
        const struct matrix input = {.bytes = x + (long)i * cols, .scales = &scales[i]};
        matvec_plain(want, rows, weights, input, rows, cols, 1);
        EXPECT(memcmp(got + i * apart, want, (size_t)rows * sizeof *want) == 0);
        EXPECT(isnan(got[i * apart + rows]));
    }
    free(x);
    free(want);
    free(got);
}

static void compare_bytes(int rows, int cols, bool largest) {
    int8_t *w = malloc((size_t)rows * (size_t)cols);
    float *scales = malloc((size_t)rows * sizeof *scales);
    EXPECT(w && scales);
    for (long i = 0; i < (long)rows * cols; i++) {
        w[i] = (int8_t)(largest ? -128 : rand() % 256 - 128);
    }
    for (int r = 0; r < rows; r++) {
        scales[r] = (float)rand() / (float)RAND_MAX;
    }
    const struct matrix weights = {.bytes = w, .scales = scales};
    for (int inputs = 1; inputs <= MOST_INPUTS; inputs++) {
        compare_exactly(matvec_named("neon", 8), weights, rows, cols, inputs, largest);
        compare_exactly(matvec_plain, weights, rows, cols, inputs, largest);
    }
    free(w);
    free(scales);
}

// The same for packed weights. Everything in them is random, also the rest of the last group, which must
// not count. Or the largest sums that a file can give.
static void compare_packed(int rows, int cols, bool largest) {
    const size_t size = (size_t)packed_size(cols);
    const size_t groups = size / 18;
    uint8_t *w = malloc((size_t)rows * size);
    float scales[8];
    EXPECT(w && rows <= 4);
    for (size_t i = 0; i < (size_t)rows * size; i++) {
        const bool low = i % size / groups == 1;
        w[i] = (uint8_t)(!largest ? rand() : low ? 128 : 255);
    }
    for (int i = 0; i < 2 * rows; i++) {
        scales[i] = (float)rand() / (float)RAND_MAX;
    }
    const struct matrix weights = {.packed = w, .scales = scales};
    for (int inputs = 1; inputs <= MOST_INPUTS; inputs++) {
        compare_exactly(matvec_named("neon", 4), weights, rows, cols, inputs, largest);
        compare_exactly(matvec_plain, weights, rows, cols, inputs, largest);
    }
    free(w);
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
    matvec_plain(out, 2, w, x, 2, 3, 1);
    EXPECT(out[0] == 27 * 2 * 4 && out[1] == 54 * 0.5f * 4);
    matvec_plain(out, 1, matrix_from(w, 2, 3), x, 1, 3, 1);
    EXPECT(out[0] == 127 * (1 - 2 - 10) * 4);

    enum { WIDE = 140000 }; // the sum does not fit in 32 bits
    static int8_t largest[WIDE];
    memset(largest, 127, sizeof largest);
    const struct matrix wide = {.bytes = largest, .scales = (const float[]){1}};
    matvec_plain(out, 1, wide, wide, 1, WIDE, 1);
    EXPECT(out[0] == (float)(127L * 127 * WIDE));
}

static float unpacked(const uint8_t *packed, const float *scales, int cols, int c) {
    const int groups = (cols + 31) / 32;
    const uint8_t both = packed[2 * groups + c / 32 * 16 + c % 16];
    const int level = c % 32 < 16 ? both & 15 : both >> 4;
    return (float)(level * packed[c / 32]) * scales[0] + (float)((const int8_t *)packed)[groups + c / 32] * scales[1];
}

enum { PACKED = 40 }; // a whole group and a part of one

static void test_even_levels(void) {
    uint8_t packed[2 * 18];
    float scales[2];
    float row[PACKED];
    EXPECT(packed_size(32) == 18 && packed_size(PACKED) == sizeof packed);
    // 16 even levels fit exactly, below and above zero. The rest of the last group is zeros.
    for (int low = -20; low <= 20; low += 40) {
        for (int c = 0; c < PACKED; c++) {
            row[c] = (float)(c < 32 ? c * 7 % 16 + low : (c + 1) % 2 * 15);
        }
        pack_row(packed, scales, row, PACKED);
        for (int c = 0; c < 64; c++) {
            EXPECT(fabsf(unpacked(packed, scales, PACKED, c) - (c < PACKED ? row[c] : 0)) < 1e-5f);
        }
    }
}

// Packs a row of random values with one far from the others. Adds up the squared errors of its first
// group, and what 16 levels over the full range would give.
static void check_random_row(float *error, float *full_range) {
    uint8_t packed[2 * 18];
    const int8_t *lows = (const int8_t *)packed + 2;
    float scales[2];
    float row[PACKED];
    for (int c = 0; c < PACKED; c++) {
        row[c] = c == 3 ? 3.0f : (float)rand() / (float)RAND_MAX - 0.5f;
    }
    pack_row(packed, scales, row, PACKED);
    for (int c = 0; c < 32; c++) {
        const float step = 3.5f / 15;
        const float simple = roundf((row[c] + 0.5f) / step) * step - 0.5f;
        *error += powf(unpacked(packed, scales, PACKED, c) - row[c], 2);
        *full_range += powf(simple - row[c], 2);
    }
    // The scales use all 8 bits, and each level is the best one for the rounded step and low.
    EXPECT(packed[0] == 255 && (lows[0] == -127 || lows[1] == -127));
    for (int c = 0; c < PACKED; c++) {
        const float step = (float)packed[c / 32] * scales[0];
        const float low = (float)lows[c / 32] * scales[1];
        const float inside = fminf(fmaxf(row[c], low), low + 15 * step);
        EXPECT(fabsf(unpacked(packed, scales, PACKED, c) - inside) <= 0.5001f * step);
    }
}

static void test_fitting(void) {
    float error = 0;
    float full_range = 0;
    for (int i = 0; i < 200; i++) {
        check_random_row(&error, &full_range);
    }
    printf("packing: %g of the squared error over the full range\n", (double)(error / full_range));
    EXPECT(error < 0.86f * full_range);
}

static void test_odd_rows(void) {
    uint8_t packed[2 * 18];
    float scales[2];
    float row[PACKED] = {0};
    pack_row(packed, scales, row, PACKED);
    EXPECT(scales[0] == 0 && scales[1] == 0 && unpacked(packed, scales, PACKED, 0) == 0);
    row[5] = NAN; // among zeros, where only the check of each value finds it
    pack_row(packed, scales, row, PACKED);
    EXPECT(isnan(scales[0]) && isnan(scales[1]));
    row[5] = 0;
    row[39] = INFINITY;
    pack_row(packed, scales, row, PACKED);
    EXPECT(isnan(scales[0]) && isnan(scales[1]));
    row[38] = 3e38f;
    row[39] = -3e38f; // their distance is not finite
    pack_row(packed, scales, row, PACKED);
    EXPECT(isnan(scales[0]) && isnan(scales[1]));
    for (int c = 0; c < PACKED; c++) { // the best line starts below the lowest value, and that is not finite
        row[c] = c < 32 ? -FLT_MAX * (1 - fmaxf((float)c - 11, 0) / 96) : 0;
    }
    pack_row(packed, scales, row, PACKED);
    EXPECT(isnan(scales[0]) && isnan(scales[1]));
    for (int c = 0; c < PACKED; c++) {
        row[c] = (float)(c % 16 + 16) * 5e-43f; // scales too small to divide by exactly
    }
    pack_row(packed, scales, row, PACKED);
    EXPECT(packed[0] == 0 && packed[2] == 0);
}

// Compares with the unpacked weights, multiplied one by one.
static void test_packed_matvec(void) {
    enum { ROWS = 5, COLS = 65 };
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
    matvec_plain(out, ROWS, w, (struct matrix){.bytes = x, .scales = (const float[]){0.5f}}, ROWS, COLS, 1);
    for (int r = 0; r < ROWS; r++) {
        double sum = 0;
        double size = 0;
        float row[COLS];
        read_row(row, w, r, COLS);
        for (int c = 0; c < COLS; c++) {
            const double product = (double)unpacked(packed + r * 54, scales + r * 2, COLS, c) * x[c] * 0.5;
            EXPECT(row[c] == unpacked(packed + r * 54, scales + r * 2, COLS, c));
            sum += product;
            size += fabs(product);
        }
        EXPECT(fabs((double)out[r] - sum) <= 1e-6 * size);
    }

    enum { WIDE = 140000, GROUPS = WIDE / 32 }; // both sums are too large for 32 bits
    static uint8_t largest[GROUPS * 18];
    static int8_t x_wide[WIDE];
    memset(largest, 0xff, sizeof largest); // steps of 255, levels of 15
    memset(largest + GROUPS, 127, GROUPS); // lows
    memset(x_wide, 127, sizeof x_wide);
    const struct matrix input = {.bytes = x_wide, .scales = (const float[]){1}};
    matvec_plain(out, 1, (struct matrix){.packed = largest, .scales = (const float[]){1, 0}}, input, 1, WIDE, 1);
    EXPECT(out[0] == (float)(15L * 255 * 127 * WIDE));
    matvec_plain(out, 1, (struct matrix){.packed = largest, .scales = (const float[]){0, 1}}, input, 1, WIDE, 1);
    EXPECT(out[0] == (float)(127L * 127 * WIDE));
}

int main(void) {
    // Not square, so swapping rows and columns fails. Small whole numbers, so the sums are exact.
    const float w[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {1, -2, 10};
    float out[2];
    matvec_plain(out, 2, (struct matrix){.floats = w}, (struct matrix){.floats = x}, 2, 3, 1);
    EXPECT(out[0] == 27 && out[1] == 54);

    // Sizes around the groups of 4, 8 and 16 that fast kernels work in, then two from stories15M.
    for (int rows = 1; rows <= 18; rows++) {
        for (int cols = 1; cols <= 18; cols++) {
            compare(matvec_named("accelerate", 32), rows, cols);
            compare(matvec_plain, rows, cols);
        }
    }
    for (int rows = 1; rows <= 9; rows++) {
        for (int cols = 1; cols <= 70; cols++) {
            compare_bytes(rows, cols, false);
        }
    }
    for (int cols = 1; cols <= 300; cols++) { // the fast kernel adds up the lows of 8 groups of 32 at a time
        compare_packed(1 + cols % 4, cols, false);
    }
    compare_bytes(4, LONGEST_ROW, true);
    compare_packed(4, 2 * 512 * GROUP + 1, false); // the fast kernel adds up 512 groups at a time
    compare_packed(4, LONGEST_ROW, true);
    compare_packed(4, LONGEST_ROW - 1, true);
    compare(matvec_named("accelerate", 32), 768, 288);
    compare(matvec_named("accelerate", 32), 32000, 288);

    test_rounding();
    test_bytes();
    test_even_levels();
    test_fitting();
    test_odd_rows();
    test_packed_matvec();
    EXPECT(matvec_named("plain", 32) == matvec_plain);
    EXPECT(matvec_named("accelerate", 32) != matvec_plain);
    EXPECT(BLASGetThreading() == BLAS_THREADING_SINGLE_THREADED);
    EXPECT(!matvec_named("fast", 32) && !matvec_named("accelerate", 8) && !matvec_named("neon", 32));
    EXPECT(matvec_named("neon", 8) != matvec_plain && matvec_named("neon", 4) != matvec_plain);
    puts("kernels ok");
    return 0;
}
