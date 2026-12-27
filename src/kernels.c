#include "kernels.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

struct matrix matrix_from(struct matrix m, long rows, int cols) {
    if (m.floats) {
        return (struct matrix){.floats = m.floats + rows * cols};
    }
    return (struct matrix){.bytes = m.bytes + rows * cols, .scales = m.scales + rows};
}

void round_row(int8_t *bytes, float *scale, const float *row, int cols) {
    float largest = 0.0f;
    bool finite = true;
    for (int c = 0; c < cols; c++) {
        largest = fmaxf(largest, fabsf(row[c]));
        finite = finite && isfinite(row[c]); // fmaxf skips NaN
    }
    *scale = finite ? largest / 127.0f : NAN;
    const bool usable = *scale >= FLT_MIN; // below it, dividing by the scale is no longer exact
    for (int c = 0; c < cols; c++) {
        bytes[c] = usable ? (int8_t)lrintf(row[c] / *scale) : 0;
    }
}

static void plain_floats(float *out, const float *w, const float *x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *row = w + (long)r * cols;
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) {
            sum += row[c] * x[c];
        }
        out[r] = sum;
    }
}

static void plain_bytes(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const int8_t *row = w.bytes + (long)r * cols;
        int64_t sum = 0; // 32 bits hold only 133,144 of the largest products
        for (int c = 0; c < cols; c++) {
            sum += row[c] * x.bytes[c];
        }
        out[r] = (float)sum * w.scales[r] * x.scales[0];
    }
}

void matvec_plain(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    if (w.floats) {
        plain_floats(out, w.floats, x.floats, rows, cols);
    } else {
        plain_bytes(out, w, x, rows, cols);
    }
}

static void matvec_accelerate(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, w.floats, cols, x.floats, 1, 0.0f, out, 1);
}

// Four rows at a time: vdotq_s32 multiplies 16 pairs of bytes and adds them up in groups of 4.
// The sums are whole numbers, so the result is the same as from matvec_plain, to the last bit.
static void matvec_neon(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const int8_t *row = w.bytes + (long)r * cols;
        int32x4_t sums[4][2] = {0};
        int rest[4] = {0};
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            const int8x16_t x0 = vld1q_s8(x.bytes + c);
            const int8x16_t x1 = vld1q_s8(x.bytes + c + 16);
            for (int i = 0; i < 4; i++) {
                const int8_t *at = row + (long)i * cols + c;
                sums[i][0] = vdotq_s32(sums[i][0], vld1q_s8(at), x0);
                sums[i][1] = vdotq_s32(sums[i][1], vld1q_s8(at + 16), x1);
            }
        }
        for (; c < cols; c++) {
            for (int i = 0; i < 4; i++) {
                rest[i] += row[(long)i * cols + c] * x.bytes[c];
            }
        }
        for (int i = 0; i < 4; i++) {
            const int sum = vaddvq_s32(vaddq_s32(sums[i][0], sums[i][1])) + rest[i];
            out[r + i] = (float)sum * w.scales[r + i] * x.scales[0];
        }
    }
    matvec_plain(out + r, matrix_from(w, r, cols), x, rows - r, cols);
}

matvec *matvec_named(const char *name, int bits) {
    if (strcmp(name, "plain") == 0) {
        return matvec_plain;
    }
    if (strcmp(name, "accelerate") == 0 && bits == 32 && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0) {
        return matvec_accelerate;
    }
    if (strcmp(name, "neon") == 0 && bits == 8) {
        return matvec_neon;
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
