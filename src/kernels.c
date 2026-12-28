#include "kernels.h"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

static int groups_in(int cols) {
    return (cols + GROUP - 1) / GROUP;
}

int packed_size(int cols) {
    return groups_in(cols) * (2 + GROUP / 2);
}

struct matrix matrix_from(struct matrix m, long rows, int cols) {
    if (m.floats) {
        return (struct matrix){.floats = m.floats + rows * cols};
    }
    if (m.packed) {
        return (struct matrix){.packed = m.packed + rows * packed_size(cols), .scales = m.scales + 2 * rows};
    }
    return (struct matrix){.bytes = m.bytes + rows * cols, .scales = m.scales + rows};
}

// The level of value c of a packed row, 0 to 15.
static int level_at(const uint8_t *packed, int groups, int c) {
    const int i = c % GROUP;
    const int both = packed[2 * groups + c / GROUP * (GROUP / 2) + i % (GROUP / 2)];
    return i < GROUP / 2 ? both & 15 : both >> 4;
}

void read_row(float *out, struct matrix m, long row, int cols) {
    const struct matrix from = matrix_from(m, row, cols);
    const int groups = groups_in(cols);
    for (int c = 0; c < cols; c++) {
        if (from.floats) {
            out[c] = from.floats[c];
        } else if (from.packed) {
            const int step = from.packed[c / GROUP];
            const int low = (int8_t)from.packed[groups + c / GROUP];
            out[c] = (float)(level_at(from.packed, groups, c) * step) * from.scales[0] + (float)low * from.scales[1];
        } else {
            out[c] = (float)from.bytes[c] * from.scales[0];
        }
    }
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

static int nearest_level(float value, float step, float low) {
    return (int)lrintf(fminf(fmaxf((value - low) / step, 0.0f), 15.0f)); // fmaxf turns 0 / 0 into 0
}

// Finds the 16 evenly spaced levels, low + (0 to 15) * step, that come close to the values. Starts with
// their full range, then rounds and fits a line through the result, three times.
static void fit_levels(float *step, float *low, const float *values) {
    float largest = values[0];
    *low = values[0];
    for (int i = 1; i < GROUP; i++) {
        largest = fmaxf(largest, values[i]);
        *low = fminf(*low, values[i]);
    }
    *step = (largest - *low) / 15.0f;
    const double count = GROUP;
    for (int round = 0; round < 3 && *step > 0.0f; round++) {
        double levels = 0, squares = 0, sum = 0, products = 0;
        for (int i = 0; i < GROUP; i++) {
            const double level = nearest_level(values[i], *step, *low);
            levels += level;
            squares += level * level;
            sum += (double)values[i];
            products += level * (double)values[i];
        }
        const double slope = (count * products - levels * sum) / (count * squares - levels * levels);
        *step = (float)slope;
        *low = (float)((sum - slope * levels) / count);
    }
}

// Copies group g of a row, filled up with zeros.
static void read_group(float *values, const float *row, int cols, int g) {
    for (int i = 0; i < GROUP; i++) {
        const int c = g * GROUP + i;
        values[i] = c < cols ? row[c] : 0.0f;
    }
}

void pack_row(uint8_t *packed, float *scales, const float *row, int cols) {
    const int groups = groups_in(cols);
    int8_t *lows = (int8_t *)packed + groups;
    uint8_t *halves = packed + 2 * groups;
    float values[GROUP];
    float step;
    float low;
    memset(packed, 0, (size_t)packed_size(cols));
    scales[0] = scales[1] = 0.0f;
    bool finite = true;
    for (int c = 0; c < cols; c++) {
        finite = finite && isfinite(row[c]);
    }
    for (int g = 0; g < groups; g++) {
        read_group(values, row, cols, g);
        fit_levels(&step, &low, values);
        scales[0] = fmaxf(scales[0], step / 255.0f);
        scales[1] = fmaxf(scales[1], fabsf(low) / 127.0f);
        finite = finite && isfinite(step) && isfinite(low); // the range of huge values can overflow
    }
    if (!finite) {
        scales[0] = scales[1] = NAN;
        return;
    }
    for (int g = 0; g < groups; g++) {
        read_group(values, row, cols, g);
        fit_levels(&step, &low, values); // again, which is simpler than keeping them all
        packed[g] = scales[0] >= FLT_MIN ? (uint8_t)lrintf(step / scales[0]) : 0;
        lows[g] = scales[1] >= FLT_MIN ? (int8_t)lrintf(low / scales[1]) : 0;
        for (int i = 0; i < GROUP; i++) { // the levels closest to what the rounded step and low give
            const int level = nearest_level(values[i], packed[g] * scales[0], (float)lows[g] * scales[1]);
            halves[g * GROUP / 2 + i % (GROUP / 2)] |= (uint8_t)(i < GROUP / 2 ? level : level << 4);
        }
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

static void plain_packed(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    const int groups = groups_in(cols);
    for (int r = 0; r < rows; r++) {
        const struct matrix row = matrix_from(w, r, cols);
        const int8_t *lows = (const int8_t *)row.packed + groups;
        int64_t steps = 0;
        int64_t shift = 0;
        for (int c = 0; c < cols; c++) {
            const int g = c / GROUP;
            steps += level_at(row.packed, groups, c) * row.packed[g] * x.bytes[c];
            shift += lows[g] * x.bytes[c];
        }
        out[r] = ((float)steps * row.scales[0] + (float)shift * row.scales[1]) * x.scales[0];
    }
}

void matvec_plain(float *out, struct matrix w, struct matrix x, int rows, int cols) {
    if (w.floats) {
        plain_floats(out, w.floats, x.floats, rows, cols);
    } else if (w.packed) {
        plain_packed(out, w, x, rows, cols);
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
