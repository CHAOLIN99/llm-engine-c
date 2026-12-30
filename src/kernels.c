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
        finite = finite && isfinite(low); // huge values: their range overflows, which makes low NaN, or low does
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

// Every kernel ends with this, so that all of them round the same way.
static float packed_result(int64_t steps, int64_t shift, const float *scales, float x_scale) {
    return ((float)steps * scales[0] + (float)shift * scales[1]) * x_scale;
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
        out[r] = packed_result(steps, shift, row.scales, x.scales[0]);
    }
}

void matvec_plain(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int inputs) {
    for (int i = 0; i < inputs; i++) {
        const struct matrix input = matrix_from(x, i, cols);
        float *to = out + (long)i * apart;
        if (w.floats) {
            plain_floats(to, w.floats, input.floats, rows, cols);
        } else if (w.packed) {
            plain_packed(to, w, input, rows, cols);
        } else {
            plain_bytes(to, w, input, rows, cols);
        }
    }
}

static void matvec_accelerate(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols,
                              int inputs) {
    for (int i = 0; i < inputs; i++) {
        const float *input = matrix_from(x, i, cols).floats;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, w.floats, cols, input, 1, 0.0f,
                    out + (long)i * apart, 1);
    }
}

// The fast kernels for bytes and packed weights take up to TOGETHER inputs at once, because loading and
// unpacking the weights costs more than multiplying them. 4 is a compromise: 8 were a little faster for packed
// weights and far slower for bytes. The functions that take `const int n` inputs are compiled once for every n,
// so that the loops over them disappear.
enum { TOGETHER = 4 };
#define FOR_EVERY_N static inline __attribute__((always_inline))

// Four rows. vdotq_s32 multiplies 16 pairs of bytes and adds them up in groups of 4.
// The sums are whole numbers, so the result is the same as from matvec_plain, to the last bit.
FOR_EVERY_N void four_rows(float *out, int apart, struct matrix w, struct matrix x, int cols, const int n) {
    const int unrolled = n > 2 ? 1 : 2; // twice the sums are faster while there are registers for them
    int32x4_t sums[4][TOGETHER][2] = {0};
    int rest[4][TOGETHER] = {0};
    int c = 0;
    for (; c + 16 * unrolled <= cols; c += 16 * unrolled) {
        for (int u = 0; u < unrolled; u++) {
            const int at = c + 16 * u;
            for (int r = 0; r < 4; r++) {
                const int8x16_t weights = vld1q_s8(w.bytes + (long)r * cols + at);
                for (int i = 0; i < n; i++) {
                    sums[r][i][u] = vdotq_s32(sums[r][i][u], weights, vld1q_s8(x.bytes + (long)i * cols + at));
                }
            }
        }
    }
    for (; c < cols; c++) {
        for (int r = 0; r < 4; r++) {
            for (int i = 0; i < n; i++) {
                rest[r][i] += w.bytes[(long)r * cols + c] * x.bytes[(long)i * cols + c];
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < n; i++) {
            const int sum = vaddvq_s32(vaddq_s32(sums[r][i][0], sums[r][i][1])) + rest[r][i];
            out[(long)i * apart + r] = (float)sum * w.scales[r] * x.scales[i];
        }
    }
}

FOR_EVERY_N void bytes_rows(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, const int n) {
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        four_rows(out + r, apart, matrix_from(w, r, cols), x, cols, n);
    }
    matvec_plain(out + r, apart, matrix_from(w, r, cols), x, rows - r, cols, n);
}

static void bytes_together(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int n) {
    switch (n) {
    case 1: bytes_rows(out, apart, w, x, rows, cols, 1); break;
    case 2: bytes_rows(out, apart, w, x, rows, cols, 2); break;
    case 3: bytes_rows(out, apart, w, x, rows, cols, 3); break;
    default: bytes_rows(out, apart, w, x, rows, cols, TOGETHER);
    }
}

// Adds to each sum: step * the levels of one group * 32 bytes of that input.
FOR_EVERY_N void add_group(int32x4_t *sums, const uint8_t *halves, int step, const int8_t *x, int cols, const int n) {
    const uint8x16_t both = vld1q_u8(halves);
    const int8x16_t first = vreinterpretq_s8_u8(vandq_u8(both, vdupq_n_u8(15)));
    const int8x16_t second = vreinterpretq_s8_u8(vshrq_n_u8(both, 4));
    for (int i = 0; i < n; i++) {
        const int8_t *at = x + (long)i * cols;
        const int32x4_t half = vdotq_s32(vdupq_n_s32(0), first, vld1q_s8(at));
        sums[i] = vmlaq_n_s32(sums[i], vdotq_s32(half, second, vld1q_s8(at + 16)), step);
    }
}

// Adds up each group of one input. The sums are filled up with zeros to a multiple of 8.
static void sum_groups(int16_t *sums, const int8_t *x, const int8_t *last, int cols) {
    const int groups = groups_in(cols);
    for (int g = 0; g < groups; g++) {
        const int8_t *at = g < cols / GROUP ? x + g * GROUP : last;
        sums[g] = (int16_t)(vaddlvq_s8(vld1q_s8(at)) + vaddlvq_s8(vld1q_s8(at + 16)));
    }
    for (int g = groups; g % 8 != 0; g++) {
        sums[g] = 0;
    }
}

// The sums are whole numbers here too.
FOR_EVERY_N void packed_rows(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, const int n) {
    enum { SAFE = 512 }; // groups whose largest products still fit in 32 bits
    const int groups = groups_in(cols);
    const int whole = cols / GROUP;
    int8_t last[TOGETHER][GROUP] = {0}; // the rest of each input, filled up with zeros
    int16_t x_sums[TOGETHER][LONGEST_ROW / GROUP];
    for (int i = 0; i < n; i++) {
        const int8_t *input = x.bytes + (long)i * cols;
        memcpy(last[i], input + whole * GROUP, (size_t)(cols % GROUP));
        sum_groups(x_sums[i], input, last[i], cols);
    }
    for (int r = 0; r < rows; r++) {
        const struct matrix row = matrix_from(w, r, cols);
        const int8_t *lows = (const int8_t *)row.packed + groups;
        const uint8_t *halves = row.packed + 2 * groups;
        int64_t steps[TOGETHER] = {0};
        for (int from = 0; from < groups; from += SAFE) {
            int32x4_t sums[TOGETHER] = {0};
            for (int g = from; g < whole && g < from + SAFE; g++) {
                add_group(sums, halves + g * GROUP / 2, row.packed[g], x.bytes + g * GROUP, cols, n);
            }
            if (whole < groups && whole < from + SAFE) {
                add_group(sums, halves + whole * GROUP / 2, row.packed[whole], last[0], GROUP, n);
            }
            for (int i = 0; i < n; i++) {
                steps[i] += vaddlvq_s32(sums[i]);
            }
        }
        int32x4_t shifts[TOGETHER] = {0};
        for (int g = 0; g < groups; g += 8) { // may read into the halves, but the sums there are 0
            const int16x8_t low = vmovl_s8(vld1_s8(lows + g));
            for (int i = 0; i < n; i++) {
                const int16x8_t sum = vld1q_s16(x_sums[i] + g);
                shifts[i] = vmlal_high_s16(vmlal_s16(shifts[i], vget_low_s16(low), vget_low_s16(sum)), low, sum);
            }
        }
        for (int i = 0; i < n; i++) {
            out[(long)i * apart + r] = packed_result(steps[i], vaddvq_s32(shifts[i]), row.scales, x.scales[i]);
        }
    }
}

static void packed_together(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int n) {
    switch (n) {
    case 1: packed_rows(out, apart, w, x, rows, cols, 1); break;
    case 2: packed_rows(out, apart, w, x, rows, cols, 2); break;
    case 3: packed_rows(out, apart, w, x, rows, cols, 3); break;
    default: packed_rows(out, apart, w, x, rows, cols, TOGETHER);
    }
}

// Calls `together` with TOGETHER inputs at a time, and with few enough rows that they are still in the cache
// for the next inputs.
static void in_blocks(matvec *together, float *out, int apart, struct matrix w, struct matrix x, int rows, int cols,
                      int inputs) {
    const int block = inputs > TOGETHER ? 32 : rows;
    for (int r = 0; r < rows; r += block) {
        for (int i = 0; i < inputs; i += TOGETHER) {
            const int n = inputs - i < TOGETHER ? inputs - i : TOGETHER;
            together(out + (long)i * apart + r, apart, matrix_from(w, r, cols), matrix_from(x, i, cols),
                     rows - r < block ? rows - r : block, cols, n);
        }
    }
}

static void neon_bytes(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int inputs) {
    in_blocks(bytes_together, out, apart, w, x, rows, cols, inputs);
}

static void neon_packed(float *out, int apart, struct matrix w, struct matrix x, int rows, int cols, int inputs) {
    in_blocks(packed_together, out, apart, w, x, rows, cols, inputs);
}

matvec *matvec_named(const char *name, int bits) {
    if (strcmp(name, "plain") == 0) {
        return matvec_plain;
    }
    if (strcmp(name, "accelerate") == 0 && bits == 32 && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0) {
        return matvec_accelerate;
    }
    if (strcmp(name, "neon") == 0 && bits == 8) {
        return neon_bytes;
    }
    if (strcmp(name, "neon") == 0 && bits == 4) {
        return neon_packed;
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
