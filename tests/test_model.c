#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"

#define EXPECT(condition)                                                         \
    do {                                                                          \
        if (!(condition)) {                                                       \
            fprintf(stderr, "%s:%d: expected %s\n", __FILE__, __LINE__, #condition); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

static const char *const TEMP = "build/test_model.bin";

// The weights are 0, 1, 2, ... so each value is its own position in the file.
static void write_model(const int32_t header[7], int floats) {
    FILE *file = fopen(TEMP, "wb");
    EXPECT(file);
    fwrite(header, 4, 7, file);
    for (int i = 0; i < floats; i++) {
        const float value = (float)i;
        fwrite(&value, 4, 1, file);
    }
    EXPECT(fclose(file) == 0);
}

static void expect_error(const int32_t header[7], int floats, const char *part) {
    struct model m;
    write_model(header, floats);
    const char *error = model_open(&m, TEMP);
    EXPECT(error && strstr(error, part));
}

// Expected values were read from stories260K.pt with PyTorch, not from the .bin.
static void test_real_model(void) {
    struct model m;
    EXPECT(!model_open(&m, "tests/fixtures/stories260K.bin"));
    EXPECT(m.dim == 64 && m.hidden == 172 && m.layers == 5 && m.heads == 8);
    EXPECT(m.kv_heads == 4 && m.vocab == 512 && m.context == 512);

    const int last = 4;
    EXPECT(m.embedding[0] == -0.294748783f);
    EXPECT(m.attention_norm[last * 64] == 1.34015048f);
    EXPECT(m.query[last * 64 * 64] == -0.00577698788f);
    EXPECT(m.key[last * 32 * 64] == -0.0258608498f);
    EXPECT(m.value[last * 32 * 64] == 0.0565231182f);
    EXPECT(m.attention_out[last * 64 * 64] == -0.0425610989f);
    EXPECT(m.hidden_norm[last * 64] == 1.03442419f);
    EXPECT(m.gate[last * 172 * 64] == 0.160350204f);
    EXPECT(m.down[last * 64 * 172] == -0.0479126498f);
    EXPECT(m.up[last * 172 * 64] == 0.0124972966f);
    EXPECT(m.final_norm[63] == 1.7077769f);
    EXPECT(m.output == m.embedding);
    model_close(&m);
}

// 6 embedding + 2 norm + 4 * 4 attention + 2 norm + 3 * 6 hidden + 2 norm + 10 positions = 56.
static void test_separate_output(void) {
    struct model m;
    write_model((const int32_t[]){2, 3, 1, 1, 1, -3, 5}, 56 + 6);
    EXPECT(!model_open(&m, TEMP));
    EXPECT(m.vocab == 3);
    EXPECT(m.final_norm[0] == 44);
    EXPECT(m.output[0] == 56 && m.output[5] == 61);
    model_close(&m);
}

static void test_bad_files(void) {
    struct model m;
    EXPECT(strstr(model_open(&m, "build/no-such-file"), "cannot open"));
    EXPECT(strstr(model_open(&m, "build"), "too short"));

    FILE *file = fopen(TEMP, "wb");
    EXPECT(file && fclose(file) == 0);
    EXPECT(strstr(model_open(&m, TEMP), "too short"));

    expect_error((const int32_t[]){2, 3, 1, 1, 1, 3, 5}, 55, "file size");
    expect_error((const int32_t[]){2, 3, 1, 1, 1, 3, 5}, 57, "file size");
    expect_error((const int32_t[]){2, 3, 1, 0, 1, 3, 5}, 56, "out of range");
    expect_error((const int32_t[]){2, 3, 1, 1, 1, INT32_MIN, 5}, 56, "out of range");
    expect_error((const int32_t[]){INT32_MAX, 3, 1, 1, 1, 3, 5}, 56, "out of range");
    expect_error((const int32_t[]){2, 3, 1, 2, 1, 3, 5}, 56, "head counts");
    expect_error((const int32_t[]){5, 3, 1, 2, 1, 3, 5}, 56, "head counts");
    expect_error((const int32_t[]){12, 3, 1, 3, 2, 3, 5}, 56, "head counts");
    const int32_t largest = 1 << 18;
    expect_error((const int32_t[]){largest, largest, largest, 1, 1, -largest, largest}, 56, "file size");
}

int main(void) {
    test_real_model();
    test_separate_output();
    test_bad_files();
    puts("model ok");
    return 0;
}
