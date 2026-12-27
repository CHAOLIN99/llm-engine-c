#include <math.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include "expect.h"
#include "forward.h"

static const char *const TEMP = "build/test_model.bin";
static const char *const SMALL = "build/test_model.q8";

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
    memset(&m, 0xff, sizeof m); // whatever was there must not matter
    EXPECT(!model_open(&m, "tests/fixtures/stories260K.bin"));
    EXPECT(!m.query.bytes && !m.query.scales);
    EXPECT(m.dim == 64 && m.hidden == 172 && m.layers == 5 && m.heads == 8);
    EXPECT(m.kv_heads == 4 && m.vocab == 512 && m.context == 512);

    const int last = 4;
    EXPECT(m.embedding.floats[0] == -0.294748783f);
    EXPECT(m.attention_norm[last * 64] == 1.34015048f);
    EXPECT(m.query.floats[last * 64 * 64] == -0.00577698788f);
    EXPECT(m.key.floats[last * 32 * 64] == -0.0258608498f);
    EXPECT(m.value.floats[last * 32 * 64] == 0.0565231182f);
    EXPECT(m.attention_out.floats[last * 64 * 64] == -0.0425610989f);
    EXPECT(m.hidden_norm[last * 64] == 1.03442419f);
    EXPECT(m.gate.floats[last * 172 * 64] == 0.160350204f);
    EXPECT(m.down.floats[last * 64 * 172] == -0.0479126498f);
    EXPECT(m.up.floats[last * 172 * 64] == 0.0124972966f);
    EXPECT(m.final_norm[63] == 1.7077769f);
    EXPECT(m.output.floats == m.embedding.floats);
    model_close(&m);
}

// 6 embedding + 2 norm + 4 * 4 attention + 2 norm + 3 * 6 hidden + 2 norm + 10 positions = 56.
static void test_separate_output(void) {
    struct model m;
    write_model((const int32_t[]){2, 3, 1, 1, 1, -3, 5}, 56 + 6);
    EXPECT(!model_open(&m, TEMP));
    EXPECT(m.vocab == 3);
    EXPECT(m.final_norm[0] == 44);
    EXPECT(m.output.floats[0] == 56 && m.output.floats[5] == 61);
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

static void convert(const char *path) {
    char command[200];
    snprintf(command, sizeof command, "rm -f %s && ./build/convert-sanitized %s %s", SMALL, path, SMALL);
    EXPECT(system(command) == 0);
}

// Every weight must be within half a step of its scale.
static void check_rounded(struct matrix got, struct matrix want, long rows, int cols) {
    EXPECT(!got.floats && (uintptr_t)got.scales % 64 == 0 && (uintptr_t)got.bytes % 64 == 0);
    for (long i = 0; i < rows * cols; i++) {
        const float scale = got.scales[i / cols];
        EXPECT(fabsf((float)got.bytes[i] * scale - want.floats[i]) <= 0.50001f * scale);
    }
}

static void test_convert(const char *path) {
    struct model m;
    struct model w;
    convert(path);
    EXPECT(!model_open(&m, SMALL) && !model_open(&w, path));
    EXPECT(m.bits == 8 && w.bits == 32);
    EXPECT(m.dim == w.dim && m.hidden == w.hidden && m.layers == w.layers && m.heads == w.heads);
    EXPECT(m.kv_heads == w.kv_heads && m.vocab == w.vocab && m.context == w.context);
    const long layers = m.layers;
    const long shared = layers * (m.dim / m.heads * m.kv_heads);
    const size_t norm = (size_t)m.dim * sizeof(float);
    EXPECT(memcmp(m.attention_norm, w.attention_norm, (size_t)layers * norm) == 0);
    EXPECT(memcmp(m.hidden_norm, w.hidden_norm, (size_t)layers * norm) == 0);
    EXPECT(memcmp(m.final_norm, w.final_norm, norm) == 0);
    check_rounded(m.embedding, w.embedding, m.vocab, m.dim);
    check_rounded(m.query, w.query, layers * m.dim, m.dim);
    check_rounded(m.key, w.key, shared, m.dim);
    check_rounded(m.value, w.value, shared, m.dim);
    check_rounded(m.attention_out, w.attention_out, layers * m.dim, m.dim);
    check_rounded(m.gate, w.gate, layers * m.hidden, m.dim);
    check_rounded(m.down, w.down, layers * m.dim, m.hidden);
    check_rounded(m.up, w.up, layers * m.hidden, m.dim);
    check_rounded(m.output, w.output, m.vocab, m.dim);
    EXPECT((m.output.bytes == m.embedding.bytes) == (w.output.floats == w.embedding.floats));
    model_close(&m);
    model_close(&w);
}

// Changes one number of the header, or with -1 cuts off the last byte.
static void expect_small_error(int field, int32_t value, const char *part) {
    struct model m;
    convert(TEMP);
    FILE *file = fopen(SMALL, "r+b");
    EXPECT(file);
    if (field < 0) {
        EXPECT(fseek(file, -1, SEEK_END) == 0 && ftruncate(fileno(file), ftell(file)) == 0);
    } else {
        EXPECT(fseek(file, field * 4L, SEEK_SET) == 0 && fwrite(&value, 4, 1, file) == 1);
    }
    EXPECT(fclose(file) == 0);
    const char *error = model_open(&m, SMALL);
    EXPECT(error && strstr(error, part));
}

// 6 hidden values: the rounded input does not fill whole floats, and must still fit in the session.
static void test_tiny_forward(void) {
    struct model m;
    struct session s;
    struct team *team = team_open("plain", 8, 1);
    EXPECT(team && !model_open(&m, SMALL) && session_open(&s, &m, team));
    EXPECT(isfinite(forward(&s, 1, 0)[0]));
    session_close(&s);
    team_close(team);
    model_close(&m);
}

static void test_small_files(void) {
    test_convert("tests/fixtures/stories260K.bin");
    // Every number differs from the others where it can, and the output is separate.
    write_model((const int32_t[]){4, 6, 2, 2, 1, -5, 7}, 20 + 8 + 32 + 16 + 16 + 32 + 8 + 3 * 48 + 4 + 14 + 20);
    test_convert(TEMP);
    test_tiny_forward();
    expect_small_error(1, 2, "cannot read");
    expect_small_error(2, 4, "cannot read");
    expect_small_error(10, 2, "cannot read");
    expect_small_error(15, 1, "cannot read");
    expect_small_error(3, 0, "out of range");
    expect_small_error(7, 3, "head counts");
    expect_small_error(3, (1 << 17) + 4, "too long");
    expect_small_error(4, (1 << 17) + 1, "too long");
    expect_small_error(4, 1 << 17, "file size");
    expect_small_error(8, 21, "file size");
    expect_small_error(-1, 0, "file size");
}

// Runs after test_small_files, which leaves a small model in TEMP.
static void test_converter_refuses(void) {
    convert(TEMP);
    EXPECT(system("./build/convert-sanitized build/test_model.bin build/test_model.q8 2>/dev/null") != 0);
    EXPECT(system("./build/convert-sanitized build/test_model.bin build/test_model.q8 2>&1 | grep -q exists") == 0);
    struct model m;
    EXPECT(!model_open(&m, SMALL)); // still there and whole
    model_close(&m);
    EXPECT(system("./build/convert-sanitized build/test_model.q8 build/twice.q8 2>&1 | grep -q already") == 0);
    const int longest = 1 << 17;
    write_model((const int32_t[]){2, longest + 1, 1, 1, 1, 1, 1}, 26 + 6 * (longest + 1));
    EXPECT(remove(SMALL) == 0);
    EXPECT(system("./build/convert-sanitized build/test_model.bin build/test_model.q8 2>&1 | grep -q long") == 0);
    // The same limit for dim. The file claims 137 GB but is one large hole, and the time limit stops a
    // converter that starts to read it.
    const long dim = longest + 2;
    write_model((const int32_t[]){longest + 2, 1, 1, longest / 2 + 1, 1, 1, 1}, 0);
    EXPECT(truncate(TEMP, 28 + 4 * (dim + 3 * dim + 2 * dim * dim + 2 * 2 * dim + 3 * dim + 2)) == 0);
    EXPECT(system("ulimit -t 5; ./build/convert-sanitized build/test_model.bin build/test_model.q8 2>&1 | "
                  "grep -q long") == 0);
    write_model((const int32_t[]){2, longest, 1, 1, 1, 1, 1}, 26 + 6 * longest);
    convert(TEMP);
    const float nan = NAN;
    FILE *file = fopen(TEMP, "r+b");
    EXPECT(file && fseek(file, 28, SEEK_SET) == 0 && fwrite(&nan, 4, 1, file) == 1 && fclose(file) == 0);
    EXPECT(remove(SMALL) == 0);
    EXPECT(system("./build/convert-sanitized build/test_model.bin build/test_model.q8 2>&1 | grep -q finite") == 0);
    EXPECT(access(SMALL, F_OK) != 0);
    // A full disk, imitated with a limit on the file size.
    EXPECT(system("trap '' XFSZ; ulimit -f 100; ./build/convert-sanitized tests/fixtures/stories260K.bin "
                  "build/test_model.q8 2>&1 | grep -q 'all of it'") == 0);
    EXPECT(access(SMALL, F_OK) != 0);
}

int main(void) {
    test_real_model();
    test_separate_output();
    test_bad_files();
    test_small_files();
    test_converter_refuses();
    puts("model ok");
    return 0;
}
