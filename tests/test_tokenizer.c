#include <string.h>

#include "expect.h"
#include "tokenizer.h"

static const char *const PATH = "tests/fixtures/tok512.bin";

static void check(const struct tokenizer *t, const char *text, const int *want, int count) {
    int tokens[64];
    EXPECT(strlen(text) < 64);
    EXPECT(tokenizer_encode(t, text, tokens) == count);
    EXPECT(memcmp(tokens, want, (size_t)count * sizeof *want) == 0);

    char decoded[128];
    int length = 0;
    int previous = TOKEN_BEGIN;
    for (int i = 0; i < count; i++) {
        length += tokenizer_decode(t, previous, tokens[i], decoded + length);
        previous = tokens[i];
    }
    EXPECT(length == (int)strlen(text) && memcmp(decoded, text, (size_t)length) == 0);
}

#define CHECK(text, ...) \
    check(&t, text, (const int[]){__VA_ARGS__}, sizeof((const int[]){__VA_ARGS__}) / sizeof(int))

// Expected tokens come from sentencepiece with the original tok512.model.
static void test_encode_decode(void) {
    struct tokenizer t;
    EXPECT(!tokenizer_open(&t, PATH, 512));
    EXPECT(t.longest == 7);
    int none[1];
    EXPECT(tokenizer_encode(&t, "", none) == 0);
    CHECK("Once upon a time", 403, 407, 261, 378);
    CHECK("Hello, world!", 346, 306, 414, 432, 263, 304, 341, 443);
    CHECK("caf\u00e9 na\u00efve", 280, 412, 431, 485, 297, 412, 198, 178, 360);
    CHECK("\U0001F600 ok", 410, 243, 162, 155, 131, 334, 433);
    CHECK("line\nbreak\ttab", 278, 271, 411, 13, 430, 276, 412, 433, 12, 413, 412, 430);
    // Three bytes in one piece, which no pair of its bytes would lead to.
    CHECK("it\u2019s", 312, 468, 419);
    // Of two equally good joins, the first wins.
    CHECK("zoooom", 410, 451, 347, 414, 287);
    // Broken UTF-8 survives the round trip.
    CHECK("\x80", 410, 131);
    // Text that looks like a special token is still text.
    CHECK("<s>", 410, 504, 419, 505);
    CHECK("<0x41>", 410, 504, 477, 444, 484, 475, 505);
    char out[7];
    EXPECT(tokenizer_decode(&t, 403, TOKEN_END, out) == 0);
    tokenizer_close(&t);
}

static void expect_bad(const char *bytes, size_t size) {
    static const char *const TEMP = "build/test_tokenizer.bin";
    FILE *file = fopen(TEMP, "wb");
    EXPECT(file && fwrite(bytes, 1, size, file) == size && fclose(file) == 0);
    struct tokenizer t;
    EXPECT(strstr(tokenizer_open(&t, TEMP, 512), "not a tokenizer"));
}

static void test_bad_files(void) {
    struct tokenizer t;
    EXPECT(strstr(tokenizer_open(&t, "build/no-such-file", 512), "cannot open"));
    EXPECT(strstr(tokenizer_open(&t, PATH, 259), "too small"));
    EXPECT(strstr(tokenizer_open(&t, PATH, 511), "not a tokenizer"));
    EXPECT(strstr(tokenizer_open(&t, PATH, 513), "not a tokenizer"));
    EXPECT(strstr(tokenizer_open(&t, "tests/fixtures/stories260K.bin", 512), "not a tokenizer"));

    enum { PAGE = 16384 };
    static char page[PAGE];
    expect_bad(page, 4 + 512 * 8); // every piece is empty
    // One piece that ends exactly where the mapped memory does, so reading a second one would crash.
    const int length = PAGE - 12;
    memcpy(page + 8, &length, sizeof length);
    expect_bad(page, PAGE);
}

int main(void) {
    test_encode_decode();
    test_bad_files();
    puts("tokenizer ok");
    return 0;
}
