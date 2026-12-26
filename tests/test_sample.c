#include <math.h>
#include <string.h>

#include "expect.h"
#include "sample.h"

enum { VOCAB = 4, DRAWS = 100000 };

// Token i has probability (i + 1) / 10 at temperature 1.
static void draw(struct sampler s, float share[VOCAB]) {
    struct candidate candidates[VOCAB];
    s.candidates = candidates;
    int counts[VOCAB] = {0};
    for (int i = 0; i < DRAWS; i++) {
        float logits[VOCAB] = {logf(1), logf(2), logf(3), logf(4)};
        const int token = sample(&s, logits, VOCAB);
        EXPECT(token >= 0 && token < VOCAB);
        counts[token]++;
    }
    for (int i = 0; i < VOCAB; i++) {
        share[i] = (float)counts[i] / (float)DRAWS;
    }
}

// Five standard deviations of a share of this many draws are below 0.008.
static void expect_shares(struct sampler s, const float want[VOCAB]) {
    float share[VOCAB];
    draw(s, share);
    for (int i = 0; i < VOCAB; i++) {
        EXPECT(fabsf(share[i] - want[i]) < 0.008f);
        EXPECT(want[i] > 0 || share[i] == 0);
    }
}

int main(void) {
    expect_shares((struct sampler){.temperature = 0, .top_p = 0.9f}, (const float[]){0, 0, 0, 1});
    expect_shares((struct sampler){.temperature = 1e-38f, .top_p = 0.9f}, (const float[]){0, 0, 0, 1});
    expect_shares((struct sampler){.temperature = 1, .top_p = 1, .random = 1}, (const float[]){0.1f, 0.2f, 0.3f, 0.4f});
    // Halving the temperature squares the probabilities: 1, 4, 9 and 16 parts of 30.
    expect_shares((struct sampler){.temperature = 0.5f, .top_p = 1, .random = 2},
                  (const float[]){1 / 30.0f, 4 / 30.0f, 9 / 30.0f, 16 / 30.0f});
    // 0.4 alone is below 0.6, so 0.3 joins it.
    expect_shares((struct sampler){.temperature = 1, .top_p = 0.6f, .random = 3}, (const float[]){0, 0, 3 / 7.0f, 4 / 7.0f});
    expect_shares((struct sampler){.temperature = 1, .top_p = 0, .random = 4}, (const float[]){0, 0, 0, 1});
    // Almost even shares of about 0.25: the two largest reach 0.3, and none reaches 0.35.
    expect_shares((struct sampler){.temperature = 1000, .top_p = 0.3f, .random = 4}, (const float[]){0, 0, 0.5f, 0.5f});

    float broken[VOCAB] = {NAN, NAN, NAN, NAN};
    struct candidate candidates[VOCAB] = {{0, -1}}; // not a token, in case it is returned unset
    struct sampler any = {.temperature = 1, .top_p = 0.9f, .candidates = candidates};
    const int token = sample(&any, broken, VOCAB);
    EXPECT(token >= 0 && token < VOCAB);

    float first[VOCAB];
    float again[VOCAB];
    float other[VOCAB];
    draw((struct sampler){.temperature = 1, .top_p = 1, .random = 5}, first);
    draw((struct sampler){.temperature = 1, .top_p = 1, .random = 5}, again);
    draw((struct sampler){.temperature = 1, .top_p = 1, .random = 6}, other);
    EXPECT(memcmp(first, again, sizeof first) == 0);
    EXPECT(memcmp(first, other, sizeof first) != 0);
    puts("sample ok");
    return 0;
}
