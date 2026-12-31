#include <math.h>
#include <stdint.h>
#include <string.h>

#include "expect.h"
#include "file.h"
#include "forward.h"

// How far a logit may be from PyTorch's. PLAN.md section 5 says how it was chosen.
static const float TOLERANCE = 1e-4f;

// The logits file comes from tools/reference.py, which describes the format.
static void check(const struct model *m, const struct file *file, const char *kernel, int threads, int group) {
    struct session s;
    struct team *team = team_open(kernel, 32, threads);
    EXPECT(team && session_open(&s, m, team));
    const int32_t *header = file->bytes;
    const int positions = header[0];
    const int32_t *tokens = header + 2;
    const float *want = (const float *)file->bytes + 2 + positions;
    EXPECT(header[1] == m->vocab);
    EXPECT(file->size == (2 + (size_t)positions + (size_t)positions * (size_t)m->vocab) * 4);

    float worst = 0.0f;
    const float *logits = NULL;
    for (int p = 0; p < positions; p++) {
        const int count = positions - p < group ? positions - p : group;
        logits = p % group == 0 ? forward(&s, tokens + p, count, p, count) : logits + m->vocab;
        int best = 0;
        for (int i = 0; i < m->vocab; i++) {
            EXPECT(isfinite(logits[i])); // fmaxf and > both skip NaN
            worst = fmaxf(worst, fabsf(logits[i] - want[(long)p * m->vocab + i]));
            best = logits[i] > logits[best] ? i : best;
        }
        EXPECT(p + 1 == positions || best == tokens[p + 1]);
    }
    printf("forward: %s, %d threads, groups of %d, largest difference from PyTorch %g\n", kernel, threads, group,
           (double)worst);
    EXPECT(worst <= TOLERANCE);
    session_close(&s);
    team_close(team);
}

// Reading tokens together must give the same logits as one by one, to the last bit.
static void check_groups(const char *path, const char *kernel, int threads) {
    enum { TOKENS = 200 };
    struct model m;
    struct session one;
    struct session many;
    EXPECT(!model_open(&m, path));
    struct team *team = team_open(kernel, m.bits, threads);
    EXPECT(team && session_open(&one, &m, team) && session_open(&many, &m, team));
    const size_t row = (size_t)m.vocab * sizeof(float);
    float *want = malloc(TOKENS * row);
    EXPECT(want);
    int tokens[TOKENS];
    for (int i = 0; i < TOKENS; i++) {
        tokens[i] = rand() % m.vocab;
        memcpy(want + (long)i * m.vocab, forward(&one, &tokens[i], 1, i, 1), row);
    }
    for (int at = 0, count; at < TOKENS; at += count) {
        count = 1 + rand() % MOST_TOKENS;
        count = count < TOKENS - at ? count : TOKENS - at;
        const int wanted = 1 + rand() % count;
        const float *got = forward(&many, tokens + at, count, at, wanted);
        EXPECT(memcmp(got, want + (long)(at + count - wanted) * m.vocab, (size_t)wanted * row) == 0);
    }
    free(want);
    session_close(&one);
    session_close(&many);
    team_close(team);
    model_close(&m);
}

int main(int argc, char **argv) {
    EXPECT(argc == 1 || argc == 3);
    struct model m;
    struct file file;
    EXPECT(!model_open(&m, argc == 3 ? argv[1] : "tests/fixtures/stories260K.bin"));
    EXPECT(!file_open(&file, argc == 3 ? argv[2] : "tests/fixtures/stories260K.logits", 8));
    check(&m, &file, "plain", 1, 1);
    check(&m, &file, "accelerate", 1, 1);
    check(&m, &file, "accelerate", 3, 1);
    check(&m, &file, "accelerate", 3, MOST_TOKENS);
    file_close(&file);
    model_close(&m);
    check_groups("tests/fixtures/stories260K.bin", "plain", 1);
    check_groups("tests/fixtures/stories260K.bin", "accelerate", 3);
    EXPECT(system("cd build && rm -f forward.q8 forward.q4 && "
                  "./convert-sanitized ../tests/fixtures/stories260K.bin forward.q8 && "
                  "./convert-sanitized ../tests/fixtures/stories260K.bin forward.q4 4") == 0);
    check_groups("build/forward.q8", "neon", 1);
    check_groups("build/forward.q4", "neon", 1);
    puts("forward ok");
    return 0;
}
