#include <math.h>
#include <stdint.h>

#include "expect.h"
#include "file.h"
#include "forward.h"

// How far a logit may be from PyTorch's. PLAN.md section 5 says how it was chosen.
static const float TOLERANCE = 1e-4f;

// The logits file comes from tools/reference.py, which describes the format.
static void check(const struct model *m, const struct file *file, const char *kernel, int threads) {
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
    for (int p = 0; p < positions; p++) {
        const float *logits = forward(&s, tokens[p], p);
        int best = 0;
        for (int i = 0; i < m->vocab; i++) {
            EXPECT(isfinite(logits[i])); // fmaxf and > both skip NaN
            worst = fmaxf(worst, fabsf(logits[i] - want[(long)p * m->vocab + i]));
            best = logits[i] > logits[best] ? i : best;
        }
        EXPECT(p + 1 == positions || best == tokens[p + 1]);
    }
    printf("forward: %s, %d threads, largest difference from PyTorch %g\n", kernel, threads, (double)worst);
    EXPECT(worst <= TOLERANCE);
    session_close(&s);
    team_close(team);
}

int main(int argc, char **argv) {
    EXPECT(argc == 1 || argc == 3);
    struct model m;
    struct file file;
    EXPECT(!model_open(&m, argc == 3 ? argv[1] : "tests/fixtures/stories260K.bin"));
    EXPECT(!file_open(&file, argc == 3 ? argv[2] : "tests/fixtures/stories260K.logits", 8));
    check(&m, &file, "plain", 1);
    check(&m, &file, "accelerate", 1);
    check(&m, &file, "accelerate", 3);
    file_close(&file);
    model_close(&m);
    puts("forward ok");
    return 0;
}
