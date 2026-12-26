#include "sample.h"

#include <stdlib.h>

#include "kernels.h"

// SplitMix64, by Sebastiano Vigna (public domain). Returns a value from 0 up to, not including, 1.
static float next_random(uint64_t *state) {
    uint64_t z = *state += 0x9E3779B97F4A7C15U;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9U;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBU;
    return (float)((z ^ (z >> 31)) >> 40) * 0x1p-24f;
}

static int likeliest(const float *logits, int vocab) {
    int best = 0;
    for (int i = 1; i < vocab; i++) {
        best = logits[i] > logits[best] ? i : best;
    }
    return best;
}

static int by_probability(const void *a, const void *b) {
    const struct candidate *x = a;
    const struct candidate *y = b;
    if (x->probability != y->probability) {
        return x->probability < y->probability ? 1 : -1;
    }
    return x->token - y->token;
}

int sample(struct sampler *s, float *logits, int vocab) {
    const int best = likeliest(logits, vocab);
    if (s->temperature == 0.0f) {
        return best;
    }
    const float largest = logits[best];
    for (int i = 0; i < vocab; i++) {
        logits[i] = (logits[i] - largest) / s->temperature; // in this order, a tiny temperature cannot overflow
    }
    softmax(logits, vocab);

    // All tokens below this share add up to less than 1 - top_p, so the others reach top_p
    // without them. Leaving them out keeps the sort short.
    const float smallest = (1.0f - s->top_p) / (float)vocab;
    int count = 0;
    for (int i = 0; i < vocab; i++) {
        if (logits[i] >= smallest) {
            s->candidates[count++] = (struct candidate){logits[i], i};
        }
    }
    if (count == 0) {
        return best; // rounding with top_p near 0, or a broken model that gives NaN
    }
    qsort(s->candidates, (size_t)count, sizeof *s->candidates, by_probability);

    float total = 0.0f;
    int kept = 0;
    do {
        total += s->candidates[kept++].probability;
    } while (kept < count && total < s->top_p);
    float left = next_random(&s->random) * total;
    int chosen = 0;
    while (chosen < kept - 1 && left >= s->candidates[chosen].probability) {
        left -= s->candidates[chosen++].probability;
    }
    return s->candidates[chosen].token;
}
