#ifndef SAMPLE_H
#define SAMPLE_H

#include <stdint.h>

struct candidate {
    float probability;
    int token;
};

struct sampler {
    float temperature;            // 0 always takes the likeliest token
    float top_p;                  // choose among the likeliest tokens that together reach this
    uint64_t random;              // the seed at first, then the state
    struct candidate *candidates; // [vocab], working memory
};

// Picks the next token. Overwrites the logits.
int sample(struct sampler *s, float *logits, int vocab);

#endif
