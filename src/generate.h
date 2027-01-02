#ifndef GENERATE_H
#define GENERATE_H

#include "forward.h"
#include "sample.h"

// Continues a text. With a small model, that one guesses the next tokens and the large one checks them all at
// once, which is faster than writing them one by one. The text is what the large model would write alone.
struct generator {
    struct session *large;
    struct session *small; // or NULL: no guesses. Needs the same vocabulary, and a temperature of 0
    struct sampler *sampler;
    int guesses;    // at a time, below MOST_TOKENS
    int large_read; // how many tokens each model has read, 0 at first
    int small_read;
};

// tokens[0] to tokens[last] are the text so far. Adds at least one token after them, and none after
// tokens[limit] or after adding a begin or end token, where a story ends. Returns how many.
// Needs last < limit <= the large model's context.
int generate(struct generator *g, int *tokens, int last, int limit);

#endif
