#ifndef FORWARD_H
#define FORWARD_H

#include <stdbool.h>

#include "model.h"
#include "team.h"

enum { MOST_TOKENS = 16 }; // that can be read together; 32 gained only 3 to 6%

// The working memory for one text. Tokens are read in order, up to MOST_TOKENS (most) at a time.
struct session {
    const struct model *model;
    struct team *team;
    float *memory;   // one block that holds everything below
    float *keys;     // [layers][context][kv_heads * head size], kept for later positions
    float *values;   // the same shape
    float *state;    // [most][dim]
    float *normed;   // [most][dim]
    float *query;    // [most][dim]
    float *mixed;    // [most][dim]
    float *change;   // [most][dim]
    float *gate;     // [most][hidden]
    float *up;       // [most][hidden]
    float *scores;   // [context]
    float *logits;   // [most][vocab]
    float *rounded;  // room for [most][the larger of dim and hidden] bytes: the input for 8-bit or 4-bit weights
};

// Returns false when there is not enough memory. Close the session only after success.
bool session_open(struct session *s, const struct model *m, struct team *team);
void session_close(struct session *s);

// Reads `count` tokens, the first one at `position`. Returns [wanted][vocab]: for each of the last `wanted`
// tokens, the logits for the one after it. The caller may overwrite them; the next call does.
// Needs 1 <= wanted <= count <= MOST_TOKENS, 0 <= token < vocab, every position before `position` read
// already, and all positions below context.
float *forward(struct session *s, const int *tokens, int count, int position, int wanted);

#endif
