#ifndef FORWARD_H
#define FORWARD_H

#include <stdbool.h>

#include "model.h"
#include "team.h"

// The working memory for one text. Tokens are read one at a time, in order.
struct session {
    const struct model *model;
    struct team *team;
    float *memory;   // one block that holds everything below
    float *keys;     // [layers][context][kv_heads * head size], kept for later positions
    float *values;   // the same shape
    float *state;    // [dim]
    float *normed;   // [dim]
    float *query;    // [dim]
    float *mixed;    // [dim]
    float *change;   // [dim]
    float *gate;     // [hidden]
    float *up;       // [hidden]
    float *scores;   // [context]
    float *logits;   // [vocab]
    float *rounded;  // room for [the larger of dim and hidden] bytes: the input of an 8-bit multiplication
};

// Returns false when there is not enough memory. Close the session only after success.
bool session_open(struct session *s, const struct model *m, struct team *team);
void session_close(struct session *s);

// Reads one token and returns the logits for the next one. The caller may overwrite them;
// the next call does.
// Needs 0 <= token < vocab, and position 0, 1, 2, ... below context.
float *forward(struct session *s, int token, int position);

#endif
