#include "generate.h"

#include "tokenizer.h"

static int smaller(int a, int b) {
    return a < b ? a : b;
}

// Reads the tokens before `end` that are still unread. Returns the logits for the last `wanted` ones.
static float *read_until(struct session *s, int *read, const int *tokens, int end, int wanted) {
    while (end - *read > MOST_TOKENS) {
        const int count = smaller(MOST_TOKENS, end - *read - wanted); // the last ones have to be read together
        forward(s, tokens + *read, count, *read, 1);
        *read += count;
    }
    const int first = *read;
    *read = end;
    return forward(s, tokens + first, end - first, first, wanted);
}

int generate(struct generator *g, int *tokens, int last, int limit) {
    const int vocab = g->large->model->vocab;
    int *next = tokens + last + 1;
    int guesses = 0;
    if (g->small) {
        // The large model adds one token of its own, and the small one may have a shorter context.
        const int most = smaller(g->guesses, smaller(limit - last - 1, g->small->model->context - last));
        for (; guesses < most; guesses++) {
            next[guesses] = sample(g->sampler, read_until(g->small, &g->small_read, tokens, last + 1 + guesses, 1), vocab);
        }
    }
    float *logits = read_until(g->large, &g->large_read, tokens, last + 1 + guesses, guesses + 1);
    int count = 0;
    for (bool right = true; right; count++) {
        const int token = sample(g->sampler, logits + (long)count * vocab, vocab);
        right = count < guesses && token == next[count] && token != TOKEN_BEGIN && token != TOKEN_END;
        next[count] = token;
    }
    // What was read after the last token kept does not count.
    g->large_read = last + count;
    g->small_read = smaller(g->small_read, last + count);
    return count;
}
