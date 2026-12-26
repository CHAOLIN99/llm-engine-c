#ifndef TOKENIZER_H
#define TOKENIZER_H

#include "file.h"

enum { TOKEN_BEGIN = 1, TOKEN_END = 2 };

struct piece {
    const char *text; // not zero-terminated
    int length;
    float score;
    int id;
};

struct tokenizer {
    struct piece *pieces; // [vocab], by id
    struct piece *sorted; // the pieces that can match text, by text
    int vocab;
    int longest; // bytes in the longest piece
    struct file file;
};

// Returns NULL, or what is wrong with the file. Close the tokenizer only after success.
const char *tokenizer_open(struct tokenizer *t, const char *path, int vocab);
void tokenizer_close(struct tokenizer *t);

// Writes at most strlen(text) + 1 tokens and returns how many. Adds no begin token.
int tokenizer_encode(const struct tokenizer *t, const char *text, int *tokens);

// Writes at most t->longest bytes and returns how many. `previous` is the token before this one.
// Tokens must be below t->vocab.
int tokenizer_decode(const struct tokenizer *t, int previous, int token, char *out);

#endif
