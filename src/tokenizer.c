#include "tokenizer.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Ids 0 to 2 are unknown, begin and end. The next 256 stand for single bytes. The rest are text.
enum { FIRST_BYTE = 3, FIRST_TEXT = FIRST_BYTE + 256 };

static int compare_text(const void *a, const void *b) {
    const struct piece *x = a;
    const struct piece *y = b;
    const int shorter = x->length < y->length ? x->length : y->length;
    const int order = memcmp(x->text, y->text, (size_t)shorter);
    return order ? order : x->length - y->length;
}

// The file is the longest length, then a score, a length and the text of each piece.
static bool read_pieces(struct tokenizer *t) {
    const char *at = (const char *)t->file.bytes + sizeof(int32_t);
    const char *end = (const char *)t->file.bytes + t->file.size;
    t->longest = 1;
    for (int id = 0; id < t->vocab; id++) {
        float score;
        int32_t length;
        if (end - at < (ptrdiff_t)(sizeof score + sizeof length)) {
            return false;
        }
        memcpy(&score, at, sizeof score);
        memcpy(&length, at + sizeof score, sizeof length);
        at += sizeof score + sizeof length;
        if (length < 1 || length > end - at) {
            return false;
        }
        t->pieces[id] = (struct piece){at, length, score, id};
        t->longest = length > t->longest ? length : t->longest;
        at += length;
    }
    return at == end;
}

const char *tokenizer_open(struct tokenizer *t, const char *path, int vocab) {
    if (vocab <= FIRST_TEXT) {
        return "the vocabulary is too small for this tokenizer format";
    }
    const char *error = file_open(&t->file, path, sizeof(int32_t));
    if (error) {
        return error;
    }
    const size_t count = (size_t)vocab;
    const size_t text_count = count - FIRST_TEXT;
    t->vocab = vocab;
    t->pieces = malloc((count + text_count) * sizeof *t->pieces);
    if (!t->pieces || !read_pieces(t)) {
        tokenizer_close(t);
        return "not a tokenizer file for this vocabulary size";
    }
    t->sorted = t->pieces + count;
    memcpy(t->sorted, t->pieces + FIRST_TEXT, text_count * sizeof *t->pieces);
    qsort(t->sorted, text_count, sizeof *t->sorted, compare_text);
    return NULL;
}

void tokenizer_close(struct tokenizer *t) {
    free(t->pieces);
    file_close(&t->file);
}

static const struct piece *find(const struct tokenizer *t, const char *text, int length) {
    const struct piece key = {.text = text, .length = length};
    return bsearch(&key, t->sorted, (size_t)(t->vocab - FIRST_TEXT), sizeof key, compare_text);
}

// Joins the neighbours that form the best-scoring piece, until none do. Part i of the text
// runs from starts[i] to starts[i + 1]. Returns how many parts are left.
static int merge(const struct tokenizer *t, const char *text, int *starts, int count) {
    for (;;) {
        int best = -1;
        float best_score = -INFINITY;
        for (int i = 0; i + 2 <= count; i++) {
            const struct piece *joined = find(t, text + starts[i], starts[i + 2] - starts[i]);
            if (joined && joined->score > best_score) {
                best = i;
                best_score = joined->score;
            }
        }
        if (best < 0) {
            return count;
        }
        memmove(&starts[best + 1], &starts[best + 2], (size_t)(count - best - 1) * sizeof *starts);
        count--;
    }
}

int tokenizer_encode(const struct tokenizer *t, const char *input, int *tokens) {
    if (!*input) {
        return 0;
    }
    // Words are stored with the space before them, so the first word needs one too.
    const int length = (int)strlen(input) + 1;
    char *text = malloc((size_t)length);
    int *starts = malloc(((size_t)length + 1) * sizeof *starts);
    if (!text || !starts) {
        abort();
    }
    text[0] = ' ';
    memcpy(text + 1, input, (size_t)length - 1);

    // Start with one part per UTF-8 character: bytes of the form 10xxxxxx continue one,
    // unless broken text starts with such a byte. The added space is always its own part.
    int count = 0;
    for (int i = 0; i < length; i++) {
        if (i == 1 || (text[i] & 0xC0) != 0x80) {
            starts[count++] = i;
        }
    }
    starts[count] = length;
    count = merge(t, text, starts, count);

    int written = 0;
    for (int i = 0; i < count; i++) {
        const struct piece *piece = find(t, text + starts[i], starts[i + 1] - starts[i]);
        if (piece) {
            tokens[written++] = piece->id;
            continue;
        }
        for (int at = starts[i]; at < starts[i + 1]; at++) {
            tokens[written++] = FIRST_BYTE + (unsigned char)text[at];
        }
    }
    free(text);
    free(starts);
    return written;
}

int tokenizer_decode(const struct tokenizer *t, int previous, int token, char *out) {
    if (token < FIRST_BYTE) {
        return 0;
    }
    if (token < FIRST_TEXT) {
        out[0] = (char)(token - FIRST_BYTE);
        return 1;
    }
    const struct piece *piece = &t->pieces[token];
    const int skip = previous == TOKEN_BEGIN && piece->text[0] == ' '; // added by encode
    memcpy(out, piece->text + skip, (size_t)(piece->length - skip));
    return piece->length - skip;
}
