// Average loss per token on the first stories of a text file, to compare weight formats.
// Stories are separated by <|endoftext|>. One longer than the model's context is cut off there.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "forward.h"
#include "tokenizer.h"

static const char SEPARATOR[] = "<|endoftext|>";

struct total {
    int stories;
    int tokens;
    double loss;
};

// How surprised the model is by `next`: minus the log of the probability it gave it.
static double surprise(const float *logits, int vocab, int next) {
    double others = 0; // compared with the probability of `next`
    for (int i = 0; i < vocab; i++) {
        if (i != next) {
            others += exp((double)logits[i] - (double)logits[next]);
        }
    }
    return log1p(others);
}

static void read_story(struct total *total, struct session *s, const int *tokens, int count) {
    int token = TOKEN_BEGIN;
    for (int i = 0; i < count && i < s->model->context; i++) {
        total->loss += surprise(forward(s, &token, 1, i, 1), s->model->vocab, tokens[i]);
        total->tokens++;
        token = tokens[i];
    }
    total->stories++;
}

// Returns false when there is not enough memory.
static bool read_text(struct total *total, struct session *s, const struct tokenizer *t,
                      const struct file *text, long stories) {
    const char *at = text->bytes;
    const char *end = at + text->size;
    while (at < end && total->stories < stories) {
        const char *stop = memmem(at, (size_t)(end - at), SEPARATOR, strlen(SEPARATOR));
        const char *next = stop ? stop + strlen(SEPARATOR) : end;
        stop = stop ? stop : end;
        while (at < stop && *at == '\n') {
            at++;
        }
        while (stop > at && stop[-1] == '\n') {
            stop--;
        }
        if (at < stop) {
            const size_t length = (size_t)(stop - at);
            char *story = strndup(at, length);
            int *tokens = malloc((length + 1) * sizeof *tokens);
            if (!story || !tokens) {
                return false; // the program ends here
            }
            read_story(total, s, tokens, tokenizer_encode(t, story, tokens));
            free(tokens);
            free(story);
        }
        at = next;
    }
    return true;
}

static int fail(const char *path, const char *error) {
    fprintf(stderr, "loss: %s: %s\n", path, error);
    return 1;
}

int main(int argc, char **argv) {
    char *rest = "";
    const long stories = argc == 7 ? strtol(argv[4], &rest, 10) : 0;
    if (stories < 1 || *rest) {
        fputs("usage: loss model.bin tokenizer.bin text.txt stories plain|accelerate|neon threads\n", stderr);
        return 2;
    }
    struct model m;
    struct tokenizer t;
    struct file text;
    struct session s;
    const char *error = model_open(&m, argv[1]);
    if (error) {
        return fail(argv[1], error);
    }
    struct team *team = team_open(argv[5], m.bits, team_threads(argv[6]));
    if (!team) {
        return fail(argv[5], "no such kernel for this model, not 1 to 64 threads, or they could not start");
    }
    error = tokenizer_open(&t, argv[2], m.vocab);
    if (error) {
        return fail(argv[2], error);
    }
    error = file_open(&text, argv[3], 1);
    if (error) {
        return fail(argv[3], error);
    }
    if (memchr(text.bytes, 0, text.size)) {
        return fail(argv[3], "has a zero byte, which would hide the rest of its story");
    }
    struct total total = {0};
    if (!session_open(&s, &m, team) || !read_text(&total, &s, &t, &text, stories)) {
        return fail(argv[1], "not enough memory");
    }
    if (total.stories < stories) {
        return fail(argv[3], "has fewer stories than that");
    }
    const double average = total.loss / total.tokens;
    if (!isfinite(average)) {
        return fail(argv[1], "the loss is not a number");
    }
    printf("{\"stories\": %d, \"tokens\": %d, \"loss_per_token\": %.6f}\n", total.stories, total.tokens, average);
    session_close(&s);
    team_close(team);
    file_close(&text);
    tokenizer_close(&t);
    model_close(&m);
    return 0;
}
