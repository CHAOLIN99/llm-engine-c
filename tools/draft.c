// Writes a few stories with guesses from a smaller model and prints the speed as JSON.
// How many guesses are right depends on the text, so one story would say little.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "generate.h"
#include "tokenizer.h"

enum { ADDED = 200, MOST_GIVEN = 32 }; // tokens for each story, at most

static const char *const PROMPTS[] = {
    "",
    "One day, a girl named Lily went to the park",
    "Tom and his dog were playing with a ball",
    "The little bird was sad because",
    "\"Can I have a cookie?\" asked Ben.",
    "There was a big storm in the forest.",
};
enum { STORIES = sizeof PROMPTS / sizeof *PROMPTS };

struct total {
    double seconds;
    int tokens, checks;
};

static double now(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9;
}

// Stops where the story ends: the start of another one is easy to guess, and build/llm does not write it.
// The time to read the prompt does not count, except for the small model, which reads it to make its first guess.
static void write_story(struct total *total, struct generator g, const int *prompt, int last) {
    int tokens[1 + MOST_GIVEN + 1 + ADDED];
    for (int i = 0; i <= last; i++) {
        tokens[i] = prompt[i];
    }
    struct session *small = g.small;
    g.small = NULL;
    last += generate(&g, tokens, last, last + 1);
    g.small = small;
    const int limit = last + ADDED;
    const double start = now();
    for (bool ended = false; last < limit && !ended; total->checks++) {
        const int end = last + generate(&g, tokens, last, limit);
        while (last < end && !ended) {
            last++;
            total->tokens++;
            ended = tokens[last] == TOKEN_BEGIN || tokens[last] == TOKEN_END;
        }
    }
    total->seconds += now() - start;
}

_Noreturn static void fail(const char *what, const char *error) {
    fprintf(stderr, "draft: %s: %s\n", what, error);
    exit(1);
}

static void open_model(struct model *m, const char *path) {
    const char *error = model_open(m, path);
    if (error) {
        fail(path, error);
    }
    if (m->context < 1 + MOST_GIVEN + 1 + ADDED) {
        fail(path, "its context is too short to measure");
    }
}

static struct total write_stories(struct generator g, const struct tokenizer *t) {
    struct total total = {0};
    for (int i = -1; i < STORIES; i++) { // the first story also loads the weights from disk, so it is written twice
        const char *text = PROMPTS[i < 0 ? 0 : i];
        int prompt[128] = {TOKEN_BEGIN}; // more than any of the texts has bytes
        const int given = tokenizer_encode(t, text, prompt + 1);
        if (given > MOST_GIVEN) {
            fail(text, "too many tokens");
        }
        if (i == 0) {
            total = (struct total){0};
        }
        write_story(&total, g, prompt, given);
    }
    return total;
}

int main(int argc, char **argv) {
    char *rest = "";
    const long guesses = argc == 7 ? strtol(argv[4], &rest, 10) : -1;
    if (guesses < 0 || guesses >= MOST_TOKENS || *rest) {
        fputs("usage: draft model small-model tokenizer.bin guesses plain|accelerate|neon threads\n"
              "0 guesses do without the small model.\n", stderr);
        return 2;
    }
    struct model m;
    struct model draft;
    struct session large;
    struct session small;
    struct tokenizer t;
    open_model(&m, argv[1]);
    open_model(&draft, argv[2]);
    if (draft.vocab != m.vocab || draft.bits != m.bits) {
        fail(argv[2], "needs the same vocabulary and size of weights as the model it guesses for");
    }
    const char *error = tokenizer_open(&t, argv[3], m.vocab);
    if (error) {
        fail(argv[3], error);
    }
    struct team *team = team_open(argv[5], m.bits, team_threads(argv[6]));
    if (!team) {
        fail(argv[5], "no such kernel for this model, not 1 to 64 threads, or they could not start");
    }
    if (!session_open(&large, &m, team) || !session_open(&small, &draft, team)) {
        fail(argv[1], "not enough memory");
    }
    struct sampler likeliest = {.temperature = 0};
    const struct generator g = {.large = &large, .small = guesses > 0 ? &small : NULL,
                                .sampler = &likeliest, .guesses = (int)guesses};
    const struct total total = write_stories(g, &t);
    printf("{\"generated_tokens_per_second\": %.2f, \"tokens_per_check\": %.3f}\n", total.tokens / total.seconds,
           (double)total.tokens / total.checks);
    session_close(&large);
    session_close(&small);
    team_close(team);
    tokenizer_close(&t);
    model_close(&m);
    model_close(&draft);
    return 0;
}
