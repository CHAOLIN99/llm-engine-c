#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "generate.h"
#include "tokenizer.h"

static const char *const USAGE =
    "usage: llm [options] model.bin tokenizer.bin\n"
    "  -i text   start the story with this text\n"
    "  -n count  stop after this many tokens, prompt included (default: as many as the model allows)\n"
    "  -t value  temperature: 0 always takes the likeliest token, higher is more varied (default 1)\n"
    "  -p value  choose among the likeliest tokens that together reach this share (default 0.9)\n"
    "  -s seed   the same seed gives the same story (default 1)\n"
    "  -k name   how to multiply: accelerate for 32-bit models and neon for smaller ones (the defaults),\n"
    "            or plain, the slow reference for both\n"
    "  -d model  a smaller model that guesses the next tokens, to be faster; needs -t 0, and the same\n"
    "            vocabulary and size of weights\n"
    "  -g count  how many tokens it guesses at a time, 1 to 15 (default 4)\n"
    "  -j count  threads that share the work (default 3)\n";

struct options {
    const char *model, *tokenizer, *prompt, *draft;
    uint64_t count;
    const char *kernel;
    int threads, guesses;
    struct sampler sampler;
};

static void fail(const char *what, const char *why) {
    fprintf(stderr, "llm: %s: %s\n", what, why);
    exit(1);
}

static double number(const char *text, double smallest, double largest) {
    char *end;
    const double value = strtod(text, &end);
    if (end == text || *end || !(value >= smallest && value <= largest)) {
        fail(text, "not a number in the allowed range");
    }
    return value;
}

static const double LARGEST = 0x1p53 - 1; // the last whole number a double can tell from the next

static uint64_t whole_number(const char *text, double smallest, double largest) {
    const double value = number(text, smallest, largest);
    if (value != (double)(uint64_t)value) {
        fail(text, "not a number in the allowed range");
    }
    return (uint64_t)value;
}

static struct options read_options(int argc, char **argv) {
    // 3 threads are the fastest on an M4 when cold; more only wait for memory.
    struct options o = {.prompt = "", .count = UINT64_MAX, .threads = 3, .guesses = 4,
                        .sampler = {.temperature = 1, .top_p = 0.9f, .random = 1}};
    for (int c; (c = getopt(argc, argv, "i:n:t:p:s:k:j:d:g:")) != -1;) {
        switch (c) {
        case 'i': o.prompt = optarg; break;
        case 'n': o.count = whole_number(optarg, 1, LARGEST); break;
        case 't': o.sampler.temperature = (float)number(optarg, 0, 100); break;
        case 'p': o.sampler.top_p = (float)number(optarg, 0, 1); break;
        case 's': o.sampler.random = whole_number(optarg, 0, LARGEST); break;
        case 'k': o.kernel = optarg; break;
        case 'j': o.threads = team_threads(optarg); break;
        case 'd': o.draft = optarg; break;
        case 'g': o.guesses = (int)whole_number(optarg, 1, MOST_TOKENS - 1); break;
        default: fputs(USAGE, stderr); exit(2);
        }
    }
    if (argc - optind != 2) {
        fputs(USAGE, stderr);
        exit(2);
    }
    if (o.threads == 0) {
        fail("-j", "not a whole number from 1 to 64");
    }
    if (o.draft && o.sampler.temperature != 0) {
        fail("-d", "guessing only works with -t 0");
    }
    o.model = argv[optind];
    o.tokenizer = argv[optind + 1];
    return o;
}

static void tell(struct session *large, struct session *small, const struct tokenizer *t, struct options *o) {
    const int context = large->model->context;
    int *tokens = malloc((strlen(o->prompt) + 2 + (size_t)context) * sizeof *tokens); // the whole text
    char *text = malloc((size_t)t->longest);
    o->sampler.candidates = malloc((size_t)t->vocab * sizeof *o->sampler.candidates);
    if (!tokens || !text || !o->sampler.candidates) {
        fail("prompt", "not enough memory");
    }
    tokens[0] = TOKEN_BEGIN;
    const int given = tokenizer_encode(t, o->prompt, tokens + 1);
    const int limit = o->count < (uint64_t)context ? (int)o->count : context;
    if (given > limit) {
        fail("prompt", "longer than the model or -n allows");
    }

    for (int i = 0; i < given; i++) {
        fwrite(text, 1, (size_t)tokenizer_decode(t, tokens[i], tokens[i + 1], text), stdout);
    }
    fflush(stdout);
    struct generator g = {.large = large, .small = small, .sampler = &o->sampler, .guesses = o->guesses};
    bool ended = false; // the training stories were separated by begin tokens
    for (int last = given; last < limit && !ended;) {
        const int end = last + generate(&g, tokens, last, limit);
        for (; last < end && !ended; last++) {
            const int next = tokens[last + 1];
            ended = next == TOKEN_BEGIN || next == TOKEN_END;
            if (!ended) {
                fwrite(text, 1, (size_t)tokenizer_decode(t, tokens[last], next, text), stdout);
            }
        }
        fflush(stdout);
    }
    putchar('\n');
    free(tokens);
    free(text);
    free(o->sampler.candidates);
}

static void open_model(struct model *m, const char *path) {
    const char *error = model_open(m, path);
    if (error) {
        fail(path, error);
    }
}

int main(int argc, char **argv) {
    struct options o = read_options(argc, argv);
    struct model m;
    struct model draft;
    struct tokenizer t;
    struct session large;
    struct session small;
    open_model(&m, o.model);
    if (o.draft) {
        open_model(&draft, o.draft);
        if (draft.vocab != m.vocab || draft.bits != m.bits) {
            fail(o.draft, "needs the same vocabulary and size of weights as the model it guesses for");
        }
    }
    const char *error = tokenizer_open(&t, o.tokenizer, m.vocab);
    if (error) {
        fail(o.tokenizer, error);
    }
    const char *kernel = o.kernel ? o.kernel : m.bits == 32 ? "accelerate" : "neon";
    struct team *team = team_open(kernel, m.bits, o.threads);
    if (!team) {
        fail(kernel, "not a kernel for this model, or its threads could not start");
    }
    if (!session_open(&large, &m, team)) {
        fail(o.model, "not enough memory");
    }
    if (o.draft && !session_open(&small, &draft, team)) {
        fail(o.draft, "not enough memory");
    }
    tell(&large, o.draft ? &small : NULL, &t, &o);
    if (o.draft) {
        session_close(&small);
        model_close(&draft);
    }
    session_close(&large);
    team_close(team);
    tokenizer_close(&t);
    model_close(&m);
    return 0;
}
