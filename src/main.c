#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "forward.h"
#include "sample.h"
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
    "  -j count  threads that share the work (default 3)\n";

struct options {
    const char *model, *tokenizer, *prompt;
    uint64_t count;
    const char *kernel;
    int threads;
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

// The largest value is the last one a double can tell from the next.
static uint64_t whole_number(const char *text, double smallest) {
    const double value = number(text, smallest, 0x1p53 - 1);
    if (value != (double)(uint64_t)value) {
        fail(text, "not a number in the allowed range");
    }
    return (uint64_t)value;
}

static struct options read_options(int argc, char **argv) {
    // 3 threads are the fastest on an M4 when cold; more only wait for memory.
    struct options o = {.prompt = "", .count = UINT64_MAX, .threads = 3,
                        .sampler = {.temperature = 1, .top_p = 0.9f, .random = 1}};
    for (int c; (c = getopt(argc, argv, "i:n:t:p:s:k:j:")) != -1;) {
        switch (c) {
        case 'i': o.prompt = optarg; break;
        case 'n': o.count = whole_number(optarg, 1); break;
        case 't': o.sampler.temperature = (float)number(optarg, 0, 100); break;
        case 'p': o.sampler.top_p = (float)number(optarg, 0, 1); break;
        case 's': o.sampler.random = whole_number(optarg, 0); break;
        case 'k': o.kernel = optarg; break;
        case 'j': o.threads = team_threads(optarg); break;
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
    o.model = argv[optind];
    o.tokenizer = argv[optind + 1];
    return o;
}

static void generate(struct session *s, const struct tokenizer *t, struct options *o) {
    const int context = s->model->context;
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
    int read = 0;
    for (int last = given; last < limit; last++) { // the last token there is so far
        float *logits = NULL;
        while (read <= last) {
            const int left = last + 1 - read;
            const int count = left < MOST_TOKENS ? left : MOST_TOKENS;
            logits = forward(s, tokens + read, count, read, 1);
            read += count;
        }
        const int next = sample(&o->sampler, logits, t->vocab);
        if (next == TOKEN_BEGIN || next == TOKEN_END) {
            break; // the training stories were separated by begin tokens
        }
        fwrite(text, 1, (size_t)tokenizer_decode(t, tokens[last], next, text), stdout);
        fflush(stdout);
        tokens[last + 1] = next;
    }
    putchar('\n');
    free(tokens);
    free(text);
    free(o->sampler.candidates);
}

int main(int argc, char **argv) {
    struct options o = read_options(argc, argv);
    struct model m;
    struct tokenizer t;
    struct session s;
    const char *error = model_open(&m, o.model);
    if (error) {
        fail(o.model, error);
    }
    error = tokenizer_open(&t, o.tokenizer, m.vocab);
    if (error) {
        fail(o.tokenizer, error);
    }
    const char *kernel = o.kernel ? o.kernel : m.bits == 32 ? "accelerate" : "neon";
    struct team *team = team_open(kernel, m.bits, o.threads);
    if (!team) {
        fail(kernel, "not a kernel for this model, or its threads could not start");
    }
    if (!session_open(&s, &m, team)) {
        fail(o.model, "not enough memory");
    }
    generate(&s, &t, &o);
    session_close(&s);
    team_close(team);
    tokenizer_close(&t);
    model_close(&m);
    return 0;
}
