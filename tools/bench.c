// Takes one measurement and prints it as JSON. tools/bench.py runs this many times; each run
// is its own process, so peak memory belongs to one setting.
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#include "forward.h"
#include "sample.h"
#include "tokenizer.h"

enum { PROMPT_TOKENS = 128, GENERATED_TOKENS = 200 };
enum { CHECKED = 5 }; // tokens read at once to check 4 guesses, which needs the logits for all of them

static double now(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9;
}

static double read_prompt(struct session *s, int group, bool all_logits) {
    int tokens[PROMPT_TOKENS];
    for (int i = 0; i < PROMPT_TOKENS; i++) {
        tokens[i] = i % s->model->vocab; // which tokens they are does not change the work
    }
    const double start = now();
    for (int i = 0; i < PROMPT_TOKENS; i += group) {
        const int count = PROMPT_TOKENS - i < group ? PROMPT_TOKENS - i : group;
        forward(s, tokens + i, count, i, all_logits ? count : 1);
    }
    return (double)PROMPT_TOKENS / (now() - start);
}

static double generate(struct session *s) {
    struct sampler likeliest = {.temperature = 0};
    int token = TOKEN_BEGIN;
    const double start = now();
    int position = 0;
    for (; position < GENERATED_TOKENS; position++) {
        token = sample(&likeliest, forward(s, &token, 1, position, 1), s->model->vocab);
    }
    return position / (now() - start);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fputs("usage: bench model.bin seconds-to-heat-up-first plain|accelerate|neon threads\n", stderr);
        return 2;
    }
    struct model m;
    struct session s;
    struct team *team = NULL;
    const char *error = model_open(&m, argv[1]);
    if (!error && m.context < GENERATED_TOKENS) {
        error = "the model's context is too short to measure";
    }
    if (!error) {
        team = team_open(argv[3], m.bits, team_threads(argv[4]));
        error = team ? NULL : "no such kernel for this model, not 1 to 64 threads, or they could not start";
    }
    if (!error && !session_open(&s, &m, team)) {
        error = "not enough memory";
    }
    if (error) {
        fprintf(stderr, "bench: %s: %s\n", argv[1], error);
        return 1;
    }

    const double heated = now() + strtod(argv[2], NULL);
    generate(&s); // the first pass also loads the weights from disk
    while (now() < heated) {
        generate(&s);
    }
    const double prompt = read_prompt(&s, MOST_TOKENS, false);
    const double one_by_one = read_prompt(&s, 1, true);
    const double checked = read_prompt(&s, CHECKED, true);
    const double generation = generate(&s);

    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    printf("{\"prompt_tokens_per_second\": %.2f, \"one_by_one_tokens_per_second\": %.2f, "
           "\"checked_tokens_per_second\": %.2f, \"generated_tokens_per_second\": %.2f, "
           "\"peak_memory_bytes\": %ld, \"weights_bytes\": %zu}\n",
           prompt, one_by_one, checked, generation, usage.ru_maxrss, m.file.size);
    session_close(&s);
    team_close(team);
    model_close(&m);
    return 0;
}
