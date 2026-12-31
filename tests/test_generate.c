#include <string.h>

#include "expect.h"
#include "generate.h"

enum { LIMIT = 100, MOST_GIVEN = 40 };

// Writes a text after `given` tokens and returns how many times the large model had to read.
// With `reread`, the small model starts over each time, so that nothing old can be left in it.
static int write_text(int *tokens, struct model *large, struct model *small, int guesses, int given, bool reread) {
    struct team *team = team_open("plain", large->bits, 1);
    struct team *small_team = team_open("plain", small->bits, 1);
    struct session s;
    struct session guessing;
    struct sampler likeliest = {.temperature = 0};
    EXPECT(team && small_team && session_open(&s, large, team) && session_open(&guessing, small, small_team));
    struct generator g = {&s, guesses > 0 ? &guessing : NULL, &likeliest, guesses, 0, 0};
    int rounds = 0;
    tokens[LIMIT + 1] = -1;
    for (int last = given; last < LIMIT; rounds++) {
        const int added = generate(&g, tokens, last, LIMIT);
        EXPECT(added >= 1 && added <= guesses + 1);
        last += added;
        EXPECT(g.small_read <= small->context);
        g.small_read = reread ? 0 : g.small_read;
        EXPECT(last <= LIMIT);
    }
    EXPECT(tokens[LIMIT + 1] == -1);
    session_close(&s);
    session_close(&guessing);
    team_close(team);
    team_close(small_team);
    return rounds;
}

// Guesses must never change the text. When the small model guesses well, there are fewer rounds.
static void check(struct model *large, struct model *small, bool same_model) {
    int want[LIMIT + 2];
    int got[LIMIT + 2];
    for (int given = 0; given <= MOST_GIVEN; given += 20) { // also prompts longer than one group
        for (int i = 0; i <= given; i++) {
            want[i] = got[i] = i == 0 ? 1 : rand() % large->vocab;
        }
        EXPECT(write_text(want, large, small, 0, given, false) == LIMIT - given);
        static const int counts[] = {1, 2, 4, 7, MOST_TOKENS - 1};
        for (size_t i = 0; i < sizeof counts / sizeof *counts; i++) {
            const int guesses = counts[i];
            const int rounds = write_text(got, large, small, guesses, given, false);
            EXPECT(memcmp(got, want, sizeof want) == 0);
            if (guesses == 4 && given == 0) { // once is enough, it is slow
                EXPECT(write_text(got, large, small, guesses, given, true) == rounds);
            }
            const int fewest = (LIMIT - given + guesses) / (guesses + 1);
            EXPECT(same_model ? rounds == fewest : rounds > fewest && rounds < LIMIT - given);
        }
    }
}

int main(void) {
    struct model m;
    struct model small;
    EXPECT(system("rm -f build/generate.q4 && "
                  "./build/convert-sanitized tests/fixtures/stories260K.bin build/generate.q4 4") == 0);
    EXPECT(!model_open(&m, "tests/fixtures/stories260K.bin") && !model_open(&small, "build/generate.q4"));
    check(&m, &m, true);
    check(&m, &small, false); // it is sometimes wrong
    small.context = 60;       // it can only guess the beginning
    check(&m, &small, false);
    model_close(&m);
    model_close(&small);
    puts("generate ok");
    return 0;
}
