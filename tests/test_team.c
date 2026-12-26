#include <string.h>
#include <unistd.h>

#include "expect.h"
#include "kernels.h"
#include "team.h"

enum { ROWS = 1000, COLS = 288 };

// Every row must come out as the plain kernel gives it, whoever multiplied it.
static void check(int threads) {
    static float w[ROWS * COLS];
    float x[COLS];
    float want[ROWS];
    float got[ROWS + 1];
    for (int i = 0; i < ROWS * COLS; i++) {
        w[i] = (float)(rand() % 200 - 100);
    }
    struct team *team = team_open("plain", threads);
    EXPECT(team);
    for (int job = 0; job < 300; job++) {
        const int rows = 1 + rand() % ROWS;
        for (int c = 0; c < COLS; c++) {
            x[c] = (float)(rand() % 200 - 100);
        }
        matvec_plain(want, w, x, rows, COLS);
        got[rows] = -1;
        team_multiply(team, got, w, x, rows, COLS);
        EXPECT(memcmp(got, want, (size_t)rows * sizeof *got) == 0);
        EXPECT(got[rows] == -1);
        if (job % 100 == 0) {
            usleep(50000); // long enough for the workers to fall asleep
        }
    }
    team_close(team);
}

int main(void) {
    EXPECT(!team_open("fast", 2));
    check(1);
    check(2);
    check(5);
    check(16); // more than the cores
    puts("team ok");
    return 0;
}
