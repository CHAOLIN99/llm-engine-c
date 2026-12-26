#include <mach/mach.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>

#include "expect.h"
#include "kernels.h"
#include "team.h"

enum { ROWS = 1000, COLS = 288 };

static int running_threads(void) {
    thread_act_array_t list;
    mach_msg_type_number_t count;
    EXPECT(task_threads(mach_task_self(), &list, &count) == KERN_SUCCESS);
    return (int)count;
}

// A result must not carry the name of another kernel. These two round differently.
static void check_kernel(const char *name, bool plain) {
    float w[288];
    float x[288];
    float want;
    float got;
    for (int i = 0; i < 288; i++) {
        w[i] = sinf((float)i);
        x[i] = cosf((float)i * 3);
    }
    struct team *team = team_open(name, 2);
    EXPECT(team);
    matvec_plain(&want, w, x, 1, 288);
    team_multiply(team, &got, w, x, 1, 288);
    EXPECT((got == want) == plain);
    team_close(team);
}

// Every row must come out as the plain kernel gives it, whoever multiplied it.
static void check(int threads) {
    static float w[ROWS * COLS];
    float x[COLS];
    float want[ROWS];
    float got[ROWS + 1];
    for (int i = 0; i < ROWS * COLS; i++) {
        w[i] = (float)(rand() % 200 - 100);
    }
    const int before = running_threads();
    struct team *team = team_open("plain", threads);
    EXPECT(team && running_threads() == before + threads - 1);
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
    EXPECT(!team_open("fast", 2) && !team_open("plain", 0));
    EXPECT(team_threads("3") == 3 && team_threads("64") == 64);
    EXPECT(!team_threads("3abc") && !team_threads("") && !team_threads("65") && !team_threads("4294967299"));
    check_kernel("plain", true);
    check_kernel("accelerate", false);
    check(1);
    check(2);
    check(5);
    check(16); // more than the cores
    puts("team ok");
    return 0;
}
