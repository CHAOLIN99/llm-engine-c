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

// Waits a little, because macOS may still count a thread that was just joined.
static bool reaches(int threads) {
    for (int i = 0; i < 1000 && running_threads() != threads; i++) {
        usleep(1000);
    }
    return running_threads() == threads;
}

// A result must not carry the name of another kernel. These two round differently.
static void check_kernel(const char *name, bool plain) {
    enum { FEW = 16 }; // one row alone can round the same by chance
    float w[FEW * COLS];
    float x[COLS];
    float want[FEW];
    float got[FEW];
    for (int i = 0; i < FEW * COLS; i++) {
        w[i] = sinf((float)i);
    }
    for (int i = 0; i < COLS; i++) {
        x[i] = cosf((float)i * 3);
    }
    struct team *team = team_open(name, 32, 2);
    EXPECT(team);
    const struct matrix weights = {.floats = w};
    const struct matrix input = {.floats = x};
    matvec_plain(want, weights, input, FEW, COLS);
    team_multiply(team, got, weights, input, FEW, COLS);
    EXPECT((memcmp(got, want, sizeof got) == 0) == plain);
    team_close(team);
}

// Every row must come out as the plain kernel gives it, whoever multiplied it.
static void check(int threads, int others) {
    static float w[ROWS * COLS];
    static int8_t bytes[ROWS * COLS];
    static float scales[ROWS];
    const struct matrix kinds[] = {{.floats = w}, {.bytes = bytes, .scales = scales}};
    float x[COLS];
    int8_t x_bytes[COLS];
    float x_scale;
    const struct matrix inputs[] = {{.floats = x}, {.bytes = x_bytes, .scales = &x_scale}};
    float want[ROWS];
    float got[ROWS + 1];
    for (int i = 0; i < ROWS * COLS; i++) {
        w[i] = (float)(rand() % 200 - 100);
    }
    for (int r = 0; r < ROWS; r++) {
        round_row(bytes + r * COLS, &scales[r], w + r * COLS, COLS);
    }
    struct team *team = team_open("plain", 32, threads);
    EXPECT(team && reaches(others + threads));
    for (int job = 0; job < 300; job++) {
        const int rows = 1 + rand() % ROWS;
        for (int c = 0; c < COLS; c++) {
            x[c] = (float)(rand() % 200 - 100);
        }
        round_row(x_bytes, &x_scale, x, COLS);
        const struct matrix weights = kinds[job % 2];
        const struct matrix input = inputs[job % 2];
        matvec_plain(want, weights, input, rows, COLS);
        got[rows] = -1;
        team_multiply(team, got, weights, input, rows, COLS);
        EXPECT(memcmp(got, want, (size_t)rows * sizeof *got) == 0);
        EXPECT(got[rows] == -1);
        if (job % 100 == 0) {
            usleep(50000); // long enough for the workers to fall asleep
        }
    }
    team_close(team);
}

int main(void) {
    EXPECT(!team_open("fast", 32, 2) && !team_open("plain", 32, 0));
    EXPECT(team_threads("3") == 3 && team_threads("64") == 64);
    EXPECT(!team_threads("3abc") && !team_threads("") && !team_threads("65") && !team_threads("4294967299"));
    check_kernel("plain", true);
    check_kernel("accelerate", false);
    usleep(50000); // until those threads are gone; the thread sanitizer keeps one of its own
    const int others = running_threads() - 1;
    check(1, others);
    check(2, others);
    check(5, others);
    check(16, others); // more than the cores
    puts("team ok");
    return 0;
}
