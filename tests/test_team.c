#include <mach/mach.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>

#include "expect.h"
#include "kernels.h"
#include "team.h"

enum { ROWS = 1000, COLS = 288, INPUTS = 6 }; // the fast kernels treat more than 4 differently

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
    matvec_plain(want, FEW, weights, input, FEW, COLS, 1);
    team_multiply(team, got, weights, input, FEW, COLS, 1);
    EXPECT((memcmp(got, want, sizeof got) == 0) == plain);
    team_close(team);
}

// Every row must come out as the plain kernel gives it, whoever multiplied it.
static void check(int bits, int threads, int others) {
    static float w[ROWS * COLS];
    static int8_t bytes[ROWS * COLS];
    static uint8_t packed[ROWS * COLS];
    static float scales[2 * ROWS];
    const struct matrix weights = bits == 32  ? (struct matrix){.floats = w}
                                  : bits == 8 ? (struct matrix){.bytes = bytes, .scales = scales}
                                              : (struct matrix){.packed = packed, .scales = scales};
    float x[INPUTS * COLS];
    int8_t x_bytes[INPUTS * COLS];
    float x_scales[INPUTS];
    const struct matrix input = bits == 32 ? (struct matrix){.floats = x}
                                           : (struct matrix){.bytes = x_bytes, .scales = x_scales};
    float want[INPUTS * ROWS];
    float got[INPUTS * ROWS + 1];
    for (int i = 0; i < ROWS * COLS; i++) {
        w[i] = (float)(rand() % 200 - 100);
    }
    for (int r = 0; r < ROWS; r++) {
        if (bits == 4) {
            pack_row(packed + r * packed_size(COLS), scales + 2 * r, w + r * COLS, COLS);
        } else {
            round_row(bytes + r * COLS, &scales[r], w + r * COLS, COLS);
        }
    }
    // Smaller weights go through neon, whose results are the same as the plain ones.
    struct team *team = team_open(bits == 32 ? "plain" : "neon", bits, threads);
    EXPECT(team && reaches(others + threads));
    for (int job = 0; job < 300; job++) {
        const int rows = 1 + rand() % ROWS;
        const int inputs = 1 + rand() % INPUTS;
        const int results = inputs * rows;
        for (int c = 0; c < inputs * COLS; c++) {
            x[c] = (float)(rand() % 200 - 100);
        }
        for (int i = 0; i < inputs; i++) {
            round_row(x_bytes + i * COLS, &x_scales[i], x + i * COLS, COLS);
        }
        matvec_plain(want, rows, weights, input, rows, COLS, inputs);
        got[results] = -1;
        team_multiply(team, got, weights, input, rows, COLS, inputs);
        EXPECT(memcmp(got, want, (size_t)results * sizeof *got) == 0);
        EXPECT(got[results] == -1);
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
    static const int BITS[] = {32, 8, 4};
    for (int i = 0; i < 3; i++) {
        check(BITS[i], 1, others);
        check(BITS[i], 2, others);
        check(BITS[i], 5, others);
        check(BITS[i], 16, others); // more than the cores
    }
    puts("team ok");
    return 0;
}
