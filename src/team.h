#ifndef TEAM_H
#define TEAM_H

#include "kernels.h"

// Threads that multiply together. Only the thread that opened the team may use it.
struct team;

// Reads a thread count from the command line. Returns 0 unless it is a whole number from 1 to 64.
int team_threads(const char *text);

// `kernel` and `bits` are for matvec_named. The caller counts as one of the threads.
// Returns NULL for 0 threads, an unknown kernel, or when memory or threads run out.
struct team *team_open(const char *kernel, int bits, int threads);
void team_close(struct team *team);

// As matvec in kernels.h, with the results for each input right after those for the one before.
void team_multiply(struct team *team, float *out, struct matrix w, struct matrix x, int rows, int cols,
                   int inputs);

#endif
